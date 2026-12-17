"""Audit every SNR decision and estimate within-seed sensitivity to exact ties."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import revision_fashion_random_ties as trial
from scripts import revision_fashion_checkpoint as study
from scripts import revision_fashion_checkpoint_audit as baseline
from scripts.revision_cifar_replay import write_json
from scripts.revision_cifar_schedule import artifacts
from scripts.revision_replay_confirm import paired_effect

ENDPOINTS = ("post_early", "pre_early", "post_13", "post_31", "post_62", "post_125",
             "pre_13", "pre_31", "pre_62", "pre_125")
PRIMARY = "fuzzy_minus_periodic"


def reconstruct(scores, k, order):
    """Select all strictly superior scores, then fill the balance in lottery order."""
    if not 0 < k <= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid active scores or quota")
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    strict = np.flatnonzero(scores > cutoff)
    pool = order[scores[order] == cutoff]
    need = k - len(strict)
    boundary = len(pool) > need
    picked = sorted([*strict.tolist(), *pool[:need].tolist()])
    fixed = sorted([*strict.tolist(), *np.sort(pool)[:need].tolist()])
    return picked, fixed, dict(active_layers=1, split_ties=int(boundary),
                               tie_draws=need if boundary else 0,
                               zero_tie_draws=need if boundary and cutoff == 0 else 0,
                               different_choices=len(set(picked) - set(fixed)))


def diagnostics(result, plan, score_array=None, original=None):
    """Cumulative counts through each checkpoint. An event may span several layers."""
    b = plan["benchmark"]
    late = set(b["late_hard_tasks_zero_based"])
    steps = b["updates_per_task"]
    ends = b["eval_steps"]
    events = result["reset_events"]
    rng = np.random.default_rng([result["seed"], 0x5EED3])
    windows = {k: Counter() for k in ends}
    checked = Counter()
    seen = set()
    diverged = False
    if score_array is not None:
        if (score_array.dtype != np.float64 or
                score_array.shape != (len(events), len(plan["widths"]), plan["widths"][0])):
            raise ValueError("Unexpected score tensor")
    for i, (t, layers) in enumerate(events):
        task, step = divmod(t-1, steps)
        step += 1
        counts = Counter()
        for layer, ids in enumerate(layers):
            if score_array is not None:
                scores = score_array[i, layer]
                order = rng.permutation(len(scores))  # includes every zero-quota layer
                if not ids:
                    if not np.isnan(scores).all():
                        raise ValueError("Unexpected scores on an inactive layer")
                    continue
                chosen, fixed, metrics = reconstruct(scores, len(ids), order)
                if chosen != ids:
                    raise ValueError(f"Incorrect randomized ranking at {t}, layer {layer}")
                if original is not None and not diverged:
                    previous = original["reset_events"][i][1][layer]
                    if previous != fixed:
                        raise ValueError("Replays diverged before the first tie-based change")
                    diverged = chosen != previous
                counts.update(metrics)
            counts["units"] += len(ids)
            counts["first"] += int(0 in ids)
            for unit in ids:
                key = (task, layer, unit)
                counts["repeat"] += int(key in seen)
                seen.add(key)
        checked.update(counts)
        if task in late:
            windows[next(k for k in ends if step <= k)].update(counts)
    running = Counter()
    cumulative = {}
    for k in ends:
        running.update(windows[k])
        cumulative[str(k)] = dict(running)
    return dict(all_tasks=dict(checked), late=cumulative)


def one_seed(root, plan, digest, seed, archived):
    donor, samples, grids = study.schedules(study.ROOT, seed, plan)
    baseline.placements(grids, plan)
    metrics, diagnostics_by_arm = {}, {}
    if seed != archived["seed"]:
        raise ValueError("Mismatched seed")
    for name in baseline.NAMES:
        grid, manifest = grids[name]
        for selector in ("random", "snr", "snr_random_ties"):
            key = f"{name}_{selector}"
            if selector == "snr_random_ties":
                path = artifacts(root, seed, name)
                scores_path = path.with_suffix(".scores.npz")
                summary, _ = study.parent.verify_arm(path, seed, trial.ARM, donor, samples,
                                                     grid, manifest, plan, digest)
                row = json.loads(path.read_bytes())
                if (row["scores_sha256"] != study.sha(scores_path)
                        or row["trainer_sha256"] != study.sha(Path(study.__file__))
                        or row["driver_sha256"] != study.sha(Path(trial.__file__))):
                    raise ValueError(f"Wrong code or scores in {path}")
                if [p["t"] for p in row["probes"]] != [p["t"] for p in stable["probes"]]:
                    raise ValueError("Event probe steps differ")
                with np.load(scores_path, allow_pickle=False) as data:
                    diagnostics_by_arm[key] = diagnostics(row, plan, data["scores"], stable)
            else:
                path = artifacts(study.ROOT, seed, key)
                row, summary = study.verify(path, seed, name, selector, donor, samples, grid, manifest,
                                            plan, plan["b2_plan_sha256"])
                diagnostics_by_arm[key] = diagnostics(row, plan)
                if selector == "snr":
                    stable = row
            if row["reset_counts"] != donor["reset_counts"] or not summary["healthy"]:
                raise ValueError(f"Unmatched counts or failed health check in {path}")
            measures, n = baseline.measure(row, plan)
            if n != archived["probes"][name] or (selector != "snr_random_ties" and
                                                measures != archived["arms"][key]):
                raise ValueError(f"Parent values or measurement set differ in {path}")
            np.testing.assert_allclose([measures["post_early"], measures["post_125"]],
                                       [summary["early_accuracy_pct"], summary["final_accuracy_pct"]],
                                       atol=1e-10, rtol=0)
            metrics[key] = {k: measures[k] for k in ENDPOINTS}
    return dict(seed=seed, arms=metrics, diagnostics=diagnostics_by_arm)


def compare(rows, endpoint, selector):
    contrasts = {}
    for name in baseline.NAMES:
        contrasts[name] = np.array([r["arms"][name+"_random"][endpoint] -
                                    r["arms"][name+"_"+selector][endpoint] for r in rows])
    for a, b in baseline.PAIRS:
        contrasts[f"{a}_minus_{b}"] = contrasts[a] - contrasts[b]
    return contrasts


def summarize(v, plan):
    return paired_effect(v, plan["confidence"]) | dict(seed_values=v.tolist())


def decision(contrasts, margin):
    return (contrasts[PRIMARY]["upper_pp"] < -margin and
            contrasts["fuzzy"]["upper_pp"] < 0 and contrasts["periodic"]["lower_pp"] > 0)


def run(root):
    plan, digest = trial.design()
    parent = json.loads((study.ROOT / "audit.json").read_bytes())
    seeds = plan["evaluation_seeds"]
    if seeds != list(range(611, 659)):
        raise ValueError("All 48 seeds are required")
    rows = [one_seed(root, plan, digest, seed, ref)
            for seed, ref in zip(seeds, parent["seed_results"], strict=True)]
    outcomes = {}
    for endpoint in ENDPOINTS:
        old = compare(rows, endpoint, "snr")
        new = compare(rows, endpoint, "snr_random_ties")
        for key in old:
            np.testing.assert_allclose(old[key], parent["outcomes"][endpoint][key]["seed_values"],
                                       atol=1e-10, rtol=0)
        changes = {key: new[key] - old[key] for key in old}
        outcomes[endpoint] = {}
        for variant, vectors in (("stable", old), ("randomized", new), ("change", changes)):
            stats = {key: summarize(v, plan) for key, v in vectors.items()}
            for a, b in baseline.PAIRS:
                label = f"{a}_minus_{b}"
                stats[label]["negative"] = int((vectors[label] < -1e-10).sum())
                if variant != "change":
                    stats[label]["snr_to_random"] = int(((vectors[a] < -1e-10) & (vectors[b] > 1e-10)).sum())
                    stats[label]["random_to_snr"] = int(((vectors[b] < -1e-10) & (vectors[a] > 1e-10)).sum())
            outcomes[endpoint][variant] = stats
    totals = {}
    for arm in rows[0]["arms"]:
        total = Counter()
        windows = {str(k): Counter() for k in plan["benchmark"]["eval_steps"]}
        for row in rows:
            d = row["diagnostics"][arm]
            total.update(d["all_tasks"])
            for k, v in windows.items():
                v.update(d["late"][k])
        totals[arm] = dict(all_tasks=total, late=windows)
    primary = outcomes["post_early"]["randomized"]
    return dict(plan_sha256=digest, analysis_sha256=study.sha(Path(__file__)),
                runtime=parent["runtime"], n_seeds=len(rows), primary="post_early.randomized."+PRIMARY,
                strong_reversal=decision(primary, plan["practical_pp"]),
                magnitude=baseline.assessment(primary[PRIMARY], plan["practical_pp"]),
                outcomes=outcomes, diagnostic_totals=totals, seed_results=rows)


def save(root, result):
    write_json(root / "audit.json", result)
    with (root / "seed_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "schedule", "selector", *ENDPOINTS])
        for r in result["seed_results"]:
            for name, metrics in r["arms"].items():
                writer.writerow([r["seed"], *name.split("_", 1), *(metrics[k] for k in ENDPOINTS)])
    with (root / "paired_effects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "variant", "contrast", "mean_pp", "lower_pp", "upper_pp", "n_seeds"])
        for k, versions in result["outcomes"].items():
            for variant, contrasts in versions.items():
                for label, stats in contrasts.items():
                    writer.writerow([k, variant, label, stats["mean_pp"], stats["lower_pp"],
                                     stats["upper_pp"], stats["n_seeds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args()
    result = run(args.root)
    save(args.root, result)
    print("Robust reversal criterion met:", result["strong_reversal"])
    for version, data in result["outcomes"]["post_early"].items():
        for label, v in data.items():
            print(f"{version} {label} {v['mean_pp']:+.4f} [{v['lower_pp']:+.4f}, {v['upper_pp']:+.4f}]")
