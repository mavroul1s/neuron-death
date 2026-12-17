"""Audit matched CIFAR-100 replays and quantify sensitivity to the tie rule."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import revision_cifar_schedule_random_ties as trial
from scripts.revision_cifar_replay import write_json
from scripts.revision_replay_confirm import paired_effect

STEPS = (50, 125, 250, 500)
METRICS = ("early", "step50", "step125", "step250", "step500", "early_five_way")


def accuracies(records):
    """Use exact correct counts to avoid counting rounding noise as a reversal."""
    scored = {}
    for r in records:
        if r["task"] < 15:
            continue
        key = (r["task"], r["step"])
        if key in scored:
            raise ValueError(f"Duplicate checkpoint {key}")
        counts = []
        for field in ("val_accuracy", "within_accuracy"):
            x = r[field]
            n = round(x*500)
            if not 0 <= n <= 500 or float(np.float32(n/500)) != x:
                raise ValueError("Expected float32 accuracy on 500 official test examples")
            counts.append(n)
        scored[key] = counts
    if set(scored) != {(i, j) for i in range(15, 20) for j in STEPS}:
        raise ValueError("Missing or unexpected late score")
    by_step = {f"step{j}": sum(scored[i, j][0] for i in range(15, 20))/25 for j in STEPS}
    early = [sum(v[k] for (_, step), v in scored.items() if step < 500)/75 for k in (0, 1)]
    return dict(early=early[0], **by_step, early_five_way=early[1])


def diagnostic_counts(raw, stable=None):
    """Describe slots, first-index and repeated draws, and split ties at the cutoff."""
    counts = {key: Counter() for key in ("all", "late", "late_through_50", "late_through_250")}
    diverged = False
    seen = set()
    for i, (t, layers) in enumerate(raw["reset_events"]):
        task, offset = divmod(t-1, 500)
        targets = ["all"]
        if task >= 15:
            targets.append("late")
            targets.extend(f"late_through_{step}" for step in (50, 250) if offset < step)
        if stable is not None:
            timestamp, scores = raw["selection_events"][i]
            previous_t, previous = stable["reset_events"][i]
            if t != timestamp or t != previous_t:
                raise ValueError("Mismatched tie comparison times")
        for layer, units in enumerate(layers):
            k = len(units)
            if not k:
                continue
            keys = {(task, layer, j) for j in units}
            event = dict(active_layers=1, units=k, first=int(0 in units),
                         repeat=len(keys & seen), dense=k if layer >= 3 else 0)
            seen.update(keys)
            if stable is not None:
                values = np.array(scores[str(layer)])
                fixed = sorted(range(len(values)), key=lambda j: -values[j])[:k]
                cutoff = values[fixed[-1]]
                need = k - int((values > cutoff).sum())
                split = int((values == cutoff).sum()) > need
                changed = len(set(units) - set(fixed))
                if not diverged:
                    if sorted(fixed) != previous[layer]:
                        raise ValueError("Divergence before an exact tie changed a choice")
                    diverged = bool(changed)
                if changed and not split:
                    raise ValueError("Change outside a split tie")
                event.update(split_ties=int(split), tie_slots=need if split else 0,
                             zero_tie_slots=need if split and cutoff == 0 else 0, changed_slots=changed)
            for key in targets:
                counts[key].update(event)
    return counts


def per_seed(seed, root, protocol):
    results = trial.evaluate(seed, root, protocol)
    row = dict(seed=seed, arms={}, diagnostics={}, unhealthy=[])
    for (name, selector), (raw, summary, checks) in results.items():
        key = f"{name}_{selector}"
        if not summary["healthy"]:
            row["unhealthy"].append(key)
        measures = accuracies(raw["records"])
        np.testing.assert_allclose([measures["early"], measures["step500"], measures["early_five_way"]],
                                   [summary["early_accuracy_pct"], summary["final_accuracy_pct"],
                                    summary["early_within_task_accuracy_pct"]],
                                   rtol=0, atol=4e-6)
        reference = results[name, "snr"][0] if selector == "snr_random_ties" else None
        diagnostics = diagnostic_counts(raw, reference)
        totals = diagnostics["all"]
        if totals["units"] != summary["resets"]:
            raise ValueError("Replacement totals disagree")
        if reference is not None and (totals["active_layers"], totals["split_ties"], totals["changed_slots"]) != (
                checks["layer_events"], checks["cutoff_ties"], checks["changed_unit_choices"]):
            raise ValueError("Independent tie counts differ")
        row["arms"][key] = measures
        row["diagnostics"][key] = diagnostics
    return row


def effect(values):
    return paired_effect(values, .95) | dict(seed_values=values.tolist())


def compare(rows, schedules, metric):
    """D is the SNR advantage on the alternate schedule minus that on the donor."""
    arms = {k: np.array([r["arms"][k][metric] for r in rows]) for k in rows[0]["arms"]}
    data = {}
    for variant, selector in (("stable", "snr"), ("randomized", "snr_random_ties")):
        contrasts = {name: arms[f"{name}_random"] - arms[f"{name}_{selector}"] for name in schedules}
        for name in schedules[1:]:
            contrasts[f"donor_minus_{name}"] = contrasts["donor"] - contrasts[name]
        data[variant] = contrasts
    data["change"] = {k: data["randomized"][k] - v for k, v in data["stable"].items()}
    report = {}
    for variant, vectors in data.items():
        stats = {k: effect(v) for k, v in vectors.items()}
        for name in schedules[1:]:
            label = f"donor_minus_{name}"
            d = vectors[label]
            stats[label].update(positive=int((d>1e-10).sum()), negative=int((d < -1e-10).sum()))
            if variant != "change":
                a, b = vectors["donor"], vectors[name]
                stats[label].update(snr_to_uniform=int(((a < 0) & (b > 0)).sum()),
                                    uniform_to_snr=int(((a > 0) & (b < 0)).sum()))
        report[variant] = stats
    report["snr_gain"] = {n: effect(arms[n+"_snr_random_ties"] - arms[n+"_snr"]) for n in schedules}
    report["means"] = {name: float(v.mean()) for name, v in arms.items()}
    return report


def decision(primary, unhealthy):
    if unhealthy:
        return "unavailable"
    lo, hi = primary["lower_pp"], primary["upper_pp"]
    if lo > .5:
        return "practical_positive"
    if hi < -.5:
        return "practical_negative"
    if lo > -.5 and hi < .5:
        return "practically_small"
    return "magnitude_unresolved"


def cohort(root, protocol, seeds, schedules):
    rows = [per_seed(seed, root, protocol) for seed in seeds]
    unhealthy = {r["seed"]: r["unhealthy"] for r in rows if r["unhealthy"]}
    results = {m: compare(rows, schedules, m) for m in METRICS}
    totals = {}
    for arm, windows in rows[0]["diagnostics"].items():
        totals[arm] = {}
        for window in windows:
            total = Counter()
            for row in rows:
                total.update(row["diagnostics"][arm][window])
            totals[arm][window] = total
    key = "donor_minus_periodic"
    primary = results["early"]["change"][key]
    return dict(n_seeds=len(rows), decision=decision(primary, unhealthy), unhealthy=unhealthy,
                results=results, diagnostic_totals=totals, seed_results=rows)


def audit(root):
    protocol = trial.design()
    main = cohort(root, protocol, trial.MAIN, ("donor", "periodic", "spread"))
    original = cohort(root, protocol, trial.ORIGINAL, ("donor", "periodic"))
    for data, module, label in ((main, trial.matched, "donor_minus_spread"),
                                (original, trial.base, "donor_minus_periodic")):
        archive = json.loads((module.RUNS / "audit.json").read_bytes())
        for point, old in zip(("early", "early_five_way", "step500"), trial.periodic.METRICS, strict=True):
            np.testing.assert_allclose(data["results"][point]["stable"][label]["seed_values"],
                                       archive["effects"][old]["selector_by_timing"]["seed_differences_pp"],
                                       rtol=0, atol=1.3e-5)
    return dict(plan_sha256=protocol[-1], analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                primary="main.results.early.change.donor_minus_periodic", main=main, original=original)


def save(root, result):
    write_json(root / "audit.json", result)
    with (root / "seed_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cohort", "seed", "schedule", "selector", *METRICS])
        for group in ("main", "original"):
            for row in result[group]["seed_results"]:
                for key, values in row["arms"].items():
                    writer.writerow([group, row["seed"], *key.split("_", 1), *(values[k] for k in METRICS)])
    with (root / "paired_effects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cohort", "endpoint", "variant", "effect", "mean_pp", "lower_pp", "upper_pp", "n"])
        for group in ("main", "original"):
            for metric, versions in result[group]["results"].items():
                for variant in ("stable", "randomized", "change", "snr_gain"):
                    for key, v in versions[variant].items():
                        writer.writerow([group, metric, variant, key, v["mean_pp"], v["lower_pp"],
                                         v["upper_pp"], v["n_seeds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args()
    result = audit(args.root)
    save(args.root, result)
    for group in ("main", "original"):
        print(group, result[group]["decision"])
        for method, entries in result[group]["results"]["early"].items():
            if method == "means":
                continue
            for key, v in entries.items():
                print(f"{method} {key} {v['mean_pp']:+.4f} [{v['lower_pp']:+.4f}, {v['upper_pp']:+.4f}]")
