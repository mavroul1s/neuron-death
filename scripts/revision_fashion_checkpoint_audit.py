"""Audit all six study B conditions and estimate seed-paired schedule differences."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import revision_fashion_checkpoint as study
from scripts.revision_cifar_replay import write_json
from scripts.revision_cifar_schedule import artifacts
from scripts.revision_replay_confirm import paired_effect

NAMES = ("fuzzy", "spread", "periodic")
PAIRS = (("fuzzy", "spread"), ("fuzzy", "periodic"), ("spread", "periodic"))


def placements(grids, plan):
    b = plan["benchmark"]
    late = set(b["late_hard_tasks_zero_based"])
    steps = b["updates_per_task"]
    ends = b["eval_steps"]
    out = {}
    for name in NAMES:
        grid = grids[name][0]["events"]
        quota = np.zeros((b["tasks"] * steps, len(plan["widths"])), dtype=np.int64)
        for t, layer_counts in grid:
            quota[t-1] = layer_counts
        quota = quota.reshape(b["tasks"], steps, -1)
        n = quota.cumsum(axis=1)[:, np.array(ends) - 1]
        if name == "fuzzy":
            donor = n
        elif not np.array_equal(n[:, -1], donor[:, -1]) or (name == "spread" and not np.array_equal(n, donor)):
            raise ValueError(f"Unmatched cumulative counts for {name}")
        out[name] = dict(
            n_events=len(grid), n_late_events=sum((t-1)//steps in late for t, _ in grid),
            late_units=int(n[sorted(late), -1].sum()),
            at_score=[int((quota[sorted(late), k-1].sum(axis=-1) > 0).sum()) for k in ends],
            received=n[sorted(late)].sum(axis=(0, 2)).tolist())
    # Match ordered events independently of the generator, including the first 80 tasks.
    moved = {k: dict(events=0, moved_events=0, units=0, moved_units=0, absolute_steps=0) for k in ends}

    def where(t):
        task, step = divmod(t-1, steps)
        return task, next(k for k in ends if step < k)

    for (a, x), (b_step, y) in zip(grids["fuzzy"][0]["events"], grids["spread"][0]["events"], strict=True):
        task, k = where(a)
        if x != y or (task, k) != where(b_step):
            raise ValueError("A reset event changed its quota, order or observation window")
        if task in late:
            m = moved[k]
            m["events"] += 1
            m["units"] += sum(x)
            m["absolute_steps"] += abs(a-b_step)
            if a != b_step:
                m["moved_events"] += 1
                m["moved_units"] += sum(x)
    return out, moved


def measure(result, plan):
    """Use counts of correct classifications. No-event scores are identical pre and post."""
    b = plan["benchmark"]
    steps = b["updates_per_task"]
    ends = b["eval_steps"]
    late = b["late_hard_tasks_zero_based"]
    size = plan["test_size"]
    probes = {p["t"]: p for p in result["probes"]}
    obs = {r["task"] * steps + r["step"]: r["val_accuracy"] for r in result["records"]}
    pre, post = {}, {}
    for step in ends:
        before, after = [], []
        for task in late:
            t = task * steps + step
            correct = round(size * obs[t])
            if correct / size != obs[t] or (t in probes and probes[t]["after"] != correct):
                raise ValueError("Checkpoint does not match an observed integer test score")
            after.append(correct)
            before.append(probes[t]["before"] if t in probes else correct)
        pre[step], post[step] = 100 * mean(before) / size, 100 * mean(after) / size

    metrics = {}
    for step in [*ends, "early"]:
        a, b_post = ((pre[step], post[step]) if step != "early" else
                     (mean(pre[k] for k in ends[:-1]), mean(post[k] for k in ends[:-1])))
        metrics.update({f"pre_{step}": a, f"post_{step}": b_post, f"instant_{step}": b_post - a})
    metrics["event_change"] = 100 * mean(p["after"] - p["before"] for p in probes.values()) / size
    counts = {"events": len(probes)}
    for k in plan["lag_updates"]:
        label = f"lag{k}"
        eligible = [p for p in probes.values() if label in p]
        counts[label] = len(eligible)
        for p in eligible:
            end = p["t"] + k
            ref = probes[end]["before"] if end in probes else round(size*obs[end]) if end in obs else None
            if ref is not None and p[label] != ref:
                raise ValueError(f"Follow-up disagrees with a separately recorded score at step {end}")
        for key in ("before", "after", label):
            metrics[f"{label}_{key}"] = 100 * mean(p[key] for p in eligible) / size
        metrics[f"{label}_immediate"] = metrics[f"{label}_after"] - metrics[f"{label}_before"]
        metrics[f"{label}_net"] = metrics[f"{label}_{label}"] - metrics[f"{label}_before"]
    return metrics, counts


def contrast(arms, key):
    delta = {n: arms[f"{n}_random"][key] - arms[f"{n}_snr"][key] for n in NAMES}
    return delta | {f"{a}_minus_{b}": delta[a] - delta[b] for a, b in PAIRS}


def assessment(effect, margin):
    lo, hi = effect["lower_pp"], effect["upper_pp"]
    if hi < -margin:
        return "practical_negative"
    if lo > margin:
        return "practical_positive"
    if -margin < lo and hi < margin:
        return "practically_small"
    return "magnitude_unresolved"


def run(root, plan, digest):
    cohort = plan["evaluation_seeds"]
    parent = json.loads((study.parent.RUNS / "audit.json").read_bytes())
    all_rows = []
    unhealthy = []
    for seed in cohort:
        donor, samples, grids = study.schedules(root, seed, plan)
        exposure, moved = placements(grids, plan)
        if donor["torch_version"] != parent["runtime"]:
            raise ValueError(f"Runtime changed on seed {seed}")
        arms, counts = {}, {}
        random_ids = {}
        for name in NAMES:
            for selector in plan["selectors"]:
                label = f"{name}_{selector}"
                path = artifacts(root, seed, label)
                raw, summary = study.verify(path, seed, name, selector, donor, samples, *grids[name], plan, digest)
                if raw["reset_counts"] != donor["reset_counts"]:
                    raise ValueError(f"Per-task dose differs for seed {seed}")
                if not summary["healthy"]:
                    unhealthy.append([seed, label])
                metrics, n = measure(raw, plan)
                if (abs(metrics["post_early"] - summary["early_accuracy_pct"]) > 1e-10
                        or abs(metrics["post_125"] - summary["final_accuracy_pct"]) > 1e-10):
                    raise ValueError("Checkpoint scores disagree with study B estimator")
                if name in counts and counts[name] != n:
                    raise ValueError("Unmatched probe availability between selectors")
                arms[label], counts[name] = metrics, n
                if selector == "random" and name != "periodic":
                    random_ids[name] = [ids for _, ids in raw["reset_events"]]
        if random_ids["fuzzy"] != random_ids["spread"]:
            raise ValueError("Random draws differ between ordered donor and spread events")
        all_rows.append(dict(seed=seed, arms=arms, probes=counts, exposure=exposure, movement=moved,
                             resets=sum(sum(row) for row in donor["reset_counts"])))

    def summarize(values):
        return paired_effect(values, plan["confidence"]) | dict(seed_values=values)

    labels = list(all_rows[0]["arms"])
    keys = list(all_rows[0]["arms"][labels[0]])
    outcomes = {}
    for key in keys:
        d = [contrast(row["arms"], key) for row in all_rows]
        outcomes[key] = {name: summarize([v[name] for v in d]) for name in d[0]}
        for a, b in PAIRS:
            effect = outcomes[key][f"{a}_minus_{b}"]
            effect["negative"] = sum(x[a] < x[b] for x in d)
            effect["snr_to_random"] = sum(x[a] < 0 < x[b] for x in d)
            effect["random_to_snr"] = sum(x[b] < 0 < x[a] for x in d)
    for endpoint, study_b in [("post_early", "early_accuracy_pct"), ("post_125", "final_accuracy_pct")]:
        ref = parent["effects"][study_b]["selector_by_timing"]["seed_differences_pp"]
        np.testing.assert_allclose(outcomes[endpoint]["fuzzy_minus_periodic"]["seed_values"], ref,
                                   rtol=0, atol=1e-10)
    effects = outcomes["post_early"]["fuzzy_minus_spread"]
    decision = assessment(effects, plan["practical_pp"]) if not unhealthy else "unavailable"
    totals = {}
    for name in NAMES:
        totals[name] = {key: np.asarray([r["exposure"][name][key] for r in all_rows]).sum(axis=0).tolist()
                        for key in all_rows[0]["exposure"][name]}
        totals[name]["probes"] = {key: sum(r["probes"][name][key] for r in all_rows)
                                 for key in all_rows[0]["probes"][name]}
    move = {k: {key: sum(r["movement"][k][key] for r in all_rows) for key in all_rows[0]["movement"][k]}
            for k in plan["benchmark"]["eval_steps"]}
    arm_stats = {a: {key: paired_effect([r["arms"][a][key] for r in all_rows], plan["confidence"])
                     for key in keys} for a in labels}
    return dict(plan_sha256=digest, parent_sha256=plan["parent_audit_sha256"], n_seeds=len(cohort),
                trainer_sha256=study.sha(Path(study.__file__)), analysis_sha256=study.sha(Path(__file__)),
                runtime=parent["runtime"], unhealthy=unhealthy, decision=decision, exposure=totals, movement=move,
                resets_per_condition=sum(r["resets"] for r in all_rows), primary="post_early.fuzzy_minus_spread",
                outcomes=outcomes, arm_stats=arm_stats, seed_results=all_rows)


def save(root, result):
    write_json(root / "audit.json", result)
    with (root / "seed_metrics.csv").open("w", newline="") as f:
        keys = list(result["arm_stats"]["fuzzy_snr"])
        writer = csv.writer(f)
        writer.writerow(["seed", "schedule", "selector", *keys])
        for row in result["seed_results"]:
            for name, metrics in row["arms"].items():
                writer.writerow([row["seed"], *name.split("_"), *(metrics[key] for key in keys)])
    with (root / "paired_effects.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "contrast", "mean_pp", "lower_pp", "upper_pp", "n_seeds"])
        for metric, contrasts in result["outcomes"].items():
            for name, d in contrasts.items():
                writer.writerow([metric, name, d["mean_pp"], d["lower_pp"], d["upper_pp"], d["n_seeds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    args = parser.parse_args()
    audit = run(args.root, *study.design())
    save(args.root, audit)
    print(audit["decision"])
    for k, v in audit["outcomes"]["post_early"].items():
        print(f"{k}: {v['mean_pp']:+.3f} [{v['lower_pp']:+.3f}, {v['upper_pp']:+.3f}]")
