"""Calibrate the fixed dose and audit the complete paired CIFAR-100 cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.revision_replay_confirm import paired_effect


PRIMARY_CONTROLS = ("snr", "cbp", "fixed")
CONFIDENCE = 0.95


def load_plan(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    seeds = plan["evaluation_seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or plan["calibration_seed"] in seeds:
        raise ValueError("Evaluation seeds must be unique and separate from calibration")
    return plan, hashlib.sha256(raw).hexdigest()


def expected_classes(seed, benchmark):
    order = np.random.default_rng(seed).permutation(100).tolist()
    sizes = benchmark["classes_in_pair"]
    offset = 0
    tasks = []
    for task in range(benchmark["tasks"]):
        stop = offset + sizes[task % len(sizes)]
        tasks.append(order[offset:stop])
        offset = stop
    if offset > len(order):
        raise ValueError("Benchmark uses more classes than the source dataset")
    return tasks, order


def load_run(root, seed, arm, plan, plan_sha256, fixed_multiplier=None):
    path = root / f"s{seed}" / f"{arm}.json"
    run = json.loads(path.read_bytes())
    if (run["seed"] != seed or run["arm"] != arm or run["plan_sha256"] != plan_sha256
            or run.get("fixed_multiplier") != fixed_multiplier):
        raise ValueError(f"Run metadata differs from the frozen design: {path}")
    calibrating = seed == plan["calibration_seed"]
    split_key = "calibration_split" if calibrating else "evaluation_split"
    default_split = "validation" if calibrating else "test"
    split = run.get("evaluation_split", run.get("split"))
    if ((split_key in plan or split is not None) and split != plan.get(split_key, default_split)
            or ("evaluation_split" in run and "split" in run and run["split"] != split)):
        raise ValueError(f"Unexpected evaluation split: {path}")
    benchmark = plan["benchmark"]
    tasks, order = expected_classes(seed, benchmark)
    flat = [label for classes in tasks for label in classes]
    if (("task_classes" in run and run["task_classes"] != tasks)
            or ("class_order" in run and run["class_order"] not in (tasks, flat, order))
            or not {"task_classes", "class_order"}.intersection(run)):
        raise ValueError(f"Class order differs from the declared seed: {path}")

    counts = run["reset_counts"]
    if (len(counts) != benchmark["tasks"] or any(len(row) != 4 for row in counts)
            or any(type(k) is not int or k < 0 for row in counts for k in row)
            or (arm in ("continuous", "fresh") and any(any(row) for row in counts))):
        raise ValueError(f"Invalid reset-count table: {path}")
    return path, run


def calibrate(root, plan, plan_sha256):
    """Use reset counts alone to choose a candidate on the calibration stream."""
    seed = plan["calibration_seed"]
    _, full = load_run(root, seed, "full", plan, plan_sha256)
    target = sum(sum(row) for row in full["reset_counts"])
    schedule = {(record["task"], record["step"]): record["batch_sha256"] for record in full["records"]}
    candidates = []
    for multiplier in plan["fixed_grid"]:
        arm = f"fixed{round(100 * multiplier)}"
        _, fixed = load_run(root, seed, arm, plan, plan_sha256, multiplier)
        candidate_schedule = {(record["task"], record["step"]): record["batch_sha256"] for record in fixed["records"]}
        if candidate_schedule != schedule:
            raise ValueError(f"Calibration minibatches differ for {arm}")
        count = sum(sum(row) for row in fixed["reset_counts"])
        candidates.append(dict(arm=arm, multiplier=multiplier, resets=count,
                               absolute_dose_difference=abs(count - target)))
    chosen = min(candidates, key=lambda row: (row["absolute_dose_difference"], row["resets"], -row["multiplier"]))
    return dict(seed=seed, chosen=chosen["arm"], chosen_multiplier=chosen["multiplier"],
                full_resets=target, candidates=candidates, plan_sha256=plan_sha256)


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def checked_records(path, run, benchmark, *, check_metrics=True):
    by_step = {}
    by_task = {}
    tasks = (benchmark["late_hard_tasks_zero_based"] if run["arm"] == "fresh"
             else range(benchmark["tasks"]))
    expected = {(task, step) for task in tasks for step in benchmark["eval_steps"]}
    for record in run["records"]:
        task, step = record["task"], record["step"]
        key = (task, step)
        if key in by_step or key not in expected:
            raise ValueError(f"Duplicate or unexpected record {key}: {path}")
        training_hash = record["batch_sha256"]
        validation_hash = record.get("validation_sha256")
        identities = (training_hash, validation_hash)
        if (not is_digest(training_hash)
                or (validation_hash is not None and not is_digest(validation_hash))
                or (task in by_task and by_task[task] != identities)):
            raise ValueError(f"Inconsistent batch or validation identity on task {task}: {path}")
        if check_metrics and (not 0 <= record["val_accuracy"] <= 1 or not 0 <= record["within_accuracy"] <= 1
                or not np.isfinite(record["val_loss"]) or record["val_loss"] < 0
                or not np.isfinite(record["output_grad_norm"]) or record["output_grad_norm"] < 0):
            raise ValueError(f"Invalid held-out metrics on {key}: {path}")
        by_task[task] = identities
        by_step[key] = record
    if by_step.keys() != expected:
        raise ValueError(f"Incomplete paired evaluation grid: {path}")
    return by_step, by_task


def summarize_arm(records, counts, benchmark):
    late = benchmark["late_hard_tasks_zero_based"]
    stop = benchmark["updates_per_task"]
    early = [records[task, step] for task in late for step in benchmark["eval_steps"] if step < stop]
    final = [records[task, stop] for task in late]
    early_pct = 100 * float(np.mean([row["val_accuracy"] for row in early]))
    early_within = 100 * float(np.mean([row["within_accuracy"] for row in early]))
    final_pct = 100 * float(np.mean([row["val_accuracy"] for row in final]))
    final_within = 100 * float(np.mean([row["within_accuracy"] for row in final]))
    healthy = (final_within >= benchmark["gate_min_final_within_task_accuracy_pct"]
               and all(row["output_grad_norm"] > 0 for row in early + final))
    return dict(early_accuracy_pct=early_pct, early_within_task_accuracy_pct=early_within,
                final_accuracy_pct=final_pct,
                final_within_task_accuracy_pct=final_within, healthy=healthy,
                resets=sum(sum(row) for row in counts),
                resets_by_layer=[sum(layer) for layer in zip(*counts)],
                late_hard_resets_by_layer=[sum(layer) for layer in zip(*(counts[task] for task in late))])


def summarize_seed(root, plan, plan_sha256, seed, fixed_multiplier):
    benchmark = plan["benchmark"]
    metrics = {}
    schedule = None
    for arm in ("continuous", *(arm for arm in plan["arms"] if arm != "continuous")):
        path, run = load_run(root, seed, arm, plan, plan_sha256,
                             fixed_multiplier if arm == "fixed" else None)
        records, by_task = checked_records(path, run, benchmark)
        if schedule is None:
            schedule = by_task
        elif any(schedule[task] != identities for task, identities in by_task.items()):
            raise ValueError(f"Paired sample schedule differs: {path}")
        metrics[arm] = summarize_arm(records, run["reset_counts"], benchmark)
    gap = metrics["fresh"]["early_accuracy_pct"] - metrics["continuous"]["early_accuracy_pct"]
    final_gap = metrics["fresh"]["final_accuracy_pct"] - metrics["continuous"]["final_accuracy_pct"]
    gate_passes = (metrics["fresh"]["healthy"] and metrics["continuous"]["healthy"]
                   and gap > benchmark["gate_min_early_gap_pp"])
    return dict(seed=seed, fresh_minus_continuous_early_pp=gap, fresh_minus_continuous_final_pp=final_gap,
                fixed_minus_full_resets=metrics["fixed"]["resets"] - metrics["full"]["resets"],
                gate_passes=gate_passes, arms=metrics)


def summarize_contrast(rows, comparator, metric, confidence, *, target="full"):
    differences = [row["arms"][target][metric] - row["arms"][comparator][metric] for row in rows]
    return dict(**paired_effect(differences, confidence), seed_differences_pp={
        str(row["seed"]): difference for row, difference in zip(rows, differences)
    })


def summarize_dose(by_arm, tolerance):
    full, fixed = by_arm["full"], by_arm["fixed"]
    total_full, total_fixed = full["pooled_resets"], fixed["pooled_resets"]
    late_full = sum(full["pooled_late_hard_resets_by_layer"])
    late_fixed = sum(fixed["pooled_late_hard_resets_by_layer"])
    total_gap = (total_fixed - total_full) / total_full if total_full else None
    late_gap = (late_fixed - late_full) / late_full if late_full else None
    matched = all(gap is not None and abs(gap) <= tolerance for gap in (total_gap, late_gap))
    return dict(relative_tolerance=tolerance, total_full=total_full, total_fixed=total_fixed,
                late_hard_full=late_full, late_hard_fixed=late_fixed,
                total_fixed_minus_full_fraction=total_gap, late_hard_fixed_minus_full_fraction=late_gap,
                within_both_pooled_tolerances=matched)


def report(root, plan, plan_sha256):
    calibration = calibrate(root, plan, plan_sha256)
    rows = [summarize_seed(root, plan, plan_sha256, seed, calibration["chosen_multiplier"])
            for seed in plan["evaluation_seeds"]]
    practical = plan["practical_pp"]
    adjusted = 1 - (1 - CONFIDENCE) / len(PRIMARY_CONTROLS)
    contrasts = {}
    for arm in PRIMARY_CONTROLS:
        effect = summarize_contrast(rows, arm, "early_accuracy_pct", adjusted)
        effect["positive"] = effect["lower_pp"] > 0
        effect["practical_advantage"] = effect["lower_pp"] > practical
        effect["excludes_practical_target"] = effect["upper_pp"] < practical
        contrasts[f"full_minus_{arm}"] = effect
    by_arm = {}
    for arm in plan["arms"]:
        metrics = [row["arms"][arm] for row in rows]
        by_arm[arm] = dict(
            mean_early_accuracy_pct=float(np.mean([m["early_accuracy_pct"] for m in metrics])),
            mean_final_accuracy_pct=float(np.mean([m["final_accuracy_pct"] for m in metrics])),
            pooled_resets=sum(m["resets"] for m in metrics),
            pooled_resets_by_layer=[sum(layer) for layer in zip(*(m["resets_by_layer"] for m in metrics))],
            pooled_late_hard_resets_by_layer=[sum(layer) for layer in zip(*(m["late_hard_resets_by_layer"] for m in metrics))],
            unhealthy_seeds=[row["seed"] for row in rows if not row["arms"][arm]["healthy"]],
        )
    gate_passes = all(row["gate_passes"] for row in rows)
    family_healthy = all(not by_arm[arm]["unhealthy_seeds"] for arm in ("full", *PRIMARY_CONTROLS))
    practical_advantage = gate_passes and family_healthy and all(v["practical_advantage"] for v in contrasts.values())
    dose = summarize_dose(by_arm, plan.get("dose_relative_tolerance", 0.1))
    return dict(plan_sha256=plan_sha256, calibration=calibration, benchmark_gate_passes=gate_passes,
                family_confidence=CONFIDENCE, practical_pp=practical,
                primary_family_healthy=family_healthy, fixed_dose_match=dose,
                full_practical_advantage=practical_advantage,
                full_practical_advantage_at_matched_dose=practical_advantage and dose["within_both_pooled_tolerances"],
                early_primary_full_contrasts=contrasts,
                early_full_minus_recovery_descriptive=summarize_contrast(rows, "recovery", "early_accuracy_pct", CONFIDENCE),
                early_recovery_minus_snr_descriptive=summarize_contrast(rows, "snr", "early_accuracy_pct", CONFIDENCE,
                                                                       target="recovery"),
                early_within_task_full_contrasts_descriptive={
                    arm: summarize_contrast(rows, arm, "early_within_task_accuracy_pct", CONFIDENCE)
                    for arm in (*PRIMARY_CONTROLS, "recovery")
                },
                final_full_contrasts_descriptive={arm: summarize_contrast(rows, arm, "final_accuracy_pct", CONFIDENCE)
                                                  for arm in (*PRIMARY_CONTROLS, "recovery")},
                arms=by_arm, seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan, plan_sha256 = load_plan(args.plan)
    analyze = calibrate if args.phase == "calibrate" else report
    result = analyze(args.root, plan, plan_sha256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(args.out)
    print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))


if __name__ == "__main__":
    main()
