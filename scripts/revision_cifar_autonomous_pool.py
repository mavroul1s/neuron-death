"""Calibrate and evaluate fixed-budget low-activity selection on CIFAR-100."""
import argparse
import fcntl
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.revision_cifar_gate import images
from scripts.revision_cifar_methods import run, test_images
from scripts.revision_cifar_methods_report import summarize_arm, summarize_contrast
from scripts.revision_cifar_replay import check_replay, event_grid, load_arm, write_json
from scripts.revision_cifar_replay_inactive import audit_pool


RESTRICTED = "replay_inactive"
UNRESTRICTED = "replay_random"
BASELINES = ("snr", "cbp")
ARMS = (RESTRICTED, UNRESTRICTED, *BASELINES)
GATES = ("continuous", "fresh")
METRICS = ("early_accuracy_pct", "final_accuracy_pct")
RAW_METRICS = ("val_accuracy", "within_accuracy", "output_grad_norm", "val_loss")
BASE_PLAN = Path("configs/revision/cifar100_5plus1_replay.json")
PLAN = Path("configs/revision/cifar100_5plus1_autonomous_pool.json")


def read_plan(path, base_path):
    raw, base = path.read_bytes(), base_path.read_bytes()
    study = json.loads(raw)
    if study["base_plan_sha256"] != hashlib.sha256(base).hexdigest():
        raise ValueError("The base protocol differs from the frozen design")
    plan = {**json.loads(base), **study}
    calibration, evaluation, gates = (plan[key] for key in
                                       ("calibration_seeds", "evaluation_seeds", "gate_seeds"))
    cohort = calibration + evaluation
    if (len(cohort) != len(set(cohort)) or not calibration or len(evaluation) < 2
            or not gates or len(gates) != len(set(gates)) or not set(gates) <= set(evaluation)
            or set(cohort) & set(plan["seeds"])):
        raise ValueError("Calibration and evaluation require distinct seeds and fixed gate pairs")
    return plan, hashlib.sha256(raw).hexdigest()


def horizon(plan):
    return plan["benchmark"]["tasks"] * plan["benchmark"]["updates_per_task"]


def periodic_schedule(plan, budgets):
    cadence = plan["interval_updates"]
    times = range(plan["warmup_updates"] + cadence, horizon(plan) + 1, cadence)
    if not times or not sum(budgets) or any(budget < 0 for budget in budgets):
        raise ValueError("The calibration must provide a positive budget and a valid cadence")
    events = []
    for index, step in enumerate(times, 1):
        counts = [index * budget // len(times) - (index - 1) * budget // len(times) for budget in budgets]
        if any(k > (width + 1) // 2 for k, width in zip(counts, plan["widths"], strict=True)):
            raise ValueError("A quota exceeds the size of the half-layer pool")
        if any(counts):
            events.append([step, counts])
    return dict(widths=plan["widths"], events=events, total_resets=sum(budgets))


def calibrate(root, plan, digest):
    by_seed = {}
    for seed in plan["calibration_seeds"]:
        path = root / f"s{seed}" / "snr.json"
        result, _, _ = load_arm(path, seed, "snr", plan, digest, split="validation")
        event_grid(result, plan, allow_empty=True)
        by_seed[str(seed)] = [sum(counts) for counts in zip(*result["reset_counts"], strict=True)]
    budgets = [round(mean(counts)) for counts in zip(*by_seed.values(), strict=True)]
    active_steps = horizon(plan) - plan["cbp_maturity_updates"]
    rate = sum(budgets) / (active_steps * sum(plan["widths"]))
    return dict(plan_sha256=digest, snr_counts_by_seed=by_seed, budget_by_layer=budgets,
                cbp_rate=rate, schedule=periodic_schedule(plan, budgets))


def checked_calibration(root, plan, digest):
    actual = calibrate(root, plan, digest)
    if (json.loads((root / "calibration.json").read_text()) != actual
            or json.loads((root / "periodic.json").read_text()) != actual["schedule"]):
        raise ValueError("Stored calibration differs from its fixed inputs")
    return actual


def mark_numerical_failures(data):
    failures = []
    for record in data["records"]:
        invalid = {key: str(record[key]) for key in RAW_METRICS if not isfinite(record[key])}
        if invalid:
            failures.append(dict(task=record["task"], step=record["step"], invalid=invalid))
            for key in RAW_METRICS:
                record[key] = None
    data["numerical_failures"] = failures


def check_cbp_metrics(path, records, failures):
    by_step = {}
    for entry in failures:
        key = (entry["task"], entry["step"])
        invalid = entry["invalid"]
        if (key in by_step or key not in records or not invalid or not set(invalid) <= set(RAW_METRICS)
                or not set(invalid.values()) <= {"nan", "inf", "-inf"}):
            raise ValueError(f"Invalid native CBP failure marker at {key}: {path}")
        by_step[key] = invalid
    for key, record in records.items():
        if key in by_step:
            valid = all(record[field] is None for field in RAW_METRICS)
        else:
            valid = (0 <= record["val_accuracy"] <= 1 and 0 <= record["within_accuracy"] <= 1
                     and all(isfinite(record[field]) and record[field] >= 0 for field in RAW_METRICS[2:]))
        if not valid:
            raise ValueError(f"Invalid native CBP metrics at {key}: {path}")


def validate_arm(path, seed, arm, plan, digest, root, calibration, split):
    data, records, samples = load_arm(path, seed, arm, plan, digest, split=split, check_metrics=arm != "cbp")
    if arm in (RESTRICTED, UNRESTRICTED):
        check_replay(data, calibration["schedule"], root / "periodic.json", plan)
        if arm == RESTRICTED:
            audit_pool(data, plan["widths"])
        else:
            rng = np.random.default_rng([seed, 0x5EED_2])
            for step, layers in data["reset_events"]:
                for ids, width in zip(layers, plan["widths"], strict=True):
                    if ids != sorted(rng.permutation(width)[:len(ids)]):
                        raise ValueError(f"Unrestricted draw differs from its fixed stream at step {step}")
    elif arm == "snr":
        event_grid(data, plan, allow_empty=True)
    elif arm in GATES:
        if data["reset_events"] or any(any(row) for row in data["reset_counts"]):
            raise ValueError(f"No-reset arm recorded resets in {path}")
    elif data["reset_events"] or data["cbp_rate"] != calibration["cbp_rate"]:
        raise ValueError(f"Unexpected native CBP settings in {path}")
    counts = data["reset_counts"]
    if (len(counts) != plan["benchmark"]["tasks"]
            or any(len(row) != len(plan["widths"]) or any(type(k) is not int or k < 0 for k in row)
                   for row in counts)):
        raise ValueError(f"Invalid reset-count table in {path}")
    if arm == "cbp":
        failures = data["numerical_failures"]
        check_cbp_metrics(path, records, failures)
        if failures:
            late = plan["benchmark"]["late_hard_tasks_zero_based"]
            failed_metrics = dict.fromkeys((*METRICS, "early_within_task_accuracy_pct", "final_within_task_accuracy_pct"))
            return (dict(**failed_metrics, healthy=False, numerical_failures=failures,
                         resets=sum(map(sum, counts)), resets_by_layer=[sum(layer) for layer in zip(*counts)],
                         late_hard_resets_by_layer=[sum(counts[task][layer] for task in late)
                                                    for layer in range(len(plan["widths"]))]),
                    samples, data["torch_version"])
    return summarize_arm(records, counts, plan["benchmark"]), samples, data["torch_version"]


def train_arm(root, seed, arm, plan, digest, train_path, test_path):
    calibration_only = seed in plan["calibration_seeds"] and arm == "snr"
    if not calibration_only and (seed not in plan["evaluation_seeds"]
                                 or (arm not in ARMS and not (seed in plan["gate_seeds"] and arm in GATES))):
        raise ValueError("The arm and seed must be in the frozen study")
    calibration = checked_calibration(root, plan, digest) if arm in (RESTRICTED, UNRESTRICTED, "cbp") else None
    directory = root / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{arm}.json"
    split = "validation" if calibration_only else "test"
    manifest = root / "periodic.json" if arm in (RESTRICTED, UNRESTRICTED) else None
    checkpoint = target.with_suffix(".pt")
    if manifest is not None:
        settings = hashlib.sha256(manifest.read_bytes()).hexdigest()
    else:
        settings = calibration["cbp_rate"] if calibration is not None else None
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = target.with_suffix(".pending")
        path = target
        if not target.exists():
            heldout = None if calibration_only else test_images(test_path, plan["test_md5"])
            runtime_plan = {**plan, "cbp_rate": settings} if arm == "cbp" else plan
            payload = run(images(train_path), heldout, seed, arm, runtime_plan, record_reset_events=True,
                          replay_manifest=manifest, checkpoint=(checkpoint, (digest, seed, arm, settings)))
            payload["plan_sha256"] = digest
            if arm == "cbp":
                payload["cbp_rate"] = settings
                mark_numerical_failures(payload)
            write_json(pending, payload)
            path = pending
        metrics, _, _ = validate_arm(path, seed, arm, plan, digest, root, calibration, split)
        if path == pending:
            pending.replace(target)
        if not metrics.get("numerical_failures"):
            checkpoint.unlink(missing_ok=True)
    print(f"COMPLETE seed={seed} arm={arm}", flush=True)


def audit(root, plan, digest):
    calibration = checked_calibration(root, plan, digest)
    rows, gate = [], []
    runtimes = set()
    for seed in plan["evaluation_seeds"]:
        directory = root / f"s{seed}"
        arms = {}
        expected_samples = None
        for arm in (*ARMS, *(GATES if seed in plan["gate_seeds"] else ())):
            metrics, samples, runtime = validate_arm(directory / f"{arm}.json", seed, arm, plan,
                                                     digest, root, calibration, "test")
            runtimes.add(runtime)
            if expected_samples is None:
                expected_samples = samples
            if any(expected_samples[task] != identity for task, identity in samples.items()):
                raise ValueError(f"Unpaired training stream or test data for seed {seed}, arm {arm}")
            arms[arm] = metrics
        rows.append(dict(seed=seed, arms={arm: arms[arm] for arm in ARMS}))
        if seed in plan["gate_seeds"]:
            gap = arms["fresh"][METRICS[0]] - arms["continuous"][METRICS[0]]
            gate.append(dict(seed=seed, early_gap_pp=gap, arms={arm: arms[arm] for arm in GATES},
                             passes=gap > plan["gate_min_early_gap_pp"] and all(arms[a]["healthy"] for a in GATES)))
    if len(runtimes) != 1:
        raise ValueError("Evaluation runtimes differ")
    comparison_arms = (*BASELINES, UNRESTRICTED)
    confidence = 1 - (1 - plan["family_confidence"]) / len(comparison_arms)
    available = {arm: all(row["arms"][arm][METRICS[0]] is not None for row in rows) for arm in ARMS}
    effects = {arm: {metric: (summarize_contrast(rows, arm, metric, confidence if index == 0 else 0.95,
                                                 target=RESTRICTED) if available[arm] else None)
                     for index, metric in enumerate(METRICS)} for arm in comparison_arms}
    means = {arm: {metric: (mean(row["arms"][arm][metric] for row in rows) if available[arm] else None)
                   for metric in METRICS} for arm in ARMS}
    by_layer = {arm: {metric: [sum(layer) for layer in zip(
        *(row["arms"][arm][metric] for row in rows), strict=True)]
        for metric in ("resets_by_layer", "late_hard_resets_by_layer")} for arm in ARMS}
    target_total = sum(by_layer[RESTRICTED]["resets_by_layer"])
    relative = {arm: (sum(by_layer[arm]["resets_by_layer"]) - target_total) / target_total for arm in BASELINES}
    failures = {arm: [row["seed"] for row in rows if not row["arms"][arm]["healthy"]] for arm in ARMS}
    numerical_failures = {str(row["seed"]): row["arms"]["cbp"]["numerical_failures"][0]
                          for row in rows if row["arms"]["cbp"].get("numerical_failures")}
    gate_passes = all(item["passes"] for item in gate)
    dose_matched = all(abs(value) <= plan["dose_relative_tolerance"] for value in relative.values())
    margin = plan["practical_pp"]
    return dict(plan_sha256=digest, runtime=runtimes.pop(), practical_pp=margin,
                budget_by_layer=calibration["budget_by_layer"], cbp_rate=calibration["cbp_rate"], means=means,
                restricted_minus=effects, pooled_counts=by_layer, baseline_dose_relative_to_fixed=relative,
                baseline_dose_within_tolerance=dose_matched, health_failures=failures, qualification=gate,
                native_cbp_numerical_failures=numerical_failures,
                practical_superiority_vs_baselines=(
                    gate_passes and dose_matched and not any(failures[arm] for arm in (*BASELINES, RESTRICTED))
                    and all(effects[arm][METRICS[0]]["lower_pp"] > margin for arm in BASELINES)),
                practical_advantage_of_restriction=(not failures[RESTRICTED] and not failures[UNRESTRICTED]
                                                    and effects[UNRESTRICTED][METRICS[0]]["lower_pp"] > margin),
                seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--base-plan", type=Path, default=BASE_PLAN)
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--seed", type=int)
    operation.add_argument("--calibrate", action="store_true")
    operation.add_argument("--audit", action="store_true")
    parser.add_argument("--arm", choices=(*ARMS, *GATES))
    args = parser.parse_args()
    if (args.seed is None) != (args.arm is None):
        parser.error("--seed and --arm must be used together")
    plan, digest = read_plan(args.plan, args.base_plan)
    if args.calibrate:
        result = calibrate(args.root, plan, digest)
        write_json(args.root / "periodic.json", result["schedule"])
        write_json(args.root / "calibration.json", result)
        print(f"CALIBRATED budgets={result['budget_by_layer']} cbp_rate={result['cbp_rate']:.9g}", flush=True)
    elif args.audit:
        result = audit(args.root, plan, digest)
        write_json(args.root / "audit.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    else:
        train_arm(args.root, args.seed, args.arm, plan, digest, args.train, args.test)


if __name__ == "__main__":
    main()
