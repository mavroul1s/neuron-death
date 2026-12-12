"""Run and audit exact per-step and per-layer paired CIFAR-100 replay."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.revision_cifar_methods import run, test_images
from scripts.revision_cifar_methods_report import checked_records, expected_classes, summarize_arm
from scripts.revision_cifar_gate import images
from scripts.revision_replay_confirm import paired_effect


ARMS = ("full", "replay_snr", "replay_random")


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def event_grid(result, plan, *, allow_empty=False):
    benchmark = plan["benchmark"]
    widths = plan["widths"]
    steps = benchmark["updates_per_task"]
    per_task = [[0] * len(widths) for _ in range(benchmark["tasks"])]
    grid = []
    previous_step = 0
    for step, selected in result["reset_events"]:
        if (type(step) is not int or not previous_step < step <= steps * len(per_task)
                or len(selected) != len(widths) or not any(selected)):
            raise ValueError(f"Invalid reset event for seed {result['seed']} at step {step}")
        task_counts = per_task[(step - 1) // steps]
        counts = []
        for layer, (ids, width) in enumerate(zip(selected, widths)):
            if (any(type(i) is not int or not 0 <= i < width for i in ids)
                    or ids != sorted(set(ids))):
                raise ValueError(f"Invalid layer IDs at step {step}, layer {layer}")
            counts.append(len(ids))
            task_counts[layer] += len(ids)
        grid.append([step, counts])
        previous_step = step
    if (not grid and not allow_empty) or per_task != result["reset_counts"]:
        raise ValueError(f"Reset trace and task counts disagree for seed {result['seed']}")
    return grid


def load_arm(path, seed, arm, plan, plan_sha256, *, split="test", check_metrics=True):
    result = json.loads(path.read_bytes())
    classes, order = expected_classes(seed, plan["benchmark"])
    if (result["seed"] != seed or result["arm"] != arm or result["plan_sha256"] != plan_sha256
            or result["evaluation_split"] != split or result["device"] != "cpu"
            or result["task_classes"] != classes or result["class_order"] != order
            or result.get("cnn") != plan.get("cnn")):
        raise ValueError(f"Run differs from the frozen design: {path}")
    records, by_task = checked_records(path, result, plan["benchmark"], check_metrics=check_metrics)
    if any(validation is None for _, validation in by_task.values()):
        raise ValueError(f"Missing official test identity: {path}")
    return result, records, by_task


def schedule_for(result, plan):
    grid = event_grid(result, plan)
    return dict(widths=plan["widths"], events=grid, total_resets=sum(sum(counts) for _, counts in grid))


def check_replay(result, reference, manifest, plan):
    if result["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError(f"Manifest differs for seed {result['seed']}, arm {result['arm']}")
    if event_grid(result, plan) != reference["events"]:
        raise ValueError(f"Reset timing or layer counts differ for seed {result['seed']}, arm {result['arm']}")


def train_seed(root, seed, plan, plan_sha256, train_path, test_path):
    out = root / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "schedule.json"
        dataset = images(train_path)
        test = test_images(test_path, plan["test_md5"])
        for arm in ARMS:
            path = out / f"{arm}.json"
            if not path.exists():
                result = run(dataset, test, seed, arm, plan, record_reset_events=True,
                             replay_manifest=None if arm == "full" else manifest)
                result["plan_sha256"] = plan_sha256
                if arm != "full":
                    check_replay(result, reference, manifest, plan)
                write_json(path, result)
                print(f"COMPLETE seed={seed} arm={arm} elapsed_s={result['elapsed_s']:.1f}", flush=True)
            result, _, _ = load_arm(path, seed, arm, plan, plan_sha256)
            if arm == "full":
                reference = schedule_for(result, plan)
                if manifest.exists():
                    if json.loads(manifest.read_bytes()) != reference:
                        raise ValueError(f"Schedule differs from donor: {manifest}")
                else:
                    write_json(manifest, reference)
            else:
                check_replay(result, reference, manifest, plan)


def audit(root, plan, plan_sha256):
    rows = []
    runtimes = set()
    benchmark = plan["benchmark"]
    for seed in plan["seeds"]:
        out = root / f"s{seed}"
        manifest = out / "schedule.json"
        row = dict(seed=seed, arms={})
        for arm in ARMS:
            result, records, by_task = load_arm(out / f"{arm}.json", seed, arm, plan, plan_sha256)
            runtimes.add((result["device"], result["torch_version"]))
            if arm == "full":
                donor_samples = by_task
                reference = schedule_for(result, plan)
                if json.loads(manifest.read_bytes()) != reference:
                    raise ValueError(f"Schedule differs from donor: {manifest}")
                row["matched_resets"] = reference["total_resets"]
                row["matched_steps"] = len(reference["events"])
            else:
                if by_task != donor_samples:
                    raise ValueError(f"Minibatches or official test IDs differ for seed {seed}, arm {arm}")
                check_replay(result, reference, manifest, plan)
            row["arms"][arm] = summarize_arm(records, result["reset_counts"], benchmark)
        rows.append(row)
    if len(runtimes) != 1:
        raise ValueError("Training runtimes differ across arms")
    names = ("early_accuracy_pct", "final_accuracy_pct", "early_within_task_accuracy_pct")
    effects = {}
    for metric in names:
        differences = [row["arms"]["replay_snr"][metric] - row["arms"]["replay_random"][metric] for row in rows]
        effects[metric] = dict(**paired_effect(differences, plan["confidence"]),
                               seed_differences_pp=differences)
    means = {arm: {metric: float(np.mean([row["arms"][arm][metric] for row in rows]))
                   for metric in names} for arm in ARMS}
    health_failures = {arm: [row["seed"] for row in rows if not row["arms"][arm]["healthy"]] for arm in ARMS}
    return dict(plan_sha256=plan_sha256, effects=effects, means=means, health_failures=health_failures,
                practical_pp=plan["practical_pp"],
                practical_advantage=effects[names[0]]["lower_pp"] > plan["practical_pp"],
                runtime=list(runtimes)[0], total_matched_resets=sum(row["matched_resets"] for row in rows),
                total_matched_steps=sum(row["matched_steps"] for row in rows), seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--seed", type=int)
    operation.add_argument("--audit", action="store_true")
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    plan_sha256 = hashlib.sha256(raw).hexdigest()
    seeds = plan["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("The plan must declare at least two unique seeds")
    if args.audit:
        result = audit(args.root, plan, plan_sha256)
        write_json(args.root / "audit.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    elif args.seed in seeds:
        train_seed(args.root, args.seed, plan, plan_sha256, args.train, args.test)
    else:
        parser.error("Seed is outside the frozen study")


if __name__ == "__main__":
    main()
