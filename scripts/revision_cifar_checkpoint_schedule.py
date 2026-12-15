"""Run the CIFAR-100 selector comparison at matched reset exposure at scoring."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts import revision_cifar_schedule as base
from scripts.revision_cifar_replay import schedule_for, write_json
from scripts.revision_cifar_replay_ties import verify_arm
from scripts.revision_replay_confirm import paired_effect


PLAN = Path("configs/revision/cifar100_checkpoint_matched_schedule.json")
RUNS = Path("runs/revision/cifar100-checkpoint-matched-schedule")
TIMETABLES = ("donor", "spread")
SELECTORS = ("snr", "random")


def load_plan(path):
    raw = path.read_bytes()
    override = json.loads(raw)
    parent, parent_digest = base.load_plan(base.PLAN)
    if override["base_plan_sha256"] != parent_digest:
        raise ValueError("The base protocol differs from the frozen checkpoint plan")
    seeds = override["evaluation_seeds"]
    if (len(seeds) < 2 or len(set(seeds)) != len(seeds)
            or set(seeds).intersection(parent["evaluation_seeds"] + parent["gate_seeds"])):
        raise ValueError("Evaluation requires fresh and distinct training seeds")
    gate = base.qualification(base.RUNS, parent, parent_digest)
    if not gate["passes"]:
        raise ValueError("The original superclass benchmark must qualify")
    return parent | override, hashlib.sha256(raw).hexdigest(), gate


def checkpoint_windows(events, benchmark):
    """Group scored events using the same inclusive cutoffs as the training loop."""
    steps = benchmark["updates_per_task"]
    endpoints = benchmark["eval_steps"]
    windows = defaultdict(list)
    for step, quotas in events:
        task, offset = divmod(step - 1, steps)
        interval = bisect_left(endpoints, offset + 1)
        windows[task, interval].append((step, quotas))
    return windows


def spread_schedule(reference, plan):
    benchmark = plan["benchmark"]
    endpoints = [0, *benchmark["eval_steps"]]
    steps = benchmark["updates_per_task"]
    original = checkpoint_windows(reference["events"], benchmark)
    events = []
    for (task, interval), window in original.items():
        lower = max(task * steps + endpoints[interval], plan["warmup_updates"])
        upper = task * steps + endpoints[interval + 1]
        width, count = upper - lower, len(window)
        if width < count or window[0][0] <= lower:
            raise ValueError(f"Donor events exceed eligible slots in task {task}, interval {interval}")
        for index, (_, quotas) in enumerate(window):
            step = lower + 1 + (2 * index + 1) * width // (2 * count)
            events.append([step, quotas])
    if events == reference["events"]:
        raise ValueError("The redistribution must change at least one event step")
    spread = checkpoint_windows(events, benchmark)
    if ({key: [quotas for _, quotas in window] for key, window in original.items()}
            != {key: [quotas for _, quotas in window] for key, window in spread.items()}):
        raise ValueError("Checkpoint windows must preserve the ordered per-event layer quotas")
    return reference | {"events": events}


def manifests(root, donor, plan, *, create=False):
    reference = schedule_for(donor, plan)
    spread = spread_schedule(reference, plan)
    grids = dict(donor=reference, spread=spread)
    paths = {name: base.artifacts(root, donor["seed"], f"{name}-schedule") for name in grids}
    for name, grid in grids.items():
        path = paths[name]
        if create and not path.exists():
            write_json(path, grid)
        if json.loads(path.read_bytes()) != grid:
            raise ValueError(f"Reset manifest differs from the frozen rule: {path}")
    return grids, paths


def train_seed(root, seed, plan, digest, train_path, test_path):
    lock_path = base.artifacts(root, seed, "worker").with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        donor, _, samples = base.train(root, seed, base.DONOR, base.DONOR, plan, digest, train_path, test_path)
        grids, paths = manifests(root, donor, plan, create=True)
        for name in TIMETABLES:
            for selector in SELECTORS:
                label, arm = f"{name}_{selector}", f"replay_{selector}"
                base.train(root, seed, label, arm, plan, digest, train_path, test_path, manifest=paths[name])
                verify_arm(base.artifacts(root, seed, label), seed, arm, donor, samples,
                           grids[name], paths[name], plan, digest)


def contrasts(rows, metric, confidence):
    donor = [row["arms"]["donor_random"][metric] - row["arms"]["donor_snr"][metric] for row in rows]
    spread = [row["arms"]["spread_random"][metric] - row["arms"]["spread_snr"][metric] for row in rows]
    effects = dict(random_minus_snr_donor=donor, random_minus_snr_spread=spread,
                   selector_by_timing=[a - b for a, b in zip(donor, spread, strict=True)])
    return {name: paired_effect(values, confidence) | {"seed_differences_pp": values}
            for name, values in effects.items()}


def audit(root, plan, digest, gate):
    labels = [f"{name}_{selector}" for name in TIMETABLES for selector in SELECTORS]
    metrics = ("early_accuracy_pct", "early_within_task_accuracy_pct", "final_accuracy_pct")
    rows = []
    for seed in plan["evaluation_seeds"]:
        donor, donor_metrics, samples = base.checked_run(base.artifacts(root, seed, base.DONOR),
                                                        seed, base.DONOR, plan, digest, "test")
        if any(row["runtime"] != donor["torch_version"] for row in gate["seed_results"]):
            raise ValueError(f"PyTorch runtime differs from qualification for seed {seed}")
        grids, paths = manifests(root, donor, plan)
        arms = {}
        for name in TIMETABLES:
            for selector in SELECTORS:
                label, arm = f"{name}_{selector}", f"replay_{selector}"
                arms[label], _ = verify_arm(base.artifacts(root, seed, label), seed, arm, donor, samples,
                                           grids[name], paths[name], plan, digest)
        late = set(plan["benchmark"]["late_hard_tasks_zero_based"])
        steps = plan["benchmark"]["updates_per_task"]
        offsets = [[b - a, sum(counts)] for (a, counts), (b, _) in
                   zip(grids["donor"]["events"], grids["spread"]["events"], strict=True)
                   if (a - 1) // steps in late]
        rows.append(dict(seed=seed, arms=arms, donor=donor_metrics, reset_counts=donor["reset_counts"],
                         late_reset_offsets=offsets))
    effects = {metric: contrasts(rows, metric, plan["confidence"]) for metric in metrics}
    means = {label: {metric: mean(row["arms"][label][metric] for row in rows) for metric in metrics}
             for label in labels}
    unhealthy = {label: [row["seed"] for row in rows if not row["arms"][label]["healthy"]] for label in labels}
    unhealthy[base.DONOR] = [row["seed"] for row in rows if not row["donor"]["healthy"]]
    interval = effects[metrics[0]]["selector_by_timing"]
    low, high, margin = interval["lower_pp"], interval["upper_pp"], plan["practical_pp"]
    if any(unhealthy.values()):
        decision = "unavailable"
    elif high < -margin:
        decision = "negative_practical_interaction"
    elif low > margin:
        decision = "positive_practical_interaction"
    elif -margin < low and high < margin:
        decision = "practically_small_interaction"
    else:
        decision = "inconclusive"
    return dict(plan_sha256=digest, qualification=gate, means=means, effects=effects, decision=decision,
                unhealthy_seeds=unhealthy, resets_per_condition=sum(row["donor"]["resets"] for row in rows),
                seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    plan, digest, gate = load_plan(args.plan)
    if args.audit:
        result = audit(args.root, plan, digest, gate)
        write_json(args.root / "audit.json", result)
        print(f"Evaluation decision: {result['decision']}", flush=True)
    elif args.seed in plan["evaluation_seeds"]:
        train_seed(args.root, args.seed, plan, digest, args.train, args.test)
    else:
        parser.error("Seed is outside the frozen study")


if __name__ == "__main__":
    main()
