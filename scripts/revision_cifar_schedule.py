"""Cross neuron selection with reset timing on a CIFAR-100 superclass stream."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from scripts.revision_cifar_gate import images
from scripts.revision_cifar_methods import run, test_images
from scripts.revision_cifar_methods_report import summarize_arm
from scripts.revision_cifar_replay import check_replay, event_grid, load_arm, schedule_for, write_json
from scripts.revision_cifar_replay_ties import verify_arm
from scripts.revision_replay_confirm import paired_effect


PLAN = Path("configs/revision/cifar100_superclass_schedule.json")
RUNS = Path("runs/revision/cifar100-superclass-schedule")
GATE_ARMS = ("continuous", "fresh")
DONOR = "full"
CONDITIONS = {
    "fuzzy_snr": ("fuzzy", "replay_snr"),
    "fuzzy_random": ("fuzzy", "replay_random"),
    "periodic_snr": ("periodic", "replay_snr"),
    "periodic_random": ("periodic", "replay_random"),
}


def load_plan(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    benchmark = plan["benchmark"]
    groups = benchmark["class_groups"]
    if (len(groups) != benchmark["tasks"] or any(len(group) != 5 for group in groups)
            or sorted(label for group in groups for label in group) != list(range(100))):
        raise ValueError("The superclass stream must partition the 100 CIFAR classes")
    seeds = plan["gate_seeds"] + plan["evaluation_seeds"]
    if len(seeds) != len(set(seeds)) or not plan["gate_seeds"] or len(plan["evaluation_seeds"]) < 2:
        raise ValueError("Qualification and evaluation require separate, distinct seeds")
    return plan, hashlib.sha256(raw).hexdigest()


def artifacts(root, seed, label):
    return root / f"s{seed}" / f"{label}.json"


def checked_run(path, seed, arm, plan, digest, split):
    data, records, samples = load_arm(path, seed, arm, plan, digest, split=split)
    event_grid(data, plan, allow_empty=arm in GATE_ARMS)
    if arm in GATE_ARMS and data["reset_events"]:
        raise ValueError(f"Reference model recorded a reset: {path}")
    return data, summarize_arm(records, data["reset_counts"], plan["benchmark"]), samples


def train(root, seed, label, arm, plan, digest, train_path, test_path=None, manifest=None):
    path = artifacts(root, seed, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = path.with_suffix(".pt")
    split = "validation" if test_path is None else "test"
    manifest_digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest else None
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not path.exists():
            heldout = None if test_path is None else test_images(test_path, plan["test_md5"])
            data = run(images(train_path), heldout, seed, arm, plan, record_reset_events=True,
                       replay_manifest=manifest,
                       checkpoint=(checkpoint, (digest, seed, label, split, manifest_digest)))
            data["plan_sha256"] = digest
            pending = path.with_suffix(".pending")
            write_json(pending, data)
            checked_run(pending, seed, arm, plan, digest, split)
            if manifest is not None:
                check_replay(data, json.loads(manifest.read_bytes()), manifest, plan)
            pending.replace(path)
        result = checked_run(path, seed, arm, plan, digest, split)
        checkpoint.unlink(missing_ok=True)
    print(f"COMPLETE seed={seed} condition={label}", flush=True)
    return result


def qualification(root, plan, digest, *, read_run=checked_run):
    rows = []
    for seed in plan["gate_seeds"]:
        continued, baseline, continued_samples = read_run(
            artifacts(root, seed, "continuous"), seed, "continuous", plan, digest, "validation")
        fresh, reference, fresh_samples = read_run(
            artifacts(root, seed, "fresh"), seed, "fresh", plan, digest, "validation")
        if (continued["torch_version"] != fresh["torch_version"]
                or any(continued_samples[task] != value for task, value in fresh_samples.items())):
            raise ValueError(f"Unmatched qualification training, validation or runtime for seed {seed}")
        gap = reference["early_accuracy_pct"] - baseline["early_accuracy_pct"]
        within_gap = reference["early_within_task_accuracy_pct"] - baseline["early_within_task_accuracy_pct"]
        rows.append(dict(seed=seed, early_gap_pp=gap, early_within_task_gap_pp=within_gap,
                         passes=baseline["healthy"] and reference["healthy"] and gap > plan["gate_min_early_gap_pp"],
                         continuous=baseline, fresh=reference, runtime=fresh["torch_version"]))
    mean_within = sum(row["early_within_task_gap_pp"] for row in rows) / len(rows)
    return dict(plan_sha256=digest, seed_results=rows, mean_within_task_gap_pp=mean_within,
                passes=all(row["passes"] for row in rows) and mean_within > plan["gate_min_mean_within_task_gap_pp"])


def periodic_schedule(donor, plan):
    """Spread the donor quota independently within each task and layer."""
    widths = plan["widths"]
    benchmark = plan["benchmark"]
    steps = benchmark["updates_per_task"]
    cadence = plan["interval_updates"]
    if cadence <= 0 or steps % cadence or plan["warmup_updates"] % cadence:
        raise ValueError("The periodic cadence must align with task boundaries and warmup")
    events = []
    for task, budgets in enumerate(donor["reset_counts"]):
        start = task * steps
        opportunities = range(max(start, plan["warmup_updates"]) + cadence, start + steps + 1, cadence)
        if not opportunities and any(budgets):
            raise ValueError(f"Task {task} has reset dose but no periodic opportunities")
        for index, step in enumerate(opportunities, start=1):
            counts = [index * budget // len(opportunities) - (index - 1) * budget // len(opportunities)
                      for budget in budgets]
            if any(count > width for count, width in zip(counts, widths, strict=True)):
                raise ValueError(f"Within-task quota exceeds layer width in task {task}")
            if any(counts):
                events.append([step, counts])
    return dict(widths=widths, events=events, total_resets=sum(sum(counts) for _, counts in events))


def schedules(root, donor, plan, *, create=False):
    reference = schedule_for(donor, plan)
    periodic = periodic_schedule(donor, plan)
    if reference["total_resets"] != periodic["total_resets"] or reference["events"] == periodic["events"]:
        raise ValueError(f"Expected distinct schedules with equal reset dose for seed {donor['seed']}")
    manifests = {}
    for name, grid in (("fuzzy", reference), ("periodic", periodic)):
        path = artifacts(root, donor["seed"], f"{name}-schedule")
        if create and not path.exists():
            write_json(path, grid)
        if json.loads(path.read_bytes()) != grid:
            raise ValueError(f"Reset manifest differs from the frozen rule: {path}")
        manifests[name] = (grid, path)
    return manifests


def evaluation_run(root, seed, label, plan, digest, train_path, test_path):
    if label == DONOR:
        donor, _, _ = train(root, seed, DONOR, DONOR, plan, digest, train_path, test_path)
        path = artifacts(root, seed, "schedules").with_suffix(".lock")
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            schedules(root, donor, plan, create=True)
        return
    name, arm = CONDITIONS[label]
    donor, _, samples = checked_run(artifacts(root, seed, DONOR), seed, DONOR, plan, digest, "test")
    grid, manifest = schedules(root, donor, plan)[name]
    train(root, seed, label, arm, plan, digest, train_path, test_path, manifest=manifest)
    verify_arm(artifacts(root, seed, label), seed, arm, donor, samples, grid, manifest, plan, digest)


def comparisons(rows, metric, confidence):
    fuzzy, periodic = [], []
    for row in rows:
        arms = row["arms"]
        fuzzy.append(arms["fuzzy_random"][metric] - arms["fuzzy_snr"][metric])
        periodic.append(arms["periodic_random"][metric] - arms["periodic_snr"][metric])
    effects = {
        "random_minus_snr_fuzzy": fuzzy,
        "random_minus_snr_periodic": periodic,
        "selector_by_timing": [a - b for a, b in zip(fuzzy, periodic, strict=True)],
    }
    return {name: {**paired_effect(values, confidence), "seed_differences_pp": values}
            for name, values in effects.items()}


def audit(root, plan, digest, *, read_run=checked_run, verify_replay=verify_arm):
    gate = qualification(root, plan, digest, read_run=read_run)
    rows = []
    runtimes = {row["runtime"] for row in gate["seed_results"]}
    for seed in plan["evaluation_seeds"]:
        donor, donor_metrics, samples = read_run(artifacts(root, seed, DONOR), seed, DONOR, plan, digest, "test")
        runtimes.add(donor["torch_version"])
        manifests = schedules(root, donor, plan)
        arms = {}
        for label, (name, arm) in CONDITIONS.items():
            grid, manifest = manifests[name]
            path = artifacts(root, seed, label)
            arms[label], _ = verify_replay(path, seed, arm, donor, samples, grid, manifest, plan, digest)
            result = json.loads(path.read_bytes())
            if result["reset_counts"] != donor["reset_counts"]:
                raise ValueError(f"Per-task or per-layer reset dose differs: {path}")
        rows.append(dict(seed=seed, arms=arms, donor=donor_metrics, reset_counts=donor["reset_counts"],
                         event_steps={name: len(grid["events"]) for name, (grid, _) in manifests.items()}))
    if len(runtimes) != 1:
        raise ValueError("Benchmark and evaluation cohorts used different PyTorch runtimes")
    metrics = ("early_accuracy_pct", "early_within_task_accuracy_pct", "final_accuracy_pct")
    means = {label: {metric: sum(row["arms"][label][metric] for row in rows) / len(rows) for metric in metrics}
             for label in CONDITIONS}
    outcomes = {metric: comparisons(rows, metric, plan["confidence"]) for metric in metrics}
    unhealthy = {label: [row["seed"] for row in rows if not row["arms"][label]["healthy"]]
                 for label in CONDITIONS}
    unhealthy[DONOR] = [row["seed"] for row in rows if not row["donor"]["healthy"]]
    interaction = outcomes["early_accuracy_pct"]["selector_by_timing"]
    lo, hi, margin = interaction["lower_pp"], interaction["upper_pp"], plan["practical_pp"]
    decision = "inconclusive"
    if not gate["passes"] or any(unhealthy.values()):
        decision = "unavailable"
    elif lo > margin:
        decision = "positive_practical_interaction"
    elif hi < -margin:
        decision = "negative_practical_interaction"
    elif -margin < lo and hi < margin:
        decision = "practically_small_interaction"
    total = sum(row["donor"]["resets"] for row in rows)
    return dict(plan_sha256=digest, runtime=runtimes.pop(), qualification=gate, means=means, effects=outcomes,
                resets_per_condition=total, unhealthy_seeds=unhealthy, decision=decision, seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=(*GATE_ARMS, DONOR, *CONDITIONS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--qualify", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    plan, digest = load_plan(args.plan)
    if args.qualify:
        result = qualification(args.root, plan, digest)
        write_json(args.root / "qualification.json", result)
        print(f"Benchmark qualification {'passed' if result['passes'] else 'failed'}", flush=True)
    elif args.audit:
        result = audit(args.root, plan, digest)
        write_json(args.root / "audit.json", result)
        print(f"Evaluation decision: {result['decision']}", flush=True)
    elif args.seed in plan["gate_seeds"] and args.arm in GATE_ARMS:
        train(args.root, args.seed, args.arm, args.arm, plan, digest, args.train)
    elif args.seed in plan["evaluation_seeds"] and args.arm in (DONOR, *CONDITIONS):
        if not qualification(args.root, plan, digest)["passes"]:
            parser.error("The benchmark must qualify before the official-test evaluation")
        evaluation_run(args.root, args.seed, args.arm, plan, digest, args.train, args.test)
    else:
        parser.error("Use a declared seed with its corresponding arm, --qualify or --audit")


if __name__ == "__main__":
    main()
