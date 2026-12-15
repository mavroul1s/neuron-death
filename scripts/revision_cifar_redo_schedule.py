"""Compare a dose-matched ReDo ranking with uniform selection on two schedules."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import revision_cifar_checkpoint_schedule as cohort
from scripts import revision_cifar_schedule as base
from scripts.revision_cifar_replay import schedule_for, write_json
from scripts.revision_cifar_replay_ties import verify_arm
from scripts.revision_replay_confirm import paired_effect


PLAN = Path("configs/revision/cifar100_redo_schedule.json")
RUNS = Path("runs/revision/cifar100-redo-schedule")
CONDITIONS = ("donor_redo", "donor_random", "periodic_redo", "periodic_random")
METRICS = ("early_accuracy_pct", "early_within_task_accuracy_pct", "final_accuracy_pct")


def load_plan():
    raw = PLAN.read_bytes()
    extension = json.loads(raw)
    plan, prior_digest, gate = cohort.load_plan(cohort.PLAN)
    if extension["cohort_plan_sha256"] != prior_digest:
        raise ValueError("The source cohort differs from the frozen ReDo study")
    return plan, prior_digest, hashlib.sha256(raw).hexdigest(), gate


def arm(label):
    return "replay_" + label.split("_")[1]


def donor_and_grids(seed, plan, prior_digest):
    donor, summary, samples = base.checked_run(base.artifacts(cohort.RUNS, seed, "full"),
                                               seed, "full", plan, prior_digest, "test")
    donor_grid = schedule_for(donor, plan)
    periodic_grid = base.periodic_schedule(donor, plan)
    if (donor_grid["total_resets"] != periodic_grid["total_resets"]
            or donor_grid["events"] == periodic_grid["events"]):
        raise ValueError(f"Expected distinct whole-task-matched timetables for seed {seed}")
    return donor, summary, samples, {"donor": donor_grid, "periodic": periodic_grid}


def verify_redo(path):
    result = json.loads(path.read_bytes())
    for (step, layers), (score_step, scores) in zip(result["reset_events"], result["selection_events"], strict=True):
        scored_layers = {str(layer) for layer, ids in enumerate(layers) if ids}
        if score_step != step or set(scores) != scored_layers:
            raise ValueError(f"ReDo recorded incomplete scores at step {step}: {path}")
        for layer in scored_layers:
            ids = layers[int(layer)]
            values = np.asarray(scores[layer])
            if not np.isfinite(values).all() or ids != sorted(np.argsort(values, kind="stable")[:len(ids)]):
                raise ValueError(f"ReDo rank differs at step {step}, layer {layer}: {path}")


def evaluate_seed(root, seed, plan, prior_digest, digest, *, train_paths=None):
    donor, summary, samples, grids = donor_and_grids(seed, plan, prior_digest)
    arms = {}
    for label in CONDITIONS:
        timetable = label.split("_")[0]
        grid = grids[timetable]
        if label == "donor_random":
            directory, identity = cohort.RUNS, prior_digest
        else:
            directory, identity = root, digest
        path = base.artifacts(directory, seed, label)
        manifest = base.artifacts(directory, seed, f"{timetable}-schedule")
        if train_paths is not None and directory == root:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not manifest.exists():
                write_json(manifest, grid)
            base.train(root, seed, label, arm(label), plan, identity, *train_paths, manifest=manifest)
        if json.loads(manifest.read_bytes()) != grid:
            raise ValueError(f"Timetable differs from the frozen rule: {manifest}")
        arms[label], _ = verify_arm(path, seed, arm(label), donor, samples, grid, manifest, plan, identity)
        result = json.loads(path.read_bytes())
        if result["reset_counts"] != donor["reset_counts"]:
            raise ValueError(f"Per-task or per-layer reset quotas differ: {path}")
        if arm(label) == "replay_redo":
            verify_redo(path)
    return dict(seed=seed, arms=arms, donor=summary, runtime=donor["torch_version"],
                events={name: len(grid["events"]) for name, grid in grids.items()})


def effect(rows, metric, confidence):
    donor = [row["arms"]["donor_random"][metric] - row["arms"]["donor_redo"][metric] for row in rows]
    periodic = [row["arms"]["periodic_random"][metric] - row["arms"]["periodic_redo"][metric] for row in rows]
    interactions = [a - b for a, b in zip(donor, periodic, strict=True)]
    return {name: paired_effect(values, confidence) | {"seed_differences_pp": values}
            for name, values in (("donor", donor), ("periodic", periodic), ("interaction", interactions))}


def audit(root, plan, prior_digest, digest, gate):
    rows = [evaluate_seed(root, seed, plan, prior_digest, digest) for seed in plan["evaluation_seeds"]]
    runtimes = {row["runtime"] for row in (*rows, *gate["seed_results"])}
    if len(runtimes) != 1:
        raise ValueError("Qualification and evaluation require the same runtime")
    means = {label: {metric: mean(row["arms"][label][metric] for row in rows) for metric in METRICS}
             for label in CONDITIONS}
    effects = {metric: effect(rows, metric, plan["confidence"]) for metric in METRICS}
    unhealthy = {label: [row["seed"] for row in rows if not row["arms"][label]["healthy"]] for label in CONDITIONS}
    unhealthy["full"] = [row["seed"] for row in rows if not row["donor"]["healthy"]]
    interval = effects[METRICS[0]]["interaction"]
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
    return dict(plan_sha256=digest, prior_plan_sha256=prior_digest, runtime=runtimes.pop(),
                means=means, effects=effects, unhealthy_seeds=unhealthy, decision=decision,
                resets_per_condition=sum(row["donor"]["resets"] for row in rows), seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    plan, prior_digest, digest, gate = load_plan()
    if args.audit:
        result = audit(RUNS, plan, prior_digest, digest, gate)
        write_json(RUNS / "audit.json", result)
        print(f"Evaluation decision: {result['decision']}", flush=True)
    elif args.seed in plan["evaluation_seeds"]:
        evaluate_seed(RUNS, args.seed, plan, prior_digest, digest,
                      train_paths=(Path("data/cifar100/train"), Path("data/cifar100/test")))
    else:
        parser.error("Seed is outside the frozen study")


if __name__ == "__main__":
    main()
