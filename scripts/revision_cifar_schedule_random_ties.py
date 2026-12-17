"""Cross SNR tie handling and original CIFAR-100 study schedules on paired streams."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from scripts import revision_cifar_checkpoint_schedule as matched
from scripts import revision_cifar_redo_schedule as periodic
from scripts import revision_cifar_schedule as base
from scripts.revision_cifar_replay_ties import verify_arm

PLAN = Path("configs/revision/cifar100_schedule_random_ties.json")
ROOT = Path("runs/revision/cifar100-schedule-random-ties")
TRAIN = Path("data/cifar100/train")
TEST = Path("data/cifar100/test")
MAIN = range(701, 749)
ORIGINAL = range(561, 577)
SELECTORS = ("random", "snr", "snr_random_ties")


def design():
    raw = PLAN.read_bytes()
    follow = json.loads(raw)
    plan, cd, dd, gate = periodic.load_plan()
    old, ad = base.load_plan(base.PLAN)
    if ((ad, cd, dd) != (follow["base_sha256"], follow["checkpoint_sha256"], follow["periodic_sha256"])
            or plan["evaluation_seeds"] != list(MAIN) or old["evaluation_seeds"] != list(ORIGINAL)
            or not gate["passes"] or {r["runtime"] for r in gate["seed_results"]} != {torch.__version__}):
        raise ValueError("Frozen cohort, qualification or runtime changed")
    return plan, old, ad, cd, dd, hashlib.sha256(raw).hexdigest()


def sources(seed, root, protocol):
    """Return original streams, schedules and the location of each control and new replay."""
    plan, old, ad, cd, dd, digest = protocol
    if seed in MAIN:
        donor, health, samples, schedules = periodic.donor_and_grids(seed, plan, cd)
        grids, paths = matched.manifests(matched.RUNS, donor, plan)
        grids["periodic"] = schedules["periodic"]
        paths["periodic"] = base.artifacts(periodic.RUNS, seed, "periodic-schedule")
        if (schedules["donor"] != grids["donor"] or
                json.loads(paths["periodic"].read_bytes()) != grids["periodic"]):
            raise ValueError("Study C and D schedules do not match")
        controls = {"donor": (matched.RUNS, cd), "spread": (matched.RUNS, cd),
                    "periodic": (periodic.RUNS, dd)}
    elif seed in ORIGINAL:
        plan = old
        donor, health, samples = base.checked_run(base.artifacts(base.RUNS, seed, base.DONOR),
                                                  seed, base.DONOR, plan, ad, "test")
        original = base.schedules(base.RUNS, donor, plan)
        grids, paths, controls = {}, {}, {}
        for name, label in (("donor", "fuzzy"), ("periodic", "periodic")):
            grids[name], paths[name] = original[label]
            controls[name] = (base.RUNS, ad)
    else:
        raise ValueError("Seed outside declared cohorts")
    if not health["healthy"] or donor["torch_version"] != torch.__version__:
        raise ValueError("Donor health or runtime differs")
    jobs = {}
    for name in grids:
        for selector in SELECTORS:
            new = selector == "snr_random_ties" or (seed in MAIN and name == "periodic" and selector == "snr")
            directory, identity = (root, digest) if new else controls[name]
            prefix = "fuzzy" if not new and seed in ORIGINAL and name == "donor" else name
            label = f"{prefix}_{selector}"
            jobs[name, selector] = (directory, label, identity, new)
    return plan, donor, samples, grids, paths, jobs


def evaluate(seed, root, protocol, *, train=False):
    plan, donor, samples, grids, paths, jobs = sources(seed, root, protocol)
    results = {}
    for (name, selector), (directory, label, identity, new) in jobs.items():
        path = base.artifacts(directory, seed, label)
        arm = "replay_" + selector
        if train and new:
            print(f"START seed={seed} condition={label}", flush=True)
            base.train(root, seed, label, arm, plan, identity, TRAIN, TEST, manifest=paths[name])
        summary, checks = verify_arm(path, seed, arm, donor, samples, grids[name], paths[name], plan, identity)
        raw = json.loads(path.read_bytes())
        if raw["reset_counts"] != donor["reset_counts"]:
            raise ValueError(f"Unmatched reset counts in {path}")
        results[name, selector] = (raw, summary, checks)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if torch.get_num_threads() != 1:
        parser.error("Use a single CPU thread per training process")
    evaluate(args.seed, args.root, design(), train=True)
    print(f"VERIFIED seed={args.seed}", flush=True)
