"""Run study B's three SNR schedules with random tie resolution and log scores."""

import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import revision_fashion_checkpoint as study
from scripts.revision_cifar_replay import write_json
from scripts.revision_cifar_schedule import artifacts
from src.interventions import Recycler

PLAN = Path("configs/revision/fashion_random_ties.json")
ROOT = Path("runs/revision/fashion-random-ties")
ARM = "replay_snr_random_ties"
SOURCE = Path("data/fashion_mnist.npz")


def design():
    plan, parent_hash = study.design()
    extra = json.loads(PLAN.read_bytes())
    if (parent_hash != extra["b2_plan_sha256"]
            or study.sha(study.ROOT / "audit.json") != extra["b2_audit_sha256"]
            or set(extra["timetables"]) != set(plan["timetables"])):
        raise ValueError("Parent study mismatch")
    return plan | extra, study.sha(PLAN)


def run_with_scores(data, seed, plan, digest, manifest, grid, checkpoint):
    # The original trainer owns the loop, checkpoints and all RNG state. This observer
    # only copies score arrays returned by the existing randomized-tie selector.
    raw = checkpoint.with_suffix(".scores.npy")
    width, = set(plan["widths"])
    shape = (len(grid["events"]), len(plan["widths"]), width)
    mode = "r+" if checkpoint.exists() else "w+"
    scores = np.lib.format.open_memmap(raw, mode=mode, dtype=np.float64, shape=shape)
    if scores.shape != shape or scores.dtype != np.float64:
        raise ValueError("Incorrect score buffer")
    original = Recycler.run_event

    def observe(recycler, *args, **kwargs):
        event = original(recycler, *args, **kwargs)
        index = event.event_idx
        step, counts = grid["events"][index]
        if step != event.step or set(event.selection_scores) != {i for i, k in enumerate(counts) if k}:
            raise ValueError("Missing or unexpected ranked layer")
        scores[index].fill(np.nan)
        for layer, values in event.selection_scores.items():
            scores[index, layer] = values
        return event

    with patch.object(Recycler, "run_event", observe):
        result = study.train(data, seed, ARM, plan, digest, manifest, checkpoint)
    scores.flush()
    active = np.array([counts for _, counts in grid["events"]]) > 0
    if not np.isfinite(scores[active]).all() or not np.isnan(scores[~active]).all():
        raise ValueError("Incomplete recorded rankings")
    packed = checkpoint.with_suffix(".scores.npz")
    np.savez_compressed(packed, scores=scores)
    result["scores_sha256"] = study.sha(packed)
    result["driver_sha256"] = study.sha(Path(__file__))
    return result


def worker(seed, root=ROOT):
    plan, digest = design()
    if seed not in plan["evaluation_seeds"] or torch.get_num_threads() != 1:
        raise ValueError("Require one CPU thread and a study B seed")
    directory = root / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        donor, samples, grids = study.schedules(study.ROOT, seed, plan)
        data = study.parent.dataset(SOURCE, plan, "test")
        for name in plan["timetables"]:
            grid, manifest = grids[name]
            path = artifacts(root, seed, name)
            checkpoint = path.with_suffix(".pt")
            pending = path.with_suffix(".pending")
            if not path.exists():
                print(f"START seed={seed} name={name}", flush=True)
                result = run_with_scores(data, seed, plan, digest, manifest, grid, checkpoint)
                write_json(pending, result)
            current = path if path.exists() else pending
            study.parent.verify_arm(current, seed, ARM, donor, samples, grid, manifest, plan, digest)
            row = json.loads(current.read_bytes())
            if (row["scores_sha256"] != study.sha(path.with_suffix(".scores.npz"))
                    or row["driver_sha256"] != study.sha(Path(__file__))
                    or row["trainer_sha256"] != study.sha(Path(study.__file__))):
                raise ValueError("Score file or code differs")
            if current == pending:
                pending.replace(path)
            checkpoint.unlink(missing_ok=True)
            checkpoint.with_suffix(".scores.npy").unlink(missing_ok=True)
            print(f"COMPLETE seed={seed} name={name} seconds={row['elapsed_s']:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    worker(args.seed, args.root)
