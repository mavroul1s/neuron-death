"""Instrument study B and add a within-checkpoint timetable on the same streams."""

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts import revision_fashion_schedule as parent
from scripts import revision_cifar_checkpoint_schedule as matched
from scripts.revision_cifar_methods import recycler_for
from scripts.revision_cifar_replay import write_json
from scripts.revision_cifar_schedule import artifacts
from src.config import set_determinism
from src.data import _SALT_PERMUTATION, _SALT_STREAM
from src.models import MLP
from src.train import _SALT_MODEL_INIT

PLAN = Path("configs/revision/fashion_checkpoint_extension.json")
ROOT = Path("runs/revision/fashion-checkpoint-extension")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design():
    extra = json.loads(PLAN.read_bytes())
    for path, key in [(parent.PLAN, "parent_plan_sha256"), (parent.RUNS / "audit.json", "parent_audit_sha256"),
                      (Path(matched.__file__), "spread_code_sha256")]:
        if sha(path) != extra[key]:
            raise ValueError(f"Design dependency has changed: {path}")
    base = json.loads(parent.PLAN.read_bytes())
    if base["evaluation_seeds"] != list(range(611, 659)):
        raise ValueError("Unexpected study B cohort")
    if not parent.qualification(parent.RUNS, base, extra["parent_plan_sha256"],
                                read_run=parent.checked_run)["passes"]:
        raise ValueError("Study B did not qualify")
    return base | extra, sha(PLAN)


def schedules(root, seed, plan, create=False):
    old = plan["parent_plan_sha256"]
    donor, _, samples = parent.checked_run(artifacts(parent.RUNS, seed, parent.DONOR),
                                          seed, parent.DONOR, plan, old, "test")
    grids = parent.schedules(parent.RUNS, donor, plan)
    spread = matched.spread_schedule(grids["fuzzy"][0], plan)
    path = artifacts(root, seed, "spread-schedule")
    if create and not path.exists():
        write_json(path, spread)
    if json.loads(path.read_bytes()) != spread:
        raise ValueError(f"Spread schedule differs for seed {seed}")
    return donor, samples, grids | {"spread": (spread, path)}


@torch.no_grad()
def score(model, x, y):
    logits = model(x)
    return int((logits.argmax(dim=1) == y).sum()), F.cross_entropy(logits, y).item()


def train(data, seed, arm, plan, digest, manifest, checkpoint):
    """Follow the parent replay loop. Extra evaluations only read the stateless GELU MLP."""
    set_determinism(seed)
    started = time.perf_counter()
    (x, y), (heldout_x, heldout_y), train_ids, heldout_ids = data
    bench = plan["benchmark"]
    steps = bench["updates_per_task"]
    batch = bench["batch_size"]
    if len(heldout_y) != plan["test_size"] or len(x) != steps * batch:
        raise ValueError("Unexpected study B data split")
    rng = np.random.default_rng([seed, _SALT_PERMUTATION])
    permutations = [torch.from_numpy(rng.permutation(x.shape[1])) for _ in range(bench["tasks"])]
    identity = (digest, seed, arm, sha(manifest), sha(Path(__file__)))
    model = MLP(hidden_dims=plan["widths"], activation="gelu",
                generator=torch.Generator().manual_seed(seed ^ _SALT_MODEL_INIT))
    optimizer = torch.optim.SGD(model.parameters(), lr=bench["learning_rate"], momentum=bench["momentum"])
    recycler = recycler_for(arm, model, seed, plan, None, manifest)
    records, counts, events, probes = [], [], [], []
    elapsed = 0.0
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=False)
        if saved["identity"] != identity or saved["torch_version"] != torch.__version__:
            raise ValueError(f"Checkpoint differs from the frozen design: {checkpoint}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        recycler.load_state_dict(saved["recycler"])
        records, counts, events, probes, elapsed = (saved[k] for k in ("records", "counts", "events", "probes", "elapsed"))

    for task in range(len(counts), bench["tasks"]):
        late = task in bench["late_hard_tasks_zero_based"]
        task_counts = [0] * len(plan["widths"])
        counts.append(task_counts)
        order = np.random.default_rng([seed, _SALT_STREAM, task]).permutation(len(x))
        perm = permutations[task]
        task_train = x[torch.from_numpy(order)[:, None], perm[None, :]]
        task_labels = y[torch.from_numpy(order)]
        task_heldout = heldout_x[:, perm]
        order_hash = parent.digest_array(train_ids[order])
        heldout_hash = parent.digest_array(heldout_ids)
        permutation_hash = parent.digest_array(perm)
        last = None
        for step, (xb, yb) in enumerate(zip(task_train.split(batch), task_labels.split(batch), strict=True), 1):
            t = task * steps + step
            optimizer.zero_grad(set_to_none=True)
            logits, _, posts = model.forward_with_activations(xb)
            recycler.observe_activations(posts)
            F.cross_entropy(logits, yb).backward()
            recycler.observe_threshold_gradients(model, t, task)
            recycler.apply_recovery_gradient_boost(model, t)
            optimizer.step()

            due = recycler.due(t)
            measure = step in bench["eval_steps"]
            lag = t - last["t"] if last else None
            follow = lag in plan["lag_updates"]
            current = None
            if (late and due) or follow:
                current = score(model, task_heldout, heldout_y)
                if follow:
                    last[f"lag{lag}"] = current[0]
            if due:
                event = recycler.run_event(model, optimizer, xb, xb, t, task)
                selected = [event.recycled[layer].tolist() for layer in range(len(task_counts))]
                events.append([t, selected])
                for layer, ids in enumerate(selected):
                    task_counts[layer] += len(ids)
                if late:
                    after = score(model, task_heldout, heldout_y)
                    last = dict(t=t, before=current[0], after=after[0])
                    probes.append(last)
                    current = after
            if measure:
                correct, loss = current if current is not None else score(model, task_heldout, heldout_y)
                acc = correct / len(heldout_y)
                records.append(dict(task=task, step=step, batch_sha256=order_hash,
                                    validation_sha256=heldout_hash, permutation_sha256=permutation_hash,
                                    val_accuracy=acc, within_accuracy=acc, val_loss=loss,
                                    output_grad_norm=model.linears[-1].weight.grad.norm().item()))
        recycler.end_task(task)
        if (task + 1) % 10 == 0:
            tmp = checkpoint.with_suffix(".pt.tmp")
            torch.save(dict(identity=identity, torch_version=torch.__version__, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), recycler=recycler.state_dict(), records=records,
                            counts=counts, events=events, probes=probes,
                            elapsed=elapsed + time.perf_counter() - started), tmp)
            tmp.replace(checkpoint)
    return dict(seed=seed, arm=arm, device="cpu", torch_version=torch.__version__, evaluation_split="test",
                plan_sha256=digest, records=records, reset_counts=counts, reset_events=events,
                manifest_sha256=identity[3], trainer_sha256=identity[4], probes=probes,
                elapsed_s=elapsed + time.perf_counter() - started)


def verify(path, seed, name, selector, donor, samples, grid, manifest, plan, digest):
    arm = f"replay_{selector}"
    summary, _ = parent.verify_arm(path, seed, arm, donor, samples, grid, manifest, plan, digest)
    result = json.loads(path.read_bytes())
    if result["trainer_sha256"] != sha(Path(__file__)):
        raise ValueError(f"Trainer hash differs: {path}")
    if name != "spread":
        old = json.loads(artifacts(parent.RUNS, seed, f"{name}_{selector}").read_bytes())
        for key in ("records", "reset_counts", "reset_events", "manifest_sha256"):
            if result[key] != old[key]:
                raise ValueError(f"Failed to reproduce parent {key}: {path}")
    bench = plan["benchmark"]
    steps = bench["updates_per_task"]
    expected = [t for t, _ in grid["events"] if (t-1)//steps in bench["late_hard_tasks_zero_based"]]
    if [p["t"] for p in result["probes"]] != expected:
        raise ValueError(f"Missing event probes: {path}")
    scores = {r["task"] * steps + r["step"]: r["val_accuracy"] for r in result["records"]}
    for p, following in zip(result["probes"], expected[1:] + [steps * bench["tasks"] + 1], strict=True):
        t = p["t"]
        stop = min(((t-1)//steps + 1)*steps, following)
        keys = {"before", "after"} | {f"lag{k}" for k in plan["lag_updates"] if t+k <= stop}
        if (keys != p.keys() - {"t"} or any(type(p[k]) is not int or not 0 <= p[k] <= plan["test_size"] for k in keys)
                or (t in scores and scores[t] != p["after"] / plan["test_size"])):
            raise ValueError(f"Invalid event probe at {t}: {path}")
    return result, summary


def worker(seed, root, source, plan, digest):
    if seed not in plan["evaluation_seeds"] or torch.get_num_threads() != 1:
        raise ValueError("Require one CPU thread and a study B seed")
    directory = artifacts(root, seed, "worker").parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        donor, samples, grids = schedules(root, seed, plan, create=True)
        data = parent.dataset(source, plan, "test")
        for name in plan["timetables"]:
            grid, manifest = grids[name]
            for selector in plan["selectors"]:
                label = f"{name}_{selector}"
                path = artifacts(root, seed, label)
                checkpoint = path.with_suffix(".pt")
                if not path.exists():
                    print(f"START seed={seed} condition={label}", flush=True)
                    new = train(data, seed, f"replay_{selector}", plan, digest, manifest, checkpoint)
                    temp = path.with_suffix(".pending")
                    write_json(temp, new)
                    verify(temp, seed, name, selector, donor, samples, grid, manifest, plan, digest)
                    temp.replace(path)
                else:
                    verify(path, seed, name, selector, donor, samples, grid, manifest, plan, digest)
                checkpoint.unlink(missing_ok=True)
                print(f"COMPLETE seed={seed} condition={label}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=Path("data/fashion_mnist.npz"))
    args = parser.parse_args()
    worker(args.seed, args.root, args.data, *design())
