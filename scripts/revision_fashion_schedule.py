"""Replicate the crossed reset selector and timetable study on Fashion-MNIST."""
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.revision_cifar_methods import recycler_for
from scripts.revision_cifar_methods_report import checked_records, summarize_arm
from scripts.revision_cifar_replay import check_replay, event_grid, write_json
from scripts.revision_cifar_schedule import CONDITIONS, DONOR, GATE_ARMS, artifacts, audit, qualification, schedules
from src.config import set_determinism
from src.data import _SALT_PERMUTATION, _SALT_PROBE, _SALT_STREAM
from src.models import MLP
from src.train import _SALT_MODEL_INIT


PLAN = Path("configs/revision/fashion_selector_schedule.json")
RUNS = Path("runs/revision/fashion-selector-timing")


def digest_array(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def sample_ids(plan, n_train, n_test=None):
    p = plan["benchmark"]
    train = np.random.default_rng(p["subset_seed"]).permutation(n_train)[:p["examples_per_task"]]
    val_pool = np.setdiff1d(np.arange(n_train), train)
    validation = np.sort(np.random.default_rng(p["validation_seed"]).choice(
        val_pool, p["validation_size"], replace=False))
    if n_test is None:
        return train, validation

    all_test = np.arange(n_test)
    keep = np.ones(n_test, dtype=bool)
    for seed in plan["prior_exclusion_seeds"]:
        draws = np.random.default_rng([seed, _SALT_PROBE]).choice(n_test, plan["prior_probe_size"], replace=False)
        keep[draws] = False
    prior_filtered = all_test[keep]
    for seed in plan["prior_development_probe_seeds"]:
        draws = np.random.default_rng([seed, _SALT_PROBE]).choice(
            n_test, plan["prior_development_probe_size"], replace=False)
        keep[draws] = False
    for seed in plan["prior_filtered_probe_seeds"]:
        draws = np.random.default_rng([seed, _SALT_PROBE]).choice(
            len(prior_filtered), plan["prior_probe_size"], replace=False)
        keep[prior_filtered[draws]] = False
    return train, all_test[keep]


def dataset(source, plan, split):
    with source.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != plan["data_sha256"]:
        raise ValueError(f"Dataset does not match the frozen Fashion-MNIST file: {source}")
    with np.load(source, allow_pickle=False) as data:
        x_train, y_train = data["x_train"], data["y_train"]
        if split == "validation":
            train, heldout = sample_ids(plan, len(y_train))
            x_eval, y_eval = x_train, y_train
        else:
            x_eval, y_eval = data["x_test"], data["y_test"]
            train, heldout = sample_ids(plan, len(y_train), len(y_eval))
    if (len(np.unique(y_eval[heldout])) != 10 or len(np.unique(y_train[train])) != 10
            or len(heldout) < 1000):
        raise ValueError("Expected complete label coverage and at least 1,000 held-out images")

    def tensors(x, y, ids):
        return torch.from_numpy(x[ids].reshape(len(ids), 784)).float().div_(255), torch.from_numpy(y[ids]).long()

    return tensors(x_train, y_train, train), tensors(x_eval, y_eval, heldout), train, heldout


def checked_run(path, seed, arm, plan, digest, split):
    result = json.loads(path.read_bytes())
    if (result["seed"] != seed or result["arm"] != arm or result["plan_sha256"] != digest
            or result["evaluation_split"] != split or result["device"] != "cpu"):
        raise ValueError(f"Run differs from the frozen design: {path}")
    records, samples = checked_records(path, result, plan["benchmark"])
    if any(validation is None for _, validation in samples.values()):
        raise ValueError(f"Missing held-out identity: {path}")
    rng = np.random.default_rng([seed, _SALT_PERMUTATION])
    permutation_hashes = [digest_array(rng.permutation(784)) for _ in range(plan["benchmark"]["tasks"])]
    if any(row["permutation_sha256"] != permutation_hashes[row["task"]] for row in records.values()):
        raise ValueError(f"Pixel permutations differ from the frozen seed: {path}")
    event_grid(result, plan, allow_empty=arm in GATE_ARMS)
    if arm in GATE_ARMS and result["reset_events"]:
        raise ValueError(f"Reference model recorded a reset: {path}")
    return result, summarize_arm(records, result["reset_counts"], plan["benchmark"]), samples


def verify_arm(path, seed, arm, donor, donor_samples, grid, manifest, plan, digest):
    result, summary, samples = checked_run(path, seed, arm, plan, digest, "test")
    if samples != donor_samples or result["torch_version"] != donor["torch_version"]:
        raise ValueError(f"Unmatched stream or runtime: {path}")
    check_replay(result, grid, manifest, plan)
    if arm == "replay_random":
        rng = np.random.default_rng([seed, 0x5EED_2])
        for step, layers in result["reset_events"]:
            for ids, width in zip(layers, plan["widths"], strict=True):
                if ids != sorted(rng.permutation(width)[:len(ids)]):
                    raise ValueError(f"Random draw differs from the fixed stream at step {step}: {path}")
    return summary, {}


def run(data, seed, arm, plan, digest, split, checkpoint, manifest):
    set_determinism(seed)
    started = time.perf_counter()
    (x, y), (heldout_x, heldout_y), train_ids, heldout_ids = data
    benchmark = plan["benchmark"]
    steps = benchmark["updates_per_task"]
    batch_size = benchmark["batch_size"]
    evaluation_steps = set(benchmark["eval_steps"])
    rng = np.random.default_rng([seed, _SALT_PERMUTATION])
    permutations = [torch.from_numpy(rng.permutation(x.shape[1])) for _ in range(benchmark["tasks"])]
    check_identity = (digest, seed, arm, split, hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest else None)
    if len(x) != steps * batch_size:
        raise ValueError("Expected one fixed minibatch pass per task")

    model = MLP(hidden_dims=plan["widths"], activation="gelu",
                generator=torch.Generator().manual_seed(seed ^ _SALT_MODEL_INIT))
    optimizer = torch.optim.SGD(model.parameters(), lr=benchmark["learning_rate"], momentum=benchmark["momentum"])
    recycler = recycler_for(arm, model, seed, plan, None, manifest)
    initial = {key: value.clone() for key, value in model.state_dict().items()} if arm == "fresh" else None
    records, counts, events = [], [], []
    elapsed = 0.0
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=False)
        if saved["identity"] != check_identity or saved["torch_version"] != torch.__version__:
            raise ValueError(f"Checkpoint differs from the frozen design: {checkpoint}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if recycler is not None:
            recycler.load_state_dict(saved["recycler"])
        records, counts, events, elapsed = (saved[key] for key in ("records", "counts", "events", "elapsed"))

    for task in range(len(counts), benchmark["tasks"]):
        task_counts = [0] * len(plan["widths"])
        counts.append(task_counts)
        if initial is not None:
            if task not in benchmark["late_hard_tasks_zero_based"]:
                continue
            model.load_state_dict(initial)
            optimizer.state.clear()

        order = np.random.default_rng([seed, _SALT_STREAM, task]).permutation(len(x))
        perm = permutations[task]
        task_train = x[torch.from_numpy(order)[:, None], perm[None, :]]
        task_labels = y[torch.from_numpy(order)]
        task_heldout = heldout_x[:, perm]
        order_hash = digest_array(train_ids[order])
        heldout_hash = digest_array(heldout_ids)
        permutation_hash = digest_array(perm)
        for step, (xb, yb) in enumerate(zip(task_train.split(batch_size), task_labels.split(batch_size), strict=True), 1):
            global_step = task * steps + step
            optimizer.zero_grad(set_to_none=True)
            if recycler is None:
                logits = model(xb)
            else:
                logits, _, posts = model.forward_with_activations(xb)
                recycler.observe_activations(posts)
            F.cross_entropy(logits, yb).backward()
            if recycler is not None:
                recycler.observe_threshold_gradients(model, global_step, task)
                recycler.apply_recovery_gradient_boost(model, global_step)
            optimizer.step()
            if recycler is not None and recycler.due(global_step):
                event = recycler.run_event(model, optimizer, xb, xb, global_step, task)
                selected = [event.recycled[layer].tolist() for layer in range(len(task_counts))]
                events.append([global_step, selected])
                for layer, ids in enumerate(selected):
                    task_counts[layer] += len(ids)
            if step in evaluation_steps:
                with torch.no_grad():
                    predicted = model(task_heldout)
                    accuracy = (predicted.argmax(dim=1) == heldout_y).double().mean().item()
                    records.append(dict(task=task, step=step, batch_sha256=order_hash,
                                        validation_sha256=heldout_hash, permutation_sha256=permutation_hash,
                                        val_accuracy=accuracy, within_accuracy=accuracy,
                                        val_loss=F.cross_entropy(predicted, heldout_y).item(),
                                        output_grad_norm=model.linears[-1].weight.grad.norm().item()))
        if recycler is not None:
            recycler.end_task(task)
        if (task + 1) % 4 == 0:
            pending = checkpoint.with_suffix(".pt.tmp")
            torch.save(dict(identity=check_identity, torch_version=torch.__version__,
                            model=model.state_dict(), optimizer=optimizer.state_dict(),
                            recycler=None if recycler is None else recycler.state_dict(),
                            records=records, counts=counts, events=events,
                            elapsed=elapsed + time.perf_counter() - started), pending)
            pending.replace(checkpoint)
    return dict(seed=seed, arm=arm, device="cpu", torch_version=torch.__version__, evaluation_split=split,
                plan_sha256=digest, records=records, reset_counts=counts, reset_events=events,
                manifest_sha256=check_identity[-1], elapsed_s=elapsed + time.perf_counter() - started)


def train(root, data, seed, label, arm, plan, digest, split, manifest=None):
    path = artifacts(root, seed, label)
    checkpoint = path.with_suffix(".pt")
    if not path.exists():
        result = run(data, seed, arm, plan, digest, split, checkpoint, manifest)
        staged = path.with_suffix(".pending")
        write_json(staged, result)
        checked_run(staged, seed, arm, plan, digest, split)
        if manifest is not None:
            check_replay(result, json.loads(manifest.read_bytes()), manifest, plan)
        staged.replace(path)
    result = checked_run(path, seed, arm, plan, digest, split)
    checkpoint.unlink(missing_ok=True)
    print(f"COMPLETE seed={seed} condition={label} seconds={result[0]['elapsed_s']:.1f}", flush=True)
    return result


def train_seed(root, source, seed, plan, digest):
    directory = artifacts(root, seed, DONOR).parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if seed in plan["gate_seeds"]:
            data = dataset(source, plan, "validation")
            for arm in GATE_ARMS:
                train(root, data, seed, arm, arm, plan, digest, "validation")
            return
        if not qualification(root, plan, digest, read_run=checked_run)["passes"]:
            raise ValueError("The benchmark must qualify before the official-test evaluation")
        data = dataset(source, plan, "test")
        donor, _, samples = train(root, data, seed, DONOR, DONOR, plan, digest, "test")
        manifests = schedules(root, donor, plan, create=True)
        for label, (name, arm) in CONDITIONS.items():
            grid, manifest = manifests[name]
            train(root, data, seed, label, arm, plan, digest, "test", manifest)
            verify_arm(artifacts(root, seed, label), seed, arm, donor, samples, grid, manifest, plan, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--data", type=Path, default=Path("data/fashion_mnist.npz"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--qualify", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    seeds = plan["gate_seeds"] + plan["evaluation_seeds"]
    if len(seeds) != len(set(seeds)) or not plan["gate_seeds"] or len(plan["evaluation_seeds"]) < 2:
        parser.error("Qualification and evaluation require separate, distinct seeds")
    if args.qualify:
        result = qualification(args.root, plan, digest, read_run=checked_run)
        write_json(args.root / "qualification.json", result)
        print(f"Benchmark qualification {'passed' if result['passes'] else 'failed'}", flush=True)
        return 0 if result["passes"] else 2
    if args.audit:
        result = audit(args.root, plan, digest, read_run=checked_run, verify_replay=verify_arm)
        write_json(args.root / "audit.json", result)
        print(f"Evaluation decision: {result['decision']}", flush=True)
    elif args.seed in seeds:
        train_seed(args.root, args.data, args.seed, plan, digest)
    else:
        parser.error("Seed must belong to the frozen qualification or evaluation cohort")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
