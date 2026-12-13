"""Run paired autonomous policies on the real-label 5+1 CIFAR-100 CNN stream."""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.revision_cifar_5plus1 import batches_for
from scripts.revision_cifar_cnn_cbp import NativeConvCBP, native_adam
from scripts.revision_cifar_gate import images
from src.config import set_determinism
from src.interventions import Recycler, RecyclerConfig
from src.models import SmallCNN
from src.probes import fuzzy_snr_thresholds


REPLAY_ARMS = ("replay_snr", "replay_random", "replay_inactive", "replay_snr_random_ties")
SCORED_REPLAY_ARMS = ("replay_inactive", "replay_snr_random_ties")


def test_images(path, md5):
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != md5:
        raise ValueError(f"Expected the original CIFAR-100 Python test file at {path}")
    data = pickle.loads(raw, encoding="bytes")
    x = torch.from_numpy(data[b"data"].reshape(-1, 3, 32, 32))
    return x, torch.tensor(data[b"fine_labels"])


def recycler_for(arm, model, seed, plan, multiplier, replay_manifest=None):
    if arm in ("continuous", "fresh", "cbp"):
        return None
    recovery = dict(recovery_boost=plan["recovery_boost"], recovery_steps=plan["recovery_steps"])
    settings = dict(kind="snr", event_composition=False, zero_outgoing_after_event=True)
    if arm in REPLAY_ARMS:
        if replay_manifest is None:
            raise ValueError(f"{arm} requires a donor schedule")
        settings.update(kind="snr_dose_yoked", replay_selection=arm.removeprefix("replay_"),
                        yoked_schedule_path=str(replay_manifest),
                        schedule_sha256=hashlib.sha256(replay_manifest.read_bytes()).hexdigest(), **recovery)
    if arm == "recovery":
        settings.update(kind="snr_recovery", snr_eta=plan.get("recovery_snr_eta", 0.08), **recovery)
    if arm in ("full", "age") or arm.startswith("fixed"):
        fuzzy = dict(mode="fuzzy_early", gain=0.5, allow_convolutional=True, log_every=1000000)
        if arm == "age":
            fuzzy.update(mode="age_only_early", gain=plan.get("age_only_gain", 0.5))
        if arm.startswith("fixed"):
            fuzzy.update(mode="constant", constant_multiplier=2 * multiplier - 1)
        settings.update(kind="snr_fuzzy_recovery", fuzzy_threshold=fuzzy, **recovery)
    recycler = Recycler(RecyclerConfig(**settings), seed=seed)
    recycler.initialize_learning_monitor(model)
    if arm in REPLAY_ARMS:
        recycler.load_snr_dose_yoked_schedule(replay_manifest, model.hidden_dims)
    return recycler


def run(train, heldout, seed, arm, plan, *, multiplier=None, record_reset_events=False,
        replay_manifest=None, checkpoint=None, record_age_shadow=False, decision_probe=None):
    started = time.perf_counter()
    set_determinism(seed)
    params = plan["benchmark"]
    rng = np.random.default_rng(seed)
    class_order = rng.permutation(100).tolist()
    x, y = train
    classes_train = [torch.where(y == label)[0] for label in range(100)]
    n_val = params["validation_per_class"]
    if heldout is None:
        x_eval, y_eval = train
        classes_eval = [ids[:n_val] for ids in classes_train]
    else:
        x_eval, y_eval = heldout
        classes_eval = [torch.where(y_eval == label)[0] for label in range(100)]
    classes_train = [ids[n_val:] for ids in classes_train]
    mean = torch.tensor(params["channel_mean"]).reshape(1, 3, 1, 1)
    std = torch.tensor(params["channel_std"]).reshape(1, 3, 1, 1)
    architecture = plan.get("cnn", {"channels": [16, 16], "fc_dims": [100, 100], "kernel_size": 5})

    def normalize(images):
        return ((images.float() / 255 - mean) / std).permute(0, 2, 3, 1).contiguous()

    def initialize():
        model = SmallCNN(**architecture, out_features=100, generator=torch.Generator().manual_seed(seed))
        model.to(memory_format=torch.channels_last)
        return model, native_adam(model, params["learning_rate"])

    model, optimizer = initialize()
    if "widths" in plan and list(model.hidden_dims) != plan["widths"]:
        raise ValueError("The CNN hidden dimensions differ from the frozen design")
    recycler = recycler_for(arm, model, seed, plan, multiplier, replay_manifest)
    cbp = NativeConvCBP(model, optimizer, plan["cbp_rate"], plan["cbp_maturity_updates"]) if arm == "cbp" else None
    reset_counts, task_classes, records = [], [], []
    reset_events = []
    selection_events = []
    age_shadow = []
    if record_age_shadow and arm != "full":
        raise ValueError("The age-only shadow is defined on fuzzy trajectories")
    width = len(model.hidden_dims)
    steps = params["updates_per_task"]
    eval_steps = set(params["eval_steps"])
    paired_tasks = set(params["late_hard_tasks_zero_based"])
    counts = params["classes_in_pair"]
    offset = 0
    start_task = 0
    prior_elapsed = 0.0
    if checkpoint is not None:
        if arm not in ("full", "age", "recovery", "continuous", "fresh", "snr", "cbp", *REPLAY_ARMS) or not record_reset_events:
            raise ValueError("Task checkpointing requires a supported arm and reset tracking")
        checkpoint_path, checkpoint_identity = checkpoint
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if saved["identity"] != checkpoint_identity or saved["torch_version"] != torch.__version__:
                raise ValueError(f"Checkpoint identity differs: {checkpoint_path}")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            if recycler is not None:
                recycler.load_state_dict(saved["recycler"])
            if cbp is not None:
                cbp.load_state_dict(saved["cbp"])
            rng.bit_generator.state = saved["stream_rng"]
            torch.set_rng_state(saved["torch_rng"])
            start_task = len(saved["task_classes"])
            task_classes = saved["task_classes"]
            offset = sum(map(len, task_classes))
            records = saved["records"]
            reset_counts = saved["reset_counts"]
            reset_events = saved["reset_events"]
            selection_events = saved["selection_events"]
            if record_age_shadow:
                age_shadow = saved["age_shadow"]
            if decision_probe is not None:
                decision_probe.restore(saved["decision_probe"])
            prior_elapsed = saved["elapsed_s"]
            print(f"RESUME seed={seed} arm={arm} completed_tasks={start_task}", flush=True)

    for task in range(start_task, params["tasks"]):
        n_classes = counts[task % len(counts)]
        classes = class_order[offset:offset + n_classes]
        offset += n_classes
        task_classes.append(classes)
        train_ids = torch.cat([classes_train[label] for label in classes])
        schedule = batches_for(np.arange(len(train_ids)), steps, params["batch_size"], rng)
        batch_hash = hashlib.sha256(train_ids[torch.from_numpy(schedule)].numpy().tobytes()).hexdigest()
        task_resets = np.zeros(width, dtype=np.int64)
        reset_counts.append(task_resets)
        if record_age_shadow:
            task_shadow = np.zeros((width, 2), dtype=np.int64)
        if arm == "fresh":
            if task not in paired_tasks:
                continue
            model, optimizer = initialize()

        training_x, training_y = normalize(x[train_ids]), y[train_ids]
        val_ids = torch.cat([classes_eval[label] for label in classes])
        validation_hash = hashlib.sha256(val_ids.numpy().tobytes()).hexdigest()
        validation_x = normalize(x_eval[val_ids]).permute(0, 3, 1, 2)
        validation_y = y_eval[val_ids]
        step_batches = torch.from_numpy(schedule)
        if decision_probe is not None:
            decision_probe.begin_task(task, step_batches, training_x, training_y, validation_x, validation_y,
                                      batch_hash, validation_hash)
        for step, indices in enumerate(step_batches, start=1):
            global_step = task * steps + step
            xb, yb = training_x[indices].permute(0, 3, 1, 2), training_y[indices]
            optimizer.zero_grad(set_to_none=True)
            logits, _, posts = model.forward_with_activations(xb)
            if recycler is not None:
                recycler.observe_activations(posts)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            if recycler is not None:
                recycler.observe_threshold_gradients(model, global_step, task)
                if record_age_shadow:
                    monitor = recycler.threshold_monitor
                    for layer, decision in enumerate(monitor.decisions):
                        age = recycler._snr_ages[layer]
                        base = recycler._snr_thresholds[layer]
                        eligible = fuzzy_snr_thresholds(
                            age, base, decision["short_gradient"], decision["long_gradient"], decision["ready"],
                            gain=monitor.cfg.gain, min_age=recycler.cfg.snr_min_age,
                            max_age=recycler.cfg.snr_tau_max, mode="age_only_early",
                        )["selected"]
                        task_shadow[layer] += [np.count_nonzero(eligible),
                                               np.count_nonzero(eligible & ~decision["selected"])]
                recycler.apply_recovery_gradient_boost(model, global_step)
            optimizer.step()

            if cbp is not None:
                task_resets += cbp.step(posts)
            if recycler is not None and recycler.due(global_step):
                if decision_probe is not None:
                    decision_probe.observe(step, global_step, model, optimizer, recycler, xb)
                event = recycler.run_event(model, optimizer, xb, xb, global_step, task)
                for layer, selected in event.recycled.items():
                    task_resets[layer] += selected.size
                if record_reset_events:
                    reset_events.append([global_step, [event.recycled[layer].tolist()
                                                       for layer in range(width)]])
                    if arm in SCORED_REPLAY_ARMS:
                        selection_events.append([global_step, {layer: scores.tolist()
                                                               for layer, scores in event.selection_scores.items()}])
            if step not in eval_steps:
                continue
            with torch.no_grad():
                logits = torch.cat([model(chunk) for chunk in validation_x.split(64)])
                label = torch.tensor(classes)[logits[:, classes].argmax(1)]
                records.append(dict(
                    task=task, step=step, batch_sha256=batch_hash, validation_sha256=validation_hash,
                    val_accuracy=logits.argmax(1).eq(validation_y).float().mean().item(),
                    within_accuracy=label.eq(validation_y).float().mean().item(),
                    output_grad_norm=model.fcs[-1].weight.grad.norm().item(),
                    val_loss=F.cross_entropy(logits, validation_y).item(),
                ))
        if recycler is not None:
            recycler.end_task(task)
        if record_age_shadow:
            age_shadow.append(task_shadow.tolist())
        elapsed = prior_elapsed + time.perf_counter() - started
        if checkpoint is not None:
            staging = checkpoint_path.with_suffix(".staging")
            torch.save(dict(identity=checkpoint_identity, torch_version=torch.__version__,
                            model=model.state_dict(), optimizer=optimizer.state_dict(),
                            recycler=recycler.state_dict() if recycler is not None else None,
                            cbp=cbp.state_dict() if cbp is not None else None,
                            stream_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                            task_classes=task_classes, records=records, reset_counts=reset_counts,
                            reset_events=reset_events, selection_events=selection_events, elapsed_s=elapsed,
                            **({"age_shadow": age_shadow} if record_age_shadow else {}),
                            **({"decision_probe": decision_probe.events} if decision_probe is not None else {})), staging)
            staging.replace(checkpoint_path)
        if (task + 1) % 5 == 0 or task + 1 == params["tasks"]:
            print(f"seed={seed} arm={arm} task={task + 1}/{params['tasks']} "
                  f"elapsed_s={elapsed:.1f}", flush=True)

    return dict(seed=seed, arm=arm, class_order=class_order, task_classes=task_classes, records=records,
                reset_counts=[values.tolist() for values in reset_counts], fixed_multiplier=multiplier,
                elapsed_s=prior_elapsed + time.perf_counter() - started, device="cpu",
                torch_version=torch.__version__, evaluation_split="validation" if heldout is None else "test",
                **({"cnn": architecture} if "cnn" in plan else {}),
                **({"reset_events": reset_events} if record_reset_events else {}),
                **({"selection_events": selection_events} if arm in SCORED_REPLAY_ARMS and record_reset_events else {}),
                **({"age_shadow": age_shadow} if record_age_shadow else {}),
                **({"manifest_sha256": recycler.cfg.schedule_sha256} if replay_manifest else {}))


def arm_multiplier(arm, calibration, plan, multiplier):
    if calibration:
        grid = {f"fixed{round(100 * value)}": value for value in plan["fixed_grid"]}
        if arm != "full" and arm not in grid:
            raise ValueError(f"Unknown calibration arm {arm}")
        return grid.get(arm)
    if arm not in plan["arms"]:
        raise ValueError(f"Unknown evaluation arm {arm}")
    if arm == "fixed":
        if multiplier not in plan["fixed_grid"]:
            raise ValueError("Fixed evaluation arm requires the selected multiplier")
        return multiplier
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--calibration", type=Path, help="Required for the fixed evaluation arm")
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    calibration = args.seed == plan["calibration_seed"]
    if not calibration and args.seed not in plan["evaluation_seeds"]:
        parser.error("Seed is outside the frozen study")
    if calibration != (args.test is None):
        parser.error("Calibration uses the train split. Evaluation requires --test.")
    multiplier = None
    if args.calibration is not None:
        from scripts.revision_cifar_methods_report import calibrate

        result = json.loads(args.calibration.read_bytes())
        checked = calibrate(args.root, plan, plan_hash)
        if result != checked:
            raise ValueError("Stored calibration differs from raw calibration runs")
        multiplier = result["chosen_multiplier"]
    dataset = images(args.train)
    heldout = None if calibration else test_images(args.test, plan["test_md5"])
    out = args.root / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        setting = arm_multiplier(arm, calibration, plan, multiplier)
        target = out / f"{arm}.json"
        if target.is_file():
            saved = json.loads(target.read_bytes())
            if (saved["plan_sha256"], saved["seed"], saved["arm"], saved["fixed_multiplier"]) != (
                    plan_hash, args.seed, arm, setting):
                raise ValueError(f"Output has a different plan or identity: {target}")
            continue
        payload = run(dataset, heldout, args.seed, arm, plan, multiplier=setting)
        payload["plan_sha256"] = plan_hash
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temp.replace(target)
        print(f"COMPLETE seed={args.seed} arm={arm} elapsed_s={payload['elapsed_s']:.1f}", flush=True)


if __name__ == "__main__":
    main()
