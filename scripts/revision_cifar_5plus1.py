"""Qualify a small real-label CIFAR-100 CNN stream with paired fresh starts."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.revision_cifar_gate import images
from src.config import set_determinism
from src.models import SmallCNN


PLAN = Path(__file__).resolve().parents[1] / "configs/revision/cifar100_5plus1_development.json"


def expected_classes(seed, benchmark, *, rng=None):
    rng = np.random.default_rng(seed) if rng is None else rng
    groups = benchmark.get("class_groups")
    if groups is not None:
        order = rng.permutation(len(groups))
        tasks = [groups[index] for index in order]
        return tasks, [label for task in tasks for label in task]
    order = rng.permutation(100).tolist()
    sizes = benchmark["classes_in_pair"]
    offset = 0
    tasks = []
    for task in range(benchmark["tasks"]):
        stop = offset + sizes[task % len(sizes)]
        tasks.append(order[offset:stop])
        offset = stop
    if offset > len(order):
        raise ValueError("Benchmark uses more classes than the source dataset")
    return tasks, order


def batches_for(indices, updates, batch_size, rng):
    samples = updates * batch_size
    epochs = (samples + len(indices) - 1) // len(indices)
    stream = np.concatenate([rng.permutation(indices) for _ in range(epochs)])
    return stream[:samples].reshape(updates, batch_size)


@torch.no_grad()
def fixed_probe(net, get_x, probe):
    sums = [torch.zeros(width, dtype=torch.float64) for width in net.hidden_dims]
    sizes = [0] * len(sums)
    for indices in probe.split(64):
        _, _, post = net.forward_with_activations(get_x(indices))
        for layer, activation in enumerate(post):
            units = activation.movedim(1, -1).flatten(0, -2)
            sums[layer] += units.abs().sum(0, dtype=torch.float64)
            sizes[layer] += len(units)
    return [dict(exact_silent=(total == 0).tolist(), mean_abs=(total / count).tolist())
            for total, count in zip(sums, sizes)]


def run(x, y, seed, plan, *, head_reset=False):
    set_determinism(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(100).tolist()
    by_class = [torch.where(y == label)[0] for label in range(100)]
    n_val = plan["validation_per_class"]
    probe = torch.cat([ids[:plan["probe_per_class"]] for ids in by_class])
    mean = torch.tensor(plan["channel_mean"]).reshape(1, 3, 1, 1)
    std = torch.tensor(plan["channel_std"]).reshape(1, 3, 1, 1)

    def get_x(indices):
        return (x[indices].float() / 255 - mean) / std

    def initialize():
        net = SmallCNN(channels=[16, 16], fc_dims=[100, 100], out_features=100,
                       kernel_size=5, generator=torch.Generator().manual_seed(seed))
        return net, torch.optim.Adam(net.parameters(), lr=plan["learning_rate"])

    continuous = initialize()
    initial_head = copy.deepcopy(continuous[0].fcs[-1].state_dict()) if head_reset else None
    update_count = plan["updates_per_task"]
    eval_steps = set(plan["eval_steps"])
    paired_tasks = set(plan["late_hard_tasks_zero_based"])
    records, activity, task_classes = [], [], []
    offset = 0
    class_counts = plan["classes_in_pair"]
    for task in range(plan["tasks"]):
        n_classes = class_counts[task % len(class_counts)]
        classes = order[offset:offset + n_classes]
        offset += n_classes
        task_classes.append(classes)
        train = torch.cat([by_class[label][n_val:] for label in classes])
        val = torch.cat([by_class[label][:n_val] for label in classes])
        val_y = y[val]
        schedule = batches_for(train.numpy(), update_count, plan["batch_size"], rng)
        schedule_hash = hashlib.sha256(schedule.tobytes()).hexdigest()
        arms = [("continuous", continuous)]
        if task in paired_tasks:
            arms.append(("fresh", initialize()))
            if initial_head is not None:
                branch_model, branch_optimizer = copy.deepcopy(continuous)
                branch_head = branch_model.fcs[-1]
                branch_head.load_state_dict(initial_head)
                for param in branch_head.parameters():
                    branch_optimizer.state.pop(param, None)
                arms.append(("head_reset", (branch_model, branch_optimizer)))
        for arm, (net, optimizer) in arms:
            for step, indices in enumerate(torch.from_numpy(schedule), start=1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(get_x(indices)), y[indices])
                loss.backward()
                optimizer.step()
                if step not in eval_steps:
                    continue
                with torch.no_grad():
                    logits = torch.cat([net(get_x(chunk)) for chunk in val.split(64)])
                    val_acc = logits.argmax(1).eq(val_y).float().mean().item()
                    label = torch.tensor(classes)[logits[:, classes].argmax(1)]
                    within_acc = label.eq(val_y).float().mean().item()
                records.append(dict(arm=arm, task=task, step=step, batch_sha256=schedule_hash,
                                    val_accuracy=val_acc, within_accuracy=within_acc,
                                    output_grad_norm=net.fcs[-1].weight.grad.norm().item(),
                                    val_loss=F.cross_entropy(logits, val_y).item()))
            print(f"seed={seed} task={task + 1}/{plan['tasks']} arm={arm}", flush=True)
        activity.append(fixed_probe(continuous[0], get_x, probe))
    return dict(seed=seed, task_classes=task_classes, records=records, activity=activity)


def summarize(result, plan):
    def arm_records(arm):
        return {(r["task"], r["step"]): r for r in result["records"] if r["arm"] == arm}

    fresh, continuous = arm_records("fresh"), arm_records("continuous")
    expected = {(task, step) for task in plan["late_hard_tasks_zero_based"]
                for step in plan["eval_steps"]}
    if set(fresh) != expected or any(fresh[k]["batch_sha256"] != continuous[k]["batch_sha256"] for k in expected):
        raise ValueError("Missing or mismatched fresh/continued tasks")
    final = plan["updates_per_task"]
    early = [key for key in expected if key[1] != final]
    early_gap = 100 * float(np.mean([fresh[k]["val_accuracy"] - continuous[k]["val_accuracy"] for k in early]))
    final_gap = 100 * float(np.mean([fresh[k]["val_accuracy"] - continuous[k]["val_accuracy"]
                                   for k in expected if k[1] == final]))
    final_within = {arm: 100 * float(np.mean([data[k]["within_accuracy"] for k in expected if k[1] == final]))
                    for arm, data in (("fresh", fresh), ("continuous", continuous))}
    healthy = all(row["output_grad_norm"] > 0 and np.isfinite(row["output_grad_norm"])
                  and np.isfinite(row["val_loss"]) for data in (fresh, continuous) for row in (data[k] for k in expected))
    healthy &= min(final_within.values()) >= plan["gate_min_final_within_task_accuracy_pct"]
    counts = []
    for boundaries in zip(*result["activity"]):
        silent = np.array([b["exact_silent"] for b in boundaries])
        mean_abs = np.array([b["mean_abs"] for b in boundaries])
        dormant = mean_abs <= 0.1 * mean_abs.mean(axis=1, keepdims=True)
        counts.append(dict(silent_transitions=int(silent[:-1].sum()),
                           reactivations=int((silent[:-1] & ~silent[1:]).sum()),
                           discordant=int((dormant != (mean_abs < 0.01)).sum()), observations=silent.size))
    out = dict(early_fresh_minus_continuous_pp=early_gap, final_fresh_minus_continuous_pp=final_gap,
               final_within_task_pct=final_within, healthy=healthy,
               passes=bool(healthy and early_gap > plan["gate_min_early_gap_pp"]), activity=counts)
    head = arm_records("head_reset")
    if head:
        if set(head) != expected or any(head[k]["batch_sha256"] != continuous[k]["batch_sha256"] for k in expected):
            raise ValueError("Missing or mismatched head-reset tasks")
        out["head_reset"] = {
            "early_head_minus_continuous_pp": 100 * float(np.mean([
                head[k]["val_accuracy"] - continuous[k]["val_accuracy"] for k in early
            ])),
            "early_fresh_minus_head_pp": 100 * float(np.mean([
                fresh[k]["val_accuracy"] - head[k]["val_accuracy"] for k in early
            ])),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--head-reset", action="store_true", help="Add a head-only fresh branch at paired tasks")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    if args.seed not in plan["seeds"]:
        parser.error("--seed must be declared in the plan")
    result = run(*images(args.train), args.seed, plan, head_reset=args.head_reset)
    summary = summarize(result, plan)
    payload = dict(plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                   torch_version=torch.__version__, summary=summary, **result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False) + "\n")
    temp.replace(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
