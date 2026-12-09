"""Development-only fresh-start control on an abbreviated incremental CIFAR-100 stream."""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import set_determinism
from src.models import SmallCNN

DEFAULT_PLAN = Path(__file__).resolve().parents[1] / "configs/revision/development.json"


def images(path):
    # The official Python release uses pickle. Check the known bytes before loading.
    if hashlib.md5(path.read_bytes()).hexdigest() != "16019d7e3df5f24257cddd939b257f8d":
        raise ValueError("Expected the original CIFAR-100 Python train file")
    with path.open("rb") as file:
        data = pickle.load(file, encoding="bytes")
    x = torch.from_numpy(data[b"data"].reshape(-1, 3, 32, 32))
    y = torch.tensor(data[b"fine_labels"])
    return x, y


def inputs(x, idx):
    return (x[idx].float() / 255 - 0.5) / 0.25


def run(x, labels, seed, plan, *, device="cpu", fresh_sentinel=False):
    rng = np.random.default_rng(seed)
    order = rng.permutation(100)
    mapped = torch.from_numpy(np.argsort(order))[labels]
    by_class = [torch.where(mapped == k)[0] for k in range(100)]
    x = x.to(device)
    mapped = mapped.to(device)
    updates = plan["updates_per_stage"]
    eval_steps = {updates // 2, updates}
    def initialize():
        net = SmallCNN(channels=plan["channels"], fc_dims=plan["fc"], out_features=100,
                       norm=plan.get("norm", "none"),
                       generator=torch.Generator().manual_seed(seed)).to(device)
        opt = torch.optim.SGD(net.parameters(), lr=plan["learning_rate"], momentum=plan["momentum"],
                              weight_decay=plan.get("weight_decay", 0.0))
        return net, opt

    continuous = None if fresh_sentinel else initialize()
    rows = []
    for stage in range(plan["stages"]):
        k = plan["classes_per_stage"] * (stage + 1)
        train = torch.cat([ids[50:] for ids in by_class[:k]])
        batches = train[rng.integers(len(train), size=(updates, plan["batch_size"]))]
        if fresh_sentinel and stage not in plan["fresh_sentinel_stages"]:
            continue
        validation = torch.cat([ids[:50] for ids in by_class[:k]]).to(device)
        schedule_hash = hashlib.sha256(batches.numpy().tobytes()).hexdigest()
        batches = batches.to(device)
        arms = [("fresh", initialize())] if fresh_sentinel else [
            ("continuous", continuous), ("fresh", initialize())]
        for arm, (net, optimizer) in arms:
            for group in optimizer.param_groups:
                group["lr"] = plan["learning_rate"]
            t0 = time.perf_counter()
            for step, ids in enumerate(batches, 1):
                if step in plan.get("lr_drop_steps", ()):
                    for group in optimizer.param_groups:
                        group["lr"] *= plan["lr_drop_factor"]
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(inputs(x, ids))[:, :k], mapped[ids])
                loss.backward()
                # This records the actual norm at the declared evaluation steps.
                if step in eval_steps:
                    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"),
                                                          error_if_nonfinite=True).item()
                optimizer.step()
                if step not in eval_steps:
                    continue
                net.eval()
                with torch.no_grad():
                    logits = torch.cat([net(inputs(x, v))[:, :k] for v in validation.split(128)])
                    y = mapped[validation]
                    correct = logits.argmax(1).eq(y)
                    new = y >= k - plan["classes_per_stage"]
                    rows.append(dict(seed=seed, arm=arm, stage=stage, seen_classes=k, step=step,
                        val_accuracy=correct.float().mean().item(), new_accuracy=correct[new].float().mean().item(),
                        within_new_accuracy=(logits[new, -plan["classes_per_stage"]:].argmax(1)
                            == y[new]-k+plan["classes_per_stage"]).float().mean().item(),
                        loss=F.cross_entropy(logits,y).item(), last_gradient_norm=norm,
                        chance=1/k, batch_sha256=schedule_hash, elapsed_s=time.perf_counter()-t0))
                net.train()
            print(f"seed={seed} stage={stage} arm={arm} "
                  f"validation={rows[-1]['val_accuracy']:.4f} "
                  f"new={rows[-1]['new_accuracy']:.4f} "
                  f"within_new={rows[-1]['within_new_accuracy']:.4f}", flush=True)
    return dict(seed=seed, class_order=order.tolist(), records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plan", type=Path, help="Standalone gate configuration")
    parser.add_argument("--fresh-sentinel", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, help="Run one declared seed in its own job")
    args = parser.parse_args()
    plan = (json.loads(DEFAULT_PLAN.read_text())["cifar100_gate"] if args.plan is None
            else json.loads(args.plan.read_text()))
    x, y = images(args.train)
    args.out.mkdir(exist_ok=True, parents=True)
    seeds = [plan["fresh_sentinel_seed"]] if args.fresh_sentinel else plan["seeds"]
    if args.seed is not None:
        if args.seed not in seeds:
            parser.error("--seed must be declared in the selected phase of the plan")
        seeds = [args.seed]
    for seed in seeds:
        set_determinism(seed)
        result = run(x, y, seed, plan, device=args.device, fresh_sentinel=args.fresh_sentinel)
        result["device"] = args.device
        result["config"] = plan
        result["torch_version"] = torch.__version__
        prefix = plan.get("run_prefix", "revision_dev_cifar100_gate")
        if args.fresh_sentinel:
            prefix += "_fresh_sentinel"
        target = args.out / f"{prefix}_s{seed}.json"
        target.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
