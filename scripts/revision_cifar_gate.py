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
from scripts.revision_mnist import PLAN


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


def run(x, labels, seed, plan):
    rng = np.random.default_rng(seed)
    order = rng.permutation(100)
    mapped = torch.from_numpy(np.argsort(order))[labels]
    by_class = [torch.where(mapped == k)[0] for k in range(100)]
    def initialize():
        net = SmallCNN(channels=plan["channels"], fc_dims=plan["fc"], out_features=100,
                       generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.SGD(net.parameters(), lr=plan["learning_rate"], momentum=plan["momentum"])
        return net, opt

    continuous = initialize()
    rows = []
    for stage in range(plan["stages"]):
        k = plan["classes_per_stage"] * (stage + 1)
        train = torch.cat([ids[50:] for ids in by_class[:k]])
        validation = torch.cat([ids[:50] for ids in by_class[:k]])
        batches = train[rng.integers(len(train), size=(plan["updates_per_stage"], plan["batch_size"]))]
        schedule_hash = hashlib.sha256(batches.numpy().tobytes()).hexdigest()
        for arm, (net, optimizer) in (("continuous", continuous), ("fresh", initialize())):
            t0 = time.perf_counter()
            for step, ids in enumerate(batches, 1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(inputs(x, ids))[:, :k], mapped[ids])
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"),
                                                      error_if_nonfinite=True).item()
                optimizer.step()
                if step not in (plan["updates_per_stage"] // 2, plan["updates_per_stage"]):
                    continue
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
    return dict(seed=seed, class_order=order.tolist(), records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plan", type=Path, help="Standalone gate configuration")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())["cifar100_gate"]
    if args.plan is not None:
        plan = json.loads(args.plan.read_text())
    x, y = images(args.train)
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in plan["seeds"]:
        set_determinism(seed)
        result = run(x,y,seed,plan)
        result["config"] = plan
        result["torch_version"] = torch.__version__
        prefix = plan.get("run_prefix", "revision_dev_cifar100_gate")
        target = args.out / f"{prefix}_s{seed}.json"
        target.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
