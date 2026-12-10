"""Measure the recovery multiplier's effect on one matched CNN reset."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.revision_cifar_5plus1 import PLAN
from scripts.revision_cifar_gate import images
from src.config import set_determinism
from src.interventions import recycle_neurons
from src.models import SmallCNN


def train_step(model, optimizer, images, labels, selected, boost):
    optimizer.zero_grad(set_to_none=True)
    F.cross_entropy(model(images), labels).backward()
    model.fcs[-1].weight.grad[:, :len(selected)].mul_(boost)
    optimizer.step()


def run(x, y, plan):
    mean = torch.tensor(plan["channel_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(plan["channel_std"]).view(1, 3, 1, 1)
    selected = np.array([0, 1, 2, 3])
    rows = []
    for seed in plan["seeds"]:
        set_determinism(seed)
        rng = np.random.default_rng(seed)
        classes = rng.choice(100, size=5, replace=False)
        train = np.concatenate([torch.where(y == label)[0].numpy()[plan["validation_per_class"]:]
                                for label in classes])
        batches = train[rng.integers(len(train), size=(112, plan["batch_size"]))]
        for name in ("sgd", "adam"):
            net = SmallCNN(channels=[16, 16], fc_dims=[100, 100], kernel_size=5, out_features=100,
                           generator=torch.Generator().manual_seed(seed))
            optimizer = (torch.optim.SGD(net.parameters(), lr=0.03, momentum=0.9)
                         if name == "sgd" else torch.optim.Adam(net.parameters(), lr=plan["learning_rate"]))
            for indices in batches[:12]:
                normalized = (x[indices].float() / 255 - mean) / std
                train_step(net, optimizer, normalized, y[indices], selected, 1.0)
            recycle_neurons(net, 3, selected, optimizer=optimizer,
                            weight_generator=torch.Generator().manual_seed(seed + 100))
            boosted_net, boosted_optimizer = copy.deepcopy((net, optimizer))
            measurements = {}
            for step, indices in enumerate(batches[12:], start=1):
                normalized = (x[indices].float() / 255 - mean) / std
                train_step(net, optimizer, normalized, y[indices], selected, 1.0)
                train_step(boosted_net, boosted_optimizer, normalized, y[indices], selected, 2.0)
                if step in (1, 25, 100):
                    normal = net.fcs[-1].weight.detach()[:, :len(selected)]
                    scaled = boosted_net.fcs[-1].weight.detach()[:, :len(selected)]
                    measurements[str(step)] = dict(normal_norm=normal.norm().item(),
                                                    scaled_norm=scaled.norm().item(),
                                                    paired_rms_difference=(scaled - normal).square().mean().sqrt().item())
            rows.append(dict(seed=seed, optimizer=name, steps=measurements))
    return dict(scope="paired diagnostic after forced last-hidden reset, no plasticity endpoint", results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    report = run(*images(args.train), plan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
