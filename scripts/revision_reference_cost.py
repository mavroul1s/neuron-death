"""Time the published CIFAR backbone locally and exercise the official CBP channel reset."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from lop.algos.res_gnt import ResGnT
from lop.nets.torchvision_modified_resnet import build_resnet18, kaiming_init_resnet_module
from scripts.revision_cifar_gate import images, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    x, y = images(args.train)
    index = torch.where(y < 5)[0]
    batches = index[torch.randperm(len(index), generator=torch.Generator().manual_seed(101))[:900]].reshape(10,90)
    report = {}
    for kind in ("base", "cbp"):
        torch.manual_seed(101)
        net = build_resnet18(100, torch.nn.BatchNorm2d).to(args.device)
        net.apply(kaiming_init_resnet_module)
        opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
        gnt = ResGnT(net, "relu", replacement_rate=1e-5, maturity_threshold=1000,
                     decay_rate=.99, util_type="contribution", device=args.device)
        durations = []
        for ids in batches:
            features = [] if kind == "cbp" else None
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = net(inputs(x, ids).to(args.device), features)[:, :5]
            loss = F.cross_entropy(logits, y[ids].to(args.device))
            loss.backward()
            opt.step()
            if features is not None:
                gnt.gen_and_test(features)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            durations.append(time.perf_counter()-t0)
        median = torch.tensor(durations[2:], dtype=torch.float64).quantile(.5).item()
        report[kind] = dict(device=args.device, batch_size=90, torch=torch.__version__,
            threads=torch.get_num_threads(), seconds=durations, median_step_s=median,
            projected_compute_hours=median*1050000/3600, loss=float(loss.detach()),
            batch_sha256=hashlib.sha256(batches.numpy().tobytes()).hexdigest())
        if kind == "cbp":
            assert all(torch.all(age==10) for age in gnt.ages)
            # Controlled fixture at maturity and a single accumulated replacement.
            # Exercise the native operation with the same rate and utility.
            for age in gnt.ages:
                age.fill_(1000)
            gnt.accumulated_num_features_to_replace[0] = 1.
            ids_by_layer, counts = gnt.test_features(features)
            assert counts[0] == 1 and sum(counts) == 1
            gnt.gen_new_features(ids_by_layer, counts)
            idx = ids_by_layer[0]
            assert torch.all(gnt.ages[0][idx]==0)
            assert torch.all(gnt.weight_layers[1].weight[:,idx]==0)
            assert torch.all(gnt.bn_layers[0].running_var[idx]==1)
            report[kind]["maturity_fixture_resets"] = sum(counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
