"""Summarize paired development trajectories, reset dosage, cost and CIFAR controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.fuzzy_comparison import seed_block_bootstrap
from src.analysis.stats import iqm
from src.config import config_hash


def compile_runs(root):
    records, scores, doses, schedules = [], {}, [], {}
    for run in sorted(root.glob("revision_dev_*/summary.json")):
        path = run.parent
        cfg = json.loads((path / "config.json").read_text())
        summary = json.loads(run.read_text())
        seed = cfg["seed"]
        name = cfg["data"]["name"].removeprefix("permuted_")
        arm = cfg["run_id"].removeprefix(f"revision_dev_{name}_").removesuffix(f"_s{seed}")
        if summary["config_hash"] != config_hash(cfg) or summary["status"] != "complete":
            raise ValueError(f"Unverified configuration for {path.name}")
        tasks = pd.read_parquet(path/"tasks.parquet").query("probe_point == 'task_end'").set_index("task_idx").sort_index()
        if list(tasks.index) != list(range(20)) or tasks.global_step.iloc[-1] != 640:
            raise ValueError(f"Incomplete development trajectory {path.name}")
        late = tasks.loc[16:19]
        resets = int(tasks.n_recycled.sum())
        scores.setdefault((name,arm), {})[seed] = late.online_accuracy.to_numpy()
        if resets:
            counts = pd.read_parquet(path/"recycling.parquet")[["step","layer_idx","k"]]
            if counts.duplicated(["step","layer_idx"]).any() or counts.k.sum() != resets:
                raise ValueError(f"Inconsistent dose for {path.name}")
            counts = counts.assign(window=np.where(counts.step<=512,"before_T_update","after_T_update"))
            for (layer,window), frame in counts.groupby(["layer_idx","window"]):
                doses.append(dict(dataset=name,seed=seed,arm=arm,layer=int(layer),window=window,resets=int(frame.k.sum())))
            schedules[name,seed,arm] = counts.sort_values(["step","layer_idx"]).reset_index(drop=True)
        records.append(dict(dataset=name, arm=arm, seed=seed, config_hash=config_hash(cfg),
            late_iqm_pct=100*iqm(late.online_accuracy), late_probe_iqm_pct=100*iqm(late.probe_accuracy),
            resets=resets, seconds=summary["wall_time_s"], device=summary["device"]))
    for (name,seed,arm), frame in schedules.items():
        if arm.startswith("replay_"):
            pd.testing.assert_frame_equal(frame,schedules[name,seed,"candidate"])
    return pd.DataFrame(records), scores, pd.DataFrame(doses)


def contrasts(scores):
    records = []
    for (name,arm), pairs in scores.items():
        if arm=="candidate" or set(pairs) != {101,102,103}:
            continue
        a = np.stack([scores[name,"candidate"][s] for s in sorted(pairs)])
        b = np.stack([pairs[s] for s in sorted(pairs)])
        estimate = seed_block_bootstrap(a,b,n_bootstrap=5000,seed=101)
        records.append(dict(dataset=name, comparator=arm, delta_pp=100*estimate.point,
            lo_pp=100*estimate.lo, hi_pp=100*estimate.hi,
            **{f"seed_{s}_pp":100*(iqm(x)-iqm(y)) for s,x,y in zip(sorted(pairs),a,b)}))
    return pd.DataFrame(records)


def gate_rows(root):
    results = []
    for f in sorted(root.glob("cifar100-gate*/*.json")):
        raw = json.loads(f.read_text())
        d = pd.DataFrame(raw["records"])
        final = d[(d.stage>=15) & (d.step==raw["config"]["updates_per_stage"])]
        base = final.set_index(["arm","stage"]).sort_index()
        fresh, cont = base.loc["fresh"], base.loc["continuous"]
        if len(fresh)!=5 or not fresh.batch_sha256.equals(cont.batch_sha256):
            raise ValueError("Unpaired CIFAR batches")
        results.append(dict(seed=raw["seed"], updates=raw["config"]["updates_per_stage"],
            new_gap_pp=100*(fresh.new_accuracy-cont.new_accuracy).mean(),
            fresh_all_pct=100*fresh.val_accuracy.mean(), continuous_all_pct=100*cont.val_accuracy.mean(),
            fresh_within_new_pct=100*fresh.within_new_accuracy.mean(),
            continuous_within_new_pct=100*cont.within_new_accuracy.mean(),
            chance_pct=100*fresh.chance.mean(), min_gradient=final.last_gradient_norm.min(),
            max_loss=final.loss.max(),seconds=d[d.step==raw["config"]["updates_per_stage"]].elapsed_s.sum()))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/revision"))
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    runs, scores, doses = compile_runs(opt.root)
    for name, result in (("runs",runs), ("paired",contrasts(scores)), ("resets",doses),
                         ("cifar100",gate_rows(opt.root))):
        result.to_csv(opt.out/f"{name}.csv",index=False)
    latency = []
    for f in sorted(opt.root.glob("reconnection/*/reconnection.csv")):
        cfg = json.loads((f.parent/"config.json").read_text())
        d = pd.read_csv(f)
        row = dict(run_id=f.parent.name, seed=cfg["seed"], resets=len(d))
        observed = d[d.status=="observed"].latency
        row.update(observed=len(observed), censored=len(d)-len(observed),
                   observed_median=float(observed.median()), observed_p90=float(observed.quantile(.9)))
        latency.append(row)
    pd.DataFrame(latency).to_csv(opt.out/"reconnection.csv",index=False)


if __name__ == "__main__":
    main()
