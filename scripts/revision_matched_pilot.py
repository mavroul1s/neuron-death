"""Calibrate a fixed multiplier by dose and audit the paired Fashion development runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_fuzzy_v21_extract import bootstrap_contrast
from src.analysis.stats import iqm
from src.config import config_hash, hashable_config


def run_dir(root, plan, seed, arm):
    return root / f"s{seed}" / f"{plan['run_prefix']}_{arm}_s{seed}"


def task_table(path, plan):
    summary = json.loads((path / "summary.json").read_text())
    config = json.loads((path / "config.json").read_text())
    tasks = pd.read_parquet(path / "tasks.parquet")
    tasks = tasks.loc[tasks.probe_point.eq("task_end")].set_index("task_idx").sort_index()
    if (summary["config_hash"] != config_hash(config) or summary["status"] != "complete"
            or list(tasks.index) != list(range(plan["tasks"]))):
        raise ValueError(f"{path.name} is incomplete or inconsistent")
    keys = ["online_accuracy", "probe_accuracy", "mean_loss", "grad_norm_output_layer"]
    if not np.isfinite(tasks[keys]).to_numpy().all():
        raise ValueError(f"nonfinite output in {path.name}")
    return tasks


def calibrate(root, plan):
    seed = plan["calibration_seed"]
    donor = task_table(run_dir(root, plan, seed, "candidate"), plan)
    target = int(donor.n_recycled.sum())
    counts = {}
    for value in plan["fixed_grid"]:
        arm = f"fixed{value}"
        table = task_table(run_dir(root, plan, seed, arm), plan)
        counts[arm] = int(table.n_recycled.sum())
    chosen = min(counts, key=lambda a: (abs(counts[a]-target), counts[a], -int(a[5:])))
    return dict(seed=seed, chosen=chosen, candidate_resets=target, fixed_resets=counts,
                criterion=plan["fixed_calibration_rule"])


def report(root, plan, calibration):
    start, stop = plan["late_window"]
    arms = ["none", "fresh", "snr", "cbp", "full", "candidate", "age", "recovery",
            "fixed75", calibration["chosen"], "replay_snr", "replay_random"]
    outcomes, metrics, doses = {}, [], []
    for seed in plan["seeds"]:
        candidate = None
        paired = None
        for arm in arms:
            path = run_dir(root, plan, seed, arm)
            tasks = task_table(path, plan)
            late = tasks.loc[start:stop]
            config = json.loads((path / "config.json").read_text())
            design = {k:v for k,v in hashable_config(config).items() if k not in ("run_id", "recycling", "notes")}
            design["steps"] = tasks.global_step.to_list()
            if paired is not None and paired != design:
                raise ValueError(f"unpaired run {path.name}")
            paired = design
            outcomes.setdefault(arm, []).append(late.probe_accuracy.to_numpy())
            count = int(tasks.n_recycled.sum())
            metrics.append(dict(seed=seed, arm=arm, resets=count,
                heldout_pct=float(100*iqm(late.probe_accuracy)), online_pct=float(100*iqm(late.online_accuracy))))
            if not count:
                if arm in ("candidate", "replay_random", "replay_snr"):
                    raise ValueError(f"missing donor/recipient events for {path.name}")
                continue
            events = pd.read_parquet(path / "recycling.parquet", columns=["step", "layer_idx", "k", "task_idx"])
            events = events.sort_values(["step", "layer_idx"]).reset_index(drop=True)
            if int(events.k.sum()) != count or events.duplicated(["step", "layer_idx"]).any():
                raise ValueError(f"invalid reset count or repeated event in {path.name}")
            if arm == "candidate":
                candidate = events
            elif arm.startswith("replay_"):
                pd.testing.assert_frame_equal(candidate, events, check_dtype=False)
            windows = pd.cut(events.task_idx, bins=[-1,start-1,stop], labels=["before_late","late"])
            for (layer, window), rows in events.groupby(["layer_idx", windows], observed=True):
                doses.append(dict(seed=seed, arm=arm, layer=int(layer), window=window, resets=int(rows.k.sum())))
    matrices = {arm: np.stack(scores) for arm, scores in outcomes.items()}
    candidate = {
        arm: contrast(matrices["candidate"], scores, plan["seeds"])
        for arm, scores in matrices.items() if arm != "candidate"
    }
    original_controls = ("none", "snr", "cbp", "age", "recovery", "fixed75", calibration["chosen"])
    original = {
        arm: contrast(matrices["full"], matrices[arm], plan["seeds"])
        for arm in original_controls
    }
    replay = contrast(matrices["replay_snr"], matrices["replay_random"], plan["seeds"])
    return dict(calibration=calibration, late_window=plan["late_window"], runs=metrics,
                reset_doses=doses, heldout_candidate_minus=candidate,
                heldout_original_minus=original, heldout_snr_replay_minus_random_replay=replay)


def contrast(target, comparator, seeds):
    raw = bootstrap_contrast([target, comparator], [1,-1], confidence=.95,
                             n_bootstrap=10000, seed=111, scale=100)
    return dict(point=raw["point"], lo=raw["ci_lo"], hi=raw["ci_hi"],
                per_seed_pp={str(s): float(100*(iqm(a)-iqm(b)))
                             for s,a,b in zip(seeds, target, comparator)})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    calibration = calibrate(args.root, plan)
    data = calibration if args.phase == "calibrate" else report(args.root, plan, calibration)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(calibration["chosen"])


if __name__ == "__main__":
    main()
