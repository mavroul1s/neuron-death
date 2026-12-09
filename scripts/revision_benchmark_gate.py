"""Audit paired benchmark development gates against criteria in their plans."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import hashable_config


def fashion_screen(root, plan):
    from src.analysis.stats import iqm

    start, stop = plan["late_window"]
    rows = []
    for seed in plan["seeds"]:
        arms, configs = {}, {}
        for arm in plan["arm"]:
            run_id = f"{plan['run_prefix']}_{arm}_s{seed}"
            path = root / f"s{seed}" / run_id
            summary = json.loads((path / "summary.json").read_text())
            config = json.loads((path / "config.json").read_text())
            if summary["status"] != "complete" or config["seed"] != seed:
                raise ValueError(f"{run_id} has incomplete or wrong-seed results")
            design = hashable_config(config)
            configs[arm] = {k: v for k, v in design.items() if k not in ("run_id", "notes")}
            tasks = pd.read_parquet(path / "tasks.parquet")
            tasks = tasks.loc[tasks.probe_point.eq("task_end")].sort_values("task_idx")
            if list(tasks.task_idx) != list(range(plan["tasks"])) or tasks.n_recycled.any():
                raise ValueError(f"{run_id} has a different task or reset schedule")
            arms[arm] = tasks.set_index("task_idx")
        continuous, fresh = arms["none"], arms["fresh"]
        if configs["none"] != configs["fresh"] or not continuous.global_step.equals(fresh.global_step):
            raise ValueError(f"unpaired Fashion runs on seed {seed}")
        row = dict(seed=seed)
        for name, trajectory in (("continuous", continuous), ("fresh", fresh)):
            late = trajectory.loc[start:stop]
            row[f"{name}_early_iqm_pct"] = 100 * iqm(trajectory.loc[:stop-start, "probe_accuracy"])
            row[f"{name}_late_iqm_pct"] = 100 * iqm(late.probe_accuracy)
            row[f"{name}_late_online_iqm_pct"] = 100 * iqm(late.online_accuracy)
            row[f"{name}_min_grad_norm"] = float(late.grad_norm_output_layer.min())
            row[f"{name}_healthy"] = bool(
                np.isfinite(late[["mean_loss", "probe_accuracy", "grad_norm_output_layer"]]).to_numpy().all()
                and row[f"{name}_late_iqm_pct"] >= plan["health_min_heldout_accuracy_pct"]
                and row[f"{name}_min_grad_norm"] > 0
            )
        row["fresh_minus_continuous_pp"] = row["fresh_late_iqm_pct"] - row["continuous_late_iqm_pct"]
        row["passes"] = (row["continuous_healthy"] and row["fresh_healthy"]
                         and row["fresh_minus_continuous_pp"] > plan["pair_min_gap_pp"])
        rows.append(row)
    return dict(benchmark="fashion_mnist_transfer_development", rows=rows,
                passes=all(row["passes"] for row in rows), late_window=plan["late_window"])


def cifar_screen(root, plan, *, sentinel):
    pre = "_fresh_sentinel" if sentinel else ""
    seeds = [plan["fresh_sentinel_seed"]] if sentinel else plan["seeds"]
    stages = plan["fresh_sentinel_stages"] if sentinel else list(
        range(plan["paired_window"][0], plan["paired_window"][1] + 1))
    rows = []
    for seed in seeds:
        path = root / f"{plan['run_prefix']}{pre}_s{seed}.json"
        data = json.loads(path.read_text())
        if data["seed"] != seed or data["config"] != plan:
            raise ValueError(f"config or seed mismatch in {path}")
        d = pd.DataFrame(data["records"])
        final = d[(d.step == plan["updates_per_stage"]) & d.stage.isin(stages)]
        arms = ["fresh"] if sentinel else ["fresh", "continuous"]
        observed = {arm: final[final.arm.eq(arm)].sort_values("stage") for arm in arms}
        if any(list(values.stage) != stages for values in observed.values()):
            raise ValueError(f"incomplete {path}")
        keys = ["last_gradient_norm", "loss", "val_accuracy", "new_accuracy", "within_new_accuracy"]
        for stage, rec in observed["fresh"].set_index("stage").iterrows():
            row = dict(seed=seed, stage=int(stage), seen_classes=int(rec.seen_classes),
                       chance_pct=100 * rec.chance)
            row.update({f"fresh_{k}_pct": 100 * rec[k] for k in ("val_accuracy", "new_accuracy", "within_new_accuracy")})
            row["fresh_passes"] = bool(
                np.isfinite(rec[keys].astype(float)).all() and rec.last_gradient_norm > 0
                and 100 * (rec.val_accuracy - rec.chance) >= plan["fresh_gate_min_above_chance_pp"]
                and row["fresh_within_new_accuracy_pct"] >= plan["fresh_gate_min_within_new_pct"]
            )
            if not sentinel:
                cont = observed["continuous"].set_index("stage").loc[stage]
                if rec.batch_sha256 != cont.batch_sha256:
                    raise ValueError(f"unpaired batches for seed {seed}, stage {stage}")
                row["fresh_minus_continuous_new_pp"] = 100 * (rec.new_accuracy - cont.new_accuracy)
                row["continuous_passes"] = bool(
                    np.isfinite(cont[keys].astype(float)).all()
                    and cont.last_gradient_norm > 0 and cont.val_accuracy > cont.chance
                )
            row["fresh_elapsed_s"] = float(rec.elapsed_s)
            rows.append(row)
    passes = all(row["fresh_passes"] for row in rows)
    per_seed = None
    if not sentinel:
        d = pd.DataFrame(rows)
        per_seed = d.groupby("seed").fresh_minus_continuous_new_pp.mean().to_dict()
        passes = (passes and d.continuous_passes.all()
                  and all(gap > plan["paired_gate_min_gap_pp"] for gap in per_seed.values()))
    return dict(benchmark="cifar100_development", fresh_sentinel=sentinel,
                passes=bool(passes), per_seed_gap_pp=per_seed, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("fashion", "cifar", "cifar-sentinel"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    report = (fashion_screen(args.root, plan) if args.kind == "fashion"
              else cifar_screen(args.root, plan, sentinel=args.kind == "cifar-sentinel"))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
