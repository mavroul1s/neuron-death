"""Audit the fixed-cohort replay experiment without partial-seed inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from scripts.revision_matched_pilot import run_dir, task_table
from src.analysis.stats import iqm
from src.config import hashable_config

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/revision/fashion_replay_confirmation.json"


def paired_effect(values, confidence):
    d = np.asarray(values, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("Paired effects require at least two finite seed differences")
    center = float(d.mean())
    sd = float(d.std(ddof=1))
    half = float(t.ppf((1 + confidence) / 2, len(d) - 1) * sd / np.sqrt(len(d)))
    return dict(mean_pp=center, lower_pp=center - half, upper_pp=center + half,
                sd_pp=sd, confidence=confidence, n_seeds=len(d))


def checked_counts(path, plan, config, tasks):
    columns = ["step", "layer_idx", "task_idx", "k"]
    counts = pd.read_parquet(path / "recycling.parquet", columns=columns)
    counts = counts.sort_values(["step", "layer_idx"]).reset_index(drop=True)
    steps_per_task = plan["examples_per_task"] // plan["batch_size"]
    widths = dict(enumerate(plan["widths"]))
    limits = counts.layer_idx.map(widths)
    counts_by_task = counts.groupby("task_idx").k.sum().reindex(tasks.index, fill_value=0)
    if (counts.duplicated(["step", "layer_idx"]).any()
            or not counts.groupby("step").size().eq(len(widths)).all()
            or not ((counts.k >= 0) & (counts.k <= limits)).all()
            or not counts.step.between(1, steps_per_task * plan["tasks"]).all()
            or not counts.task_idx.eq((counts.step - 1) // steps_per_task).all()
            or not counts_by_task.eq(tasks.n_recycled).all()):
        raise ValueError(f"Inconsistent recycling records: {path}")
    if config["recycling"]["kind"] == "snr_dose_yoked":
        manifest_path = Path(config["recycling"]["yoked_schedule_path"])
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if manifest_hash != config["recycling"]["schedule_sha256"]:
            raise ValueError(f"Changed replay manifest: {path}")
    return counts


def audit(root, plan):
    summaries = []
    lo, hi = plan["late_window"]
    expected_steps = (np.arange(1, plan["tasks"] + 1)
                      * (plan["examples_per_task"] // plan["batch_size"])).tolist()
    expected_recyclers = {"full": "snr_fuzzy_recovery", "replay_snr": "snr_dose_yoked",
                          "replay_random": "snr_dose_yoked"}
    for seed in plan["seeds"]:
        row = dict(seed=seed)
        design = donor = None
        for arm in plan["arms"]:
            path = run_dir(root, plan, seed, arm)
            tasks = task_table(path, plan)
            config = json.loads((path / "config.json").read_text())
            summary = json.loads((path / "summary.json").read_text())
            key = {k: v for k, v in hashable_config(config).items() if k not in ("run_id", "recycling")}
            if design is not None and key != design:
                raise ValueError(f"Unpaired design: {path}")
            design = key
            recycler = config["recycling"]
            if (config["seed"] != seed or summary["device"] != "cpu" or config["run_id"] != path.name
                    or config["data"]["name"] != "permuted_fashion_mnist"
                    or config["data"]["batch_size"] != plan["batch_size"]
                    or config["data"]["n_probe"] != plan["probe_examples"]
                    or config["model"]["hidden_dims"] != plan["widths"] or config["model"]["activation"] != "gelu"
                    or config["optim"]["lr"] != plan["fashion_lr"] or tasks.global_step.to_list() != expected_steps
                    or recycler["kind"] != expected_recyclers[arm]
                    or [recycler["recovery_boost"], recycler["recovery_steps"]] != plan["recovery"]
                    or not recycler["zero_outgoing_after_event"] or not recycler["reset_optimizer_state"]):
                raise ValueError(f"Run differs from the frozen design: {path}")
            counts = checked_counts(path, plan, config, tasks)
            if arm == plan["replay_donor"]:
                if recycler["fuzzy_threshold"]["mode"] != "fuzzy_early":
                    raise ValueError(f"Wrong fuzzy donor: {path}")
                donor = counts
                row["reset_count"] = int(counts.k.sum())
            else:
                if recycler["replay_selection"] != arm.removeprefix("replay_"):
                    raise ValueError(f"Wrong replay selector: {path}")
                pd.testing.assert_frame_equal(donor, counts, check_dtype=False)
            row[arm] = 100 * iqm(tasks.loc[lo:hi, "probe_accuracy"])
        row["rank_minus_random_pp"] = row["replay_snr"] - row["replay_random"]
        row["full_minus_rank_pp"] = row["full"] - row["replay_snr"]
        row["full_minus_random_pp"] = row["full"] - row["replay_random"]
        summaries.append(row)
    data = pd.DataFrame(summaries)
    confidence = plan["confidence"]
    primary = paired_effect(data.rank_minus_random_pp, confidence)
    target = plan["practical_effect_pp"]
    return dict(seed_results=summaries, primary=primary,
                practical_effect_pp=target,
                positive=primary["lower_pp"] > 0,
                practical_advantage=primary["lower_pp"] > target,
                excludes_practical_target=primary["upper_pp"] < target,
                secondary={key: paired_effect(data[key], 1 - (1 - confidence) / 2)
                           for key in ("full_minus_rank_pp", "full_minus_random_pp")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    report = audit(args.root, plan)
    report["plan_sha256"] = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(args.out)
    print(json.dumps({k:v for k,v in report.items() if k != "seed_results"}, indent=2))


if __name__ == "__main__":
    main()
