"""Recompute the original V10 estimands from an author's archived study outputs.

Run as a module from the repository root. Read-only inputs are the pinned runtime
ZIP and a study's complete *_runs directory with its analysis and frozen plan.
Per-run task checksums and joint schedule checks bind the report to the evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.analyze_fuzzy_v21_extract import bootstrap_contrast
from src.analysis.stats import iqm
from src.config import config_hash, hashable_config, resolve_config


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_replay(runs, seeds):
    result = {}
    for seed in seeds:
        schedule = json.loads((runs / "schedules" / f"mechanism_s{seed}.json").read_bytes())
        donor = runs / f"v10_mechanism_full_s{seed}" / "recycling.parquet"
        recipient = runs / f"v10_mechanism_yoked_ra_s{seed}" / "recycling.parquet"
        require(schedule["source_run_id"] == donor.parent.name and
                schedule["source_recycling_sha256"] == digest(donor), f"Replay donor, seed {seed}")
        expected = [(step, layer, count) for step, counts in schedule["events"]
                    for layer, count in enumerate(counts)]
        require(len(expected) == len(set((s,l) for s,l,k in expected)), "Repeated event/layer")
        for path in (donor, recipient):
            table = pd.read_parquet(path, columns=["step", "layer_idx", "k"])
            actual = list(table.sort_values(["step", "layer_idx"]).itertuples(index=False, name=None))
            require(actual == expected, f"Replay schedule, seed {seed}, {path.parent.name}")
        total = sum(k for s,l,k in expected)
        require(total == schedule["total_resets"], "Incorrect frozen reset total")
        result[seed] = dict(event_layer_records=len(expected), resets=total,
                            donor_sha256=digest(donor), replay_sha256=digest(recipient))
    return result


def estimate(matrices, weights, stats, confidence):
    result = bootstrap_contrast(matrices, weights, n_bootstrap=stats["replicates"],
                                seed=stats["bootstrap_seed"], confidence=confidence, scale=100)
    return {k: result[k] for k in ("point", "ci_lo", "ci_hi")}


def compare_estimate(result, archived):
    np.testing.assert_allclose([result[k] for k in result], [archived[k] for k in result],
                               rtol=0, atol=1e-10)


def audit(bundle, runs, study):
    plan_bytes = (runs / "frozen_plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    archived = json.loads((runs / "analysis.json").read_bytes())
    seeds = plan["seeds"]
    report = dict(study=study, bundle_sha256=digest(bundle),
                  plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                  bootstrap=plan["statistics"], seeds=seeds, runs={}, contrasts={}, outcomes={})
    by_arm = {}
    paired = {}
    with ZipFile(bundle) as z:
        packed_plan = z.read("configs/fuzzy_v10_plan.json")
        require(json.loads(packed_plan) == plan, "Different frozen plans")
        report["packed_plan_sha256"] = hashlib.sha256(packed_plan).hexdigest()
        for path, target in plan["sha256"].items():
            require(hashlib.sha256(z.read(path)).hexdigest() == target, f"Runtime bytes {path}")
        for spec in (r for r in plan["runs"] if r["study"] == study):
            rid, seed, arm = spec["run_id"], spec["seed"], spec["arm"]
            directory = runs / rid
            cfg = json.loads((directory / "config.json").read_bytes())
            resolved = resolve_config(json.loads(z.read(spec["config_path"])))
            require(hashable_config(cfg) == hashable_config(resolved), f"Resolved config {rid}")
            summary = json.loads((directory / "summary.json").read_bytes())
            env = json.loads((directory / "environment.json").read_bytes())
            key = config_hash(cfg)
            require(summary["status"] == "complete" and env["config_hash"] == summary["config_hash"] == key,
                    f"Run completion {rid}")
            require(env["determinism"]["seed"] == seed == cfg["seed"], f"Seed {rid}")
            rec = archived["records"][rid]
            for name in ("config.json", "summary.json", "tasks.parquet"):
                require(digest(directory / name) == rec["sha256"][name], f"Archived checksum {rid}/{name}")
            tasks = pd.read_parquet(directory / "tasks.parquet")
            tasks = tasks.loc[tasks.probe_point.eq("task_end")].sort_values("task_idx")
            n = cfg["data"]["n_tasks"]
            require(tasks.task_idx.tolist() == list(range(n)) and set(tasks.run_id) == {rid},
                    f"Incomplete task grid {rid}")
            require(tasks.global_step.tolist() == [env["steps_per_task"]*(i+1) for i in range(n)],
                    f"Unexpected step grid {rid}")
            if spec["phase"] != "gate":
                design = {k:v for k,v in hashable_config(cfg).items() if k not in ("run_id","notes","recycling")}
                require(paired.setdefault(seed, design) == design, f"Unpaired configs for seed {seed}")
            lo,hi = plan["statistics"][f"window_{n}_tasks"]
            late = tasks.loc[tasks.task_idx.between(lo,hi), "online_accuracy"].to_numpy()
            np.testing.assert_array_equal(late, rec["late"])
            resets = int(tasks.n_recycled.sum())
            require(resets == rec["resets"], f"Reset total {rid}")
            report["runs"][rid] = dict(seed=seed, phase=spec["phase"], arm=arm, config_hash=key,
                tasks_sha256=rec["sha256"]["tasks.parquet"], late_iqm_pct=float(100*iqm(late)), resets=resets)
            if spec["phase"] != "gate":
                by_arm.setdefault(arm,{})[seed] = late
    stats = plan["statistics"]
    matrices = {arm: np.stack([rows[s] for s in seeds]) for arm,rows in by_arm.items()}
    for arm,a in matrices.items():
        value = estimate([a],[1],stats,stats["unadjusted_confidence"])
        compare_estimate(value,archived["results"]["outcomes"][arm])
        report["outcomes"][arm] = value
    for name,weights in plan["contrasts"][study].items():
        arrays = [matrices[arm] for arm in weights]
        value = estimate(arrays,list(weights.values()),stats,stats["bonferroni_confidence"])
        compare_estimate(value,archived["results"]["contrasts"][name]["bonferroni_family_95"])
        report["contrasts"][name] = dict(**value, per_seed_pp={
            s:float(100*sum(w*iqm(matrices[a][i]) for a,w in weights.items()))
            for i,s in enumerate(seeds)})
    if study == "mechanism":
        report["replay"] = verify_replay(runs,seeds)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--study", choices=("mechanism","fashion","cifar"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    result = audit(opts.bundle, opts.runs, opts.study)
    opts.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
