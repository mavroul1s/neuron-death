"""Paired revision trajectories on a reproducible subset of real examples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import torch

from src.config import assert_config_unchanged, resolve_config
from src.train import Trainer

PLAN = Path(__file__).resolve().parents[1] / "configs/revision/development.json"


def prepare_subset(source, cache, filename, plan):
    target = cache / filename
    cache.mkdir(parents=True, exist_ok=True)
    with np.load(source / filename, allow_pickle=False) as data:
        rng = np.random.default_rng(plan["subset_seed"])
        indices = rng.permutation(len(data["x_train"]))[:plan["examples_per_task"]]
        arrays = {key: data[key][indices] if key.endswith("train") else data[key]
                  for key in ("x_train", "y_train", "x_test", "y_test")}
    exclusions = plan.get("prior_probe_exclusions")
    if exclusions:
        from src.data import _SALT_PROBE

        n_test = len(arrays["y_test"])
        keep = np.ones(n_test, dtype=bool)
        for seed in exclusions["seeds"]:
            probe_rng = np.random.default_rng([seed, _SALT_PROBE])
            keep[probe_rng.choice(n_test, exclusions["size"], replace=False)] = False
        for key in ("x_test", "y_test"):
            arrays[key] = arrays[key][keep]
    if target.exists():
        with np.load(target, allow_pickle=False) as previous:
            if any(not np.array_equal(a, previous[k]) for k, a in arrays.items()):
                raise ValueError(f"Different subset already cached at {target}")
    else:
        np.savez(target, **arrays)


def replay_manifest(directory, widths):
    events = pd.read_parquet(directory / "recycling.parquet")
    counts = events.pivot(index="step", columns="layer_idx", values="k").sort_index()
    if counts.empty or counts.isna().any().any() or list(counts.columns) != list(range(len(widths))):
        raise ValueError("Incomplete source schedule")
    payload = dict(widths=widths, total_resets=int(counts.values.sum()),
                   events=[[step, row.tolist()] for step, row in counts.iterrows()])
    path = directory / "replay.json"
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    return path


def config(plan, dataset, seed, arm, cache, root):
    name = "mnist" if dataset == "mnist" else "fashion_mnist"
    prefix = plan.get("run_prefix", f"revision_dev_{name}")
    recycle = dict(kind="snr", zero_outgoing_after_event=True)
    if arm == "fresh":
        recycle.update(kind="none")
    elif arm.startswith("fixed") and arm[5:].isdigit() and not 75 <= int(arm[5:]) <= 100:
        raise ValueError(f"Fixed threshold multiplier for {arm} must be in [0.75, 1]")
    elif arm in ("none", "cbp", "redo", "regrama"):
        recycle.update(kind=arm)
        if arm in ("redo", "regrama"):
            recycle["tau"] = 0.1 if arm == "redo" else 0.01
        if arm == "cbp" and dataset == "fashion":
            recycle["allow_gelu"] = True
    elif arm in ("cbp_dose", "redo_short", "regrama_short"):
        comparison = json.loads(PLAN.with_name("comparator_diagnostics.json").read_text())
        method = arm.split("_", 1)[0]
        settings = comparison[method]
        recycle["kind"] = method
        if method == "cbp":
            recycle.update(rate=settings["rate"], maturity=settings["maturity_updates"])
        else:
            recycle.update(freq=settings["frequency"], tau=settings["tau"])
    elif arm in ("full", "candidate", "age", "fuzzy_only") or arm.startswith("fixed"):
        mode = {"age": "age_only_early", "candidate": "fuzzy_gradient_zero"}.get(arm, "fuzzy_early")
        settings = dict(mode=mode, log_every=plan.get("decision_log_every", 1), gain=0.5)
        if arm.startswith("fixed"):
            multiplier = int(arm.removeprefix("fixed")) / 100
            settings.update(mode="constant", constant_multiplier=2 * multiplier - 1)
        recycle.update(kind="snr_fuzzy" if arm == "fuzzy_only" else "snr_fuzzy_recovery",
                       fuzzy_threshold=settings)
    elif arm.startswith("replay_") and arm[7:] in ("snr", "random"):
        donor_arm = plan.get("replay_donor", "candidate")
        donor = root / f"{prefix}_{donor_arm}_s{seed}"
        path = replay_manifest(donor, plan["widths"])
        recycle.update(kind="snr_dose_yoked", replay_selection=arm[7:],
                       yoked_schedule_path=str(path), schedule_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif arm == "recovery":
        recycle["kind"] = "snr_recovery"
    elif arm != "snr":
        raise ValueError(f"Unknown arm {arm}")
    if recycle["kind"] in ("snr_fuzzy_recovery", "snr_recovery", "snr_dose_yoked"):
        boost, steps = plan["recovery"]
        recycle.update(recovery_boost=boost, recovery_steps=steps)
    if plan.get("event_composition") is False and recycle["kind"].startswith("snr"):
        recycle["event_composition"] = False
    fresh_note = {"notes": "Fresh-start diagnostic: restore initial model and clear optimizer state at every task."} if arm == "fresh" else {}
    return resolve_config(dict(run_id=f"{prefix}_{arm}_s{seed}", seed=seed, device="cpu",
        data=dict(name=f"permuted_{name}", root=str(cache), n_tasks=plan["tasks"],
                  batch_size=plan["batch_size"]), probe=dict(n_probe=plan.get("probe_examples", 128)),
        model=dict(hidden_dims=plan["widths"], activation="relu" if dataset=="mnist" else "gelu"),
        optim=dict(lr=plan[f"{dataset}_lr"], momentum=.9), recycling=recycle,
        checkpoint=dict(every_tasks=4, keep_last=1), **fresh_note))



class FreshStartTrainer(Trainer):
    """Run the same task stream from the same model initialization each task."""
    def setup(self):
        super().setup()
        self.initial_state = {key: value.detach().clone()
                              for key, value in self.model.state_dict().items()}

    def _run_task(self, task_idx):
        with torch.no_grad():
            self.model.load_state_dict(self.initial_state)
        self.optimizer.state.clear()
        super()._run_task(task_idx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path("runs/revision"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--dataset", choices=["fashion","mnist"], default="mnist")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    cache = args.root / "subset"
    filename = ("mnist" if args.dataset == "mnist" else "fashion_mnist") + ".npz"
    expected_hash = plan.get("input_sha256")
    if expected_hash and hashlib.sha256((args.data / filename).read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Input SHA-256 mismatch for {filename}")
    prepare_subset(args.data, cache, filename, plan)
    for seed in args.seeds or plan["seeds"]:
        if seed not in plan["seeds"]:
            raise ValueError("Seed must be declared in the selected plan")
        for arm in args.arms:
            cfg = config(plan,args.dataset,seed,arm,cache,args.root)
            trainer_type = FreshStartTrainer if arm == "fresh" else Trainer
            trainer = trainer_type(cfg, args.root)
            summary = trainer.run_dir / "summary.json"
            if summary.exists() and json.loads(summary.read_text())["status"] == "complete":
                assert_config_unchanged(cfg, trainer.run_dir)
            else:
                trainer.run()


if __name__ == "__main__":
    main()
