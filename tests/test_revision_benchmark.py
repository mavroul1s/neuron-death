"""Regression checks for the fresh-start diagnostic and the normalized CIFAR backbone."""
import numpy as np
import pandas as pd
import pytest
import torch

from scripts.revision_benchmark_gate import fashion_screen
from scripts.revision_mnist import FreshStartTrainer
from src.models import SmallCNN
from src.train import Trainer
from tests.test_train import _cfg


def test_normalized_cnn_validates_without_updating_batch_statistics():
    model = SmallCNN(image_size=8, channels=[4, 8], fc_dims=[4], norm="batch")
    images = torch.randn(4, 3, 8, 8)
    model(images).sum().backward()
    assert model.incoming_linear(0).weight.grad is not None
    bn = model.conv_norms[0]
    assert isinstance(bn, torch.nn.BatchNorm2d)
    before = bn.running_mean.clone()
    model.eval()
    with torch.no_grad():
        assert model(images).shape == (4, 10)
    torch.testing.assert_close(bn.running_mean, before)


def test_fresh_arm_matches_the_first_trajectory_and_restarts_each_task(tiny_mnist_root, tmp_path):
    cfg = _cfg(tiny_mnist_root, "fresh")
    cfg["recycling"] = {"kind": "none"}
    cfg["optim"]["momentum"] = 0.9

    class AuditedFresh(FreshStartTrainer):
        def _save_checkpoint(self, task_idx):
            if task_idx == 0:
                assert self.optimizer.state
            return super()._save_checkpoint(task_idx)

    cfg["checkpoint"]["every_tasks"] = 1
    fresh = AuditedFresh(cfg, tmp_path).run()
    cfg["run_id"] = "continuous"
    continued = Trainer(cfg, tmp_path).run()
    first = ("probe_accuracy", "online_accuracy", "mean_loss", "model_weight_l2")
    f = pd.read_parquet(fresh / "tasks.parquet").query("probe_point == 'task_end'")
    c = pd.read_parquet(continued / "tasks.parquet").query("probe_point == 'task_end'")
    np.testing.assert_array_equal(f.loc[:, list(first)].iloc[0], c.loc[:, list(first)].iloc[0])
    assert (f.n_recycled == 0).all()
    assert not np.array_equal(f.mean_loss.iloc[1:].to_numpy(), c.mean_loss.iloc[1:].to_numpy())


def test_gate_rejects_missing_runs(tmp_path):
    plan = {"seeds": [17], "arm": ["none", "fresh"], "late_window": [0, 1], "run_prefix": "test"}
    with pytest.raises(FileNotFoundError):
        fashion_screen(tmp_path, plan)


def test_explicit_cifar_plan_runs_without_opening_default(monkeypatch, tmp_path):
    import json
    import sys
    from scripts import revision_cifar_gate

    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"seeds": [11]}))
    monkeypatch.setattr(revision_cifar_gate, "DEFAULT_PLAN", tmp_path / "absent.json")
    monkeypatch.setattr(revision_cifar_gate, "images", lambda path: (None, None))
    monkeypatch.setattr(revision_cifar_gate, "set_determinism", lambda seed: None)
    monkeypatch.setattr(revision_cifar_gate, "run",
                        lambda x, y, seed, plan, **kwargs: {"seed": seed})
    monkeypatch.setattr(sys, "argv", ["gate", "--train", "unused", "--out", str(tmp_path),
                                     "--plan", str(p), "--seed", "11"])
    revision_cifar_gate.main()
    assert json.loads((tmp_path / "revision_dev_cifar100_gate_s11.json").read_text())["seed"] == 11


def test_matched_fixed_calibration_selects_by_dose(monkeypatch):
    from pathlib import Path
    from scripts import revision_matched_pilot

    counts = {"candidate": 100, "fixed80": 110, "fixed90": 90, "fixed95": 115}
    root = Path("unused")
    plan = {"calibration_seed": 11, "run_prefix": "test", "fixed_grid": [80, 90, 95],
            "fixed_calibration_rule": "count then lower dose"}
    by_path = {revision_matched_pilot.run_dir(root, plan, 11, a): n for a, n in counts.items()}
    monkeypatch.setattr(revision_matched_pilot, "task_table",
                        lambda p, _plan: pd.DataFrame({"n_recycled": [by_path[p]]}))
    assert revision_matched_pilot.calibrate(root, plan)["chosen"] == "fixed90"
