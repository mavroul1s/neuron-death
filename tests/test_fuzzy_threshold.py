"""Instrument checks for fuzzy SNR, including training/resume equivalence."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from src import probes
from src.fuzzy_threshold import FuzzyThresholdConfig
from src.interventions import FUZZY_SNR_ACTIVATIONS, Recycler, RecyclerConfig
from src.models import MLP
from src.train import Trainer
from tests.test_train import _cfg, _Interrupt, InterruptingTrainer


def infer(age, grad, **kw):
    age, grad = np.broadcast_arrays(np.asarray(age, float), np.asarray(grad, float))
    return probes.fuzzy_snr_thresholds(age.ravel() * 1000, np.full(age.size, 1000),
                                      grad.ravel(), np.ones(age.size),
                                      np.ones(age.size, bool), min_age=1, **kw)


def test_rule_corners_partition_and_continuous_output():
    d = infer([0.5, 1.5, 0.5, 1.5], [0, 0, 1, 1], gain=1)
    np.testing.assert_allclose(d["multiplier"], [1, .5, 1.5, 1.5])
    np.testing.assert_allclose(d["rule_weights"], np.eye(4))
    grid = infer(np.linspace(0, 2, 201)[:, None], np.linspace(0, 2, 201)[None, :])
    np.testing.assert_allclose(grid["rule_weights"].sum(1), 1)
    m = grid["multiplier"].reshape(201, 201)
    assert (np.diff(m, axis=0) <= 1e-12).all(), "more inactivity must not lengthen patience"
    assert (np.diff(m, axis=1) >= -1e-12).all(), "more gradient evidence must not shorten patience"
    assert np.max(np.abs(np.diff(m, axis=0))) < .01
    assert m.min() >= .75 and m.max() <= 1.25


def test_neutral_gain_bounds_and_missing_history():
    d = infer([0, 1, 3], [0, .5, 3], gain=0)
    assert d["effective_threshold"].tolist() == [1000] * 3
    d = probes.fuzzy_snr_thresholds([2000, 2000], [1000, 1000], [0, 0], [0, 0],
                                   [False, True], min_age=800, max_age=1100, gain=1)
    assert d["effective_threshold"].tolist() == [1000, 800]
    assert np.isfinite(d["gradient_ratio"]).all()


def test_per_neuron_gradient_scale_invariance():
    a = probes.fuzzy_snr_thresholds([1200]*3, [1000]*3, [.1, 1, 10], [1, 1, 1], [True]*3)
    b = probes.fuzzy_snr_thresholds([1200]*3, [1000]*3, [1e-9, 7, 1e6], [1e-8, 7, 1e5], [True]*3)
    np.testing.assert_allclose(a["multiplier"], b["multiplier"])


def test_crisp_and_constant_controls_have_the_declared_behavior():
    d = infer([.9, 1.1], [.5, .5], mode="crisp", gain=1)
    np.testing.assert_array_equal(d["multiplier"], [1, .5])
    for c, expected in ((.5, .75), (1.5, 1.25)):
        d = infer([0, 1, 3], [0, .5, 2], mode="constant", constant_multiplier=c)
        np.testing.assert_array_equal(d["multiplier"], [expected] * 3)


def test_gradient_controller_does_not_observe_its_own_recovery_boost():
    model = MLP(in_features=2, hidden_dims=[2, 2], out_features=2)
    r = Recycler(RecyclerConfig(kind="snr_fuzzy_recovery", recovery_boost=2,
                               recovery_steps=5, fuzzy_threshold=dict(log_every=1)), seed=2)
    r.observe_activations([torch.ones(2, 2), torch.ones(2, 2)])
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    r.mark_recovery(0, np.array([0]), 0)
    rows = r.observe_threshold_gradients(model, 1, 0)
    r.apply_recovery_gradient_boost(model, 1)
    assert all(row["short_gradient"] == 1 for row in rows)
    assert model.incoming_linear(1).weight.grad[:, 0].tolist() == [2, 2]
    assert r.threshold_monitor.layers[1]["short"].tolist() == [1, 1]


@pytest.mark.parametrize("kw", [dict(gain=float('nan')), dict(warmup_steps=0),
                              dict(log_every=1.5), dict(short_decay=.99, long_decay=.9),
                              dict(mode="unknown"), dict(constant_multiplier=.8)])
def test_reject_invalid_controller(kw):
    with pytest.raises(ValueError):
        FuzzyThresholdConfig(**kw)


def test_gradient_measurement_is_raw_per_unit_and_missing_is_fatal():
    model = MLP(in_features=2, hidden_dims=[2], out_features=2)
    with pytest.raises(RuntimeError, match="after backward"):
        probes.incoming_gradient_magnitudes(model)
    model.incoming_linear(0).weight.grad = torch.tensor([[1., -3.], [0., 0.]])
    np.testing.assert_array_equal(probes.incoming_gradient_magnitudes(model)[0], [2, 0])
    model.incoming_linear(0).weight.grad[0, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        probes.incoming_gradient_magnitudes(model)


def test_reset_clears_history_and_logs_actual_pre_reset_threshold():
    model = MLP(in_features=2, hidden_dims=[2], out_features=2)
    r = Recycler(RecyclerConfig(kind="snr_fuzzy_recovery", recovery_boost=2,
                               recovery_steps=3, snr_tau_max=2000,
                               fuzzy_threshold=dict(warmup_steps=1, log_every=1)), seed=9)
    r.observe_activations([torch.zeros(1100, 2)])
    r._snr_thresholds[0][:] = 1000
    model.incoming_linear(0).weight.grad = torch.zeros_like(model.incoming_linear(0).weight)
    rows = r.observe_threshold_gradients(model, 1, 0)
    assert all(row["selected"] and row["effective_threshold"] < 1000 for row in rows)
    assert r._snr_thresholds[0].tolist() == [1000, 1000], "base must not accumulate fuzzy multipliers"
    x = torch.ones(4, 2)
    event = r.run_event(model, None, x, x, 1, 0)
    assert event.total_recycled == 2
    assert event.rows[0]["snr_mean_threshold_selected"] == rows[0]["effective_threshold"]
    assert (r.threshold_monitor.layers[0]["count"] == 0).all()
    assert (r._recovery_until[0] == 4).all()
    assert torch.count_nonzero(model.outgoing_linear(0).weight) == 0
    state = copy.deepcopy(r.state_dict())
    del state["fuzzy_threshold"]
    with pytest.raises(RuntimeError, match="missing"):
        r.load_state_dict(state)


def training_cfg(root, run_id, kind="snr_fuzzy_recovery", gain=.5):
    recycling = dict(kind=kind, snr_tau_max=256, snr_min_age=100,
                     snr_update_every_tasks=1, zero_outgoing_after_event=True)
    if "recovery" in kind:
        recycling.update(recovery_boost=2, recovery_steps=3)
    if "fuzzy" in kind:
        recycling["fuzzy_threshold"] = dict(gain=gain, warmup_steps=1, log_every=1)
    return _cfg(root, run_id, recycling=recycling)


def assert_tables_equal(a, b, names):
    for name in names:
        x, y = pd.read_parquet(a / f"{name}.parquet"), pd.read_parquet(b / f"{name}.parquet")
        ignored = {"run_id", "arm", "selection_metric", "task_wall_s"}
        columns = [c for c in x.columns if c not in ignored]
        pd.testing.assert_frame_equal(x[columns], y[columns], check_exact=True)


@pytest.mark.parametrize("base,fuzzy", [("snr", "snr_fuzzy"), ("snr_recovery", "snr_fuzzy_recovery")])
def test_zero_gain_training_is_bit_identical_to_existing_snr(tiny_mnist_root, tmp_path, base, fuzzy):
    a = Trainer(training_cfg(tiny_mnist_root, "base", base), runs_root=tmp_path).run()
    b = Trainer(training_cfg(tiny_mnist_root, "fuzzy", fuzzy, gain=0), runs_root=tmp_path).run()
    assert_tables_equal(a, b, ["tasks", "neurons", "recycling"])


def test_count_only_logging_preserves_fuzzy_training(tiny_mnist_root, tmp_path):
    full = Trainer(training_cfg(tiny_mnist_root, "full_log"), runs_root=tmp_path).run()
    cfg = training_cfg(tiny_mnist_root, "count_log")
    cfg["recycling"]["event_composition"] = False
    counts = Trainer(cfg, runs_root=tmp_path).run()

    assert_tables_equal(full, counts, ["tasks", "neurons", "fuzzy_threshold"])
    columns = ["event_idx", "step", "task_idx", "layer_idx", "k"]
    expected = pd.read_parquet(full / "recycling.parquet", columns=columns)
    actual = pd.read_parquet(counts / "recycling.parquet", columns=columns)
    assert expected.k.sum() > 0
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)


@pytest.mark.parametrize("selection", ["snr", "random"])
def test_count_only_logging_preserves_replay_training(tiny_mnist_root, tmp_path, selection):
    import hashlib

    schedule = tmp_path / "replay.json"
    schedule.write_bytes(b'{"widths":[8,8],"events":[[2,[2,1]],[9,[1,3]]],"total_resets":7}')
    recycling = dict(kind="snr_dose_yoked", recovery_steps=3, recovery_boost=2,
                     replay_selection=selection, zero_outgoing_after_event=True,
                     yoked_schedule_path=str(schedule),
                     schedule_sha256=hashlib.sha256(schedule.read_bytes()).hexdigest())
    full_cfg = _cfg(tiny_mnist_root, "full_replay", recycling=recycling)
    count_cfg = _cfg(tiny_mnist_root, "count_replay", recycling={**recycling, "event_composition": False})
    full = Trainer(full_cfg, runs_root=tmp_path).run()
    counts = Trainer(count_cfg, runs_root=tmp_path).run()

    assert_tables_equal(full, counts, ["tasks", "neurons"])
    columns = ["step", "layer_idx", "k"]
    actual = pd.read_parquet(counts / "recycling.parquet", columns=columns)
    expected = pd.read_parquet(full / "recycling.parquet", columns=columns)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert list(actual.itertuples(index=False, name=None)) == [(2, 0, 2), (2, 1, 1), (9, 0, 1), (9, 1, 3)]


def test_checkpoint_resume_matches_full_run_and_diagnostics(tiny_mnist_root, tmp_path):
    a = Trainer(training_cfg(tiny_mnist_root, "clean"), runs_root=tmp_path).run()
    killed = InterruptingTrainer(training_cfg(tiny_mnist_root, "resume"), runs_root=tmp_path)
    killed.stop_after = 1
    with pytest.raises(_Interrupt):
        killed.run()
    b = Trainer(training_cfg(tiny_mnist_root, "resume"), runs_root=tmp_path).run(resume=True)
    assert_tables_equal(a, b, ["tasks", "neurons", "recycling", "fuzzy_threshold"])
    log = pd.read_parquet(b / "fuzzy_threshold.parquet")
    assert len(log) == 16 * 16  # 16 updates, 2 layers of 8; every step logged
    assert log["selected"].any(), "exercise real resets on both sides of resume"


def test_diagnostics_survive_extract_and_baseline_serialization_stays_stable():
    from scripts.make_analysis_extract import EXTRACT_TABLES
    assert "fuzzy_threshold" in EXTRACT_TABLES
    assert "fuzzy_threshold" not in RecyclerConfig(kind="snr").to_dict()
    cfg = RecyclerConfig(kind="snr_fuzzy")
    assert RecyclerConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("activation", FUZZY_SNR_ACTIVATIONS)
def test_fuzzy_snr_supported_activations_run_end_to_end(
    tiny_mnist_root, tmp_path, activation
):
    cfg = training_cfg(tiny_mnist_root, f"fuzzy_{activation}")
    cfg["model"]["activation"] = activation
    run = Trainer(cfg, runs_root=tmp_path).run()
    tasks = pd.read_parquet(run / "tasks.parquet")
    diagnostics = pd.read_parquet(run / "fuzzy_threshold.parquet")
    assert tasks.loc[tasks.probe_point.eq("task_end"), "task_idx"].nunique() == cfg["data"]["n_tasks"]
    assert len(diagnostics) > 0
    assert np.isfinite(diagnostics["multiplier"]).all()


def test_bounded_activation_requires_a_separate_fuzzy_snr_gate():
    model = MLP(in_features=2, hidden_dims=[2], out_features=2, activation="tanh")
    recycler = Recycler(RecyclerConfig(kind="snr_fuzzy"), seed=1)
    with pytest.raises(ValueError, match="relu, leaky_relu, gelu, silu"):
        recycler.initialize_learning_monitor(model)


@pytest.mark.parametrize("activation", ["leaky_relu", "silu"])
def test_new_activation_gain_zero_matches_snr(tiny_mnist_root, tmp_path, activation):
    base = training_cfg(tiny_mnist_root, f"snr_{activation}", kind="snr_recovery")
    fuzzy = training_cfg(tiny_mnist_root, f"fuzzy_zero_{activation}", gain=0)
    base["model"]["activation"] = activation
    fuzzy["model"]["activation"] = activation
    a = Trainer(base, runs_root=tmp_path).run()
    b = Trainer(fuzzy, runs_root=tmp_path).run()
    assert_tables_equal(a, b, ["tasks", "neurons", "recycling"])
