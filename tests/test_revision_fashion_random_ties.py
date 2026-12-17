"""Integrity checks for the study B tie-resolution follow-up."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import revision_fashion_random_ties as trial
from scripts import revision_fashion_random_ties_audit as audit
from scripts.revision_cifar_replay import write_json


def test_cutoff_lottery_is_exact_and_preserves_strict_rank():
    order = np.array([3, 2, 1, 0])
    scores = np.array([5.0, 4.0, 4.0, np.nextafter(4.0, 0.0)])
    chosen, fixed, m = audit.reconstruct(scores, 2, order)
    assert chosen == [0, 2] and fixed == [0, 1]
    assert m["split_ties"] == m["tie_draws"] == m["different_choices"] == 1
    assert m["zero_tie_draws"] == 0
    for k in (1, 3, 4):
        chosen, fixed, m = audit.reconstruct(scores, k, order)
        assert chosen == fixed and m["split_ties"] == m["tie_draws"] == 0
    chosen, fixed, m = audit.reconstruct(np.zeros(4), 2, order)
    assert chosen == [2, 3] and fixed == [0, 1] and m["zero_tie_draws"] == 2


def test_decision_requires_both_leads_and_interaction():
    def qualifies(upper=-0.51, donor=-0.1, periodic=0.1):
        stats = {audit.PRIMARY: dict(upper_pp=upper), "fuzzy": dict(upper_pp=donor),
                 "periodic": dict(lower_pp=periodic)}
        return audit.decision(stats, 0.5)
    assert qualifies()
    assert not qualifies(upper=-0.5)
    assert not qualifies(donor=0.0)
    assert not qualifies(periodic=-0.2)


def test_tie_scores_match_uninstrumented_run_and_resume(tmp_path):
    plan = dict(benchmark=dict(tasks=11, updates_per_task=10, batch_size=4,
                               learning_rate=0.03, momentum=0.9, eval_steps=[2, 4, 7, 10],
                               late_hard_tasks_zero_based=[8, 9, 10]),
                recovery_boost=2, recovery_steps=10, widths=[12, 12], lag_updates=[1, 5],
                test_size=32, warmup_updates=0)
    grid = dict(widths=plan["widths"], events=[[10*i+j, k] for i in range(11)
                for j, k in [(1, [1, 0]), (2, [0, 2]), (7, [1, 1]), (10, [2, 0])]], total_resets=77)
    x = torch.rand(72, 784, generator=torch.Generator().manual_seed(7))
    y = torch.arange(72) % 10
    data = ((x[:40], y[:40]), (x[40:], y[40:]), np.arange(40), np.arange(40, 72))
    manifest = tmp_path / "events.json"
    write_json(manifest, grid)
    original = trial.study.train(data, 611, trial.ARM, plan, "test", manifest, tmp_path/"original.pt")
    fixed = trial.study.train(data, 611, "replay_snr", plan, "test", manifest, tmp_path/"stable.pt")
    checkpoint = tmp_path / "observed.pt"
    args = (data, 611, plan, "test", manifest, grid, checkpoint)
    first = trial.run_with_scores(*args)
    resumed = trial.run_with_scores(*args)
    for k in ("records", "reset_counts", "reset_events", "probes"):
        assert first[k] == resumed[k] == original[k]
    assert first["scores_sha256"] == resumed["scores_sha256"]
    with np.load(checkpoint.with_suffix(".scores.npz")) as data:
        scores = data["scores"]
    d = audit.diagnostics(resumed, plan, scores, fixed)
    assert d["all_tasks"]["units"] == 77
    assert d["all_tasks"]["active_layers"] == 55
    assert d["late"]["2"]["units"] == 9
    assert d["late"]["10"]["units"] == 21
    assert d["late"]["10"]["different_choices"] > 0
    corrupt = deepcopy(resumed)
    ids = corrupt["reset_events"][0][1][0]
    ids[0] = (ids[0]+1) % 12
    with pytest.raises(ValueError, match="Incorrect randomized ranking"):
        audit.diagnostics(corrupt, plan, scores)
    scores[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid active scores"):
        audit.diagnostics(resumed, plan, scores)


def test_within_seed_comparison_sign():
    arms = {f"{t}_{s}": {"accuracy": v} for t, d in zip(audit.baseline.NAMES, [-1, -0.75, 1])
            for s, v in [("random", 60+d), ("snr", 60), ("snr_random_ties", 60+d/2)]}
    rows = [dict(arms=arms)]
    stable = audit.compare(rows, "accuracy", "snr")
    new = audit.compare(rows, "accuracy", "snr_random_ties")
    assert stable[audit.PRIMARY][0] == -2
    assert new[audit.PRIMARY][0] == -1
    assert new["fuzzy_minus_spread"][0] == -0.125
