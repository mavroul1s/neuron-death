"""Small deterministic tests for study B matched timing and event diagnostics."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import revision_fashion_checkpoint as study
from scripts import revision_fashion_checkpoint_audit as audit
from scripts.revision_cifar_replay import write_json


def synthetic(n=11):
    plan = dict(benchmark=dict(tasks=n, updates_per_task=10, batch_size=4,
                               learning_rate=0.03, momentum=0.9, eval_steps=[2, 4, 7, 10],
                               late_hard_tasks_zero_based=list(range(8, n))),
                recovery_boost=2, recovery_steps=10, widths=[12, 12], lag_updates=[1, 5],
                test_size=32, warmup_updates=0)
    grid = dict(widths=plan["widths"], events=[[10*i+j, k] for i in range(n)
                for j, k in [(1, [1, 0]), (2, [0, 2]), (7, [1, 1]), (10, [2, 0])]], total_resets=n*7)
    return plan, grid


@pytest.mark.parametrize("arm", ["replay_random", "replay_snr"])
def test_observation_leaves_parent_unchanged_and_survives_resume(tmp_path, arm):
    plan, grid = synthetic()
    rng = torch.Generator().manual_seed(7)
    x, y = torch.rand(72, 784, generator=rng), torch.arange(72) % 10
    data = ((x[:40], y[:40]), (x[40:], y[40:]), np.arange(40), np.arange(40, 72))
    manifest = tmp_path / "events.json"
    write_json(manifest, grid)
    original = study.parent.run(data, 611, arm, plan, "abc", "test", tmp_path/"parent.pt", manifest)
    path = tmp_path/"new.pt"
    fresh = study.train(data, 611, arm, plan, "abc", manifest, path)
    assert path.exists()
    resumed = study.train(data, 611, arm, plan, "abc", manifest, path)
    for key in ["records", "reset_counts", "reset_events"]:
        assert original[key] == fresh[key] == resumed[key]
    assert fresh["probes"] == resumed["probes"]
    event, adjacent, fifth, last = fresh["probes"][:4]
    assert event["lag1"] == adjacent["before"]
    assert adjacent["lag5"] == fifth["before"]
    assert "lag5" not in event and "lag1" not in last
    metrics, counts = audit.measure(fresh, plan)
    assert counts == {"events": 12, "lag1": 9, "lag5": 3}
    assert metrics["instant_4"] == 0
    assert metrics["post_early"] == pytest.approx(metrics["pre_early"] + metrics["instant_early"])
    adjacent["before"] += 1
    with pytest.raises(ValueError, match="Follow-up"):
        audit.measure(fresh, plan)


def test_matching_rejects_reordering_or_dose_change_even_with_correct_total():
    plan, grid = synthetic()
    spread = study.matched.spread_schedule(grid, plan)
    periodic = deepcopy(grid)
    schedules = dict(fuzzy=(grid,), spread=(spread,), periodic=(periodic,))
    exposure, movement = audit.placements(schedules, plan)
    assert exposure["fuzzy"]["received"] == exposure["spread"]["received"]
    assert sum(v["moved_units"] for v in movement.values()) > 0
    a, b = spread["events"][:2]
    a[1], b[1] = b[1], a[1]
    with pytest.raises(ValueError, match="changed its quota"):
        audit.placements(schedules, plan)
    a[1], b[1] = b[1], a[1]
    b[0] += 1
    with pytest.raises(ValueError, match="cumulative"):
        audit.placements(schedules, plan)


def test_sign_and_practical_decision():
    arms = {f"{t}_{s}": {"accuracy": v} for t, d in zip(audit.NAMES, [-1, -0.75, 1])
            for s, v in [("random", 60+d), ("snr", 60)]}
    x = audit.contrast(arms, "accuracy")
    assert x["fuzzy_minus_spread"] == -0.25
    assert x["fuzzy_minus_periodic"] == x["fuzzy_minus_spread"] + x["spread_minus_periodic"] == -2
    for lo, hi, answer in [(-0.49, 0.4, "practically_small"), (-0.8, -0.51, "practical_negative"),
                           (0.6, 0.7, "practical_positive"), (-0.8, -0.5, "magnitude_unresolved")]:
        assert audit.assessment(dict(lower_pp=lo, upper_pp=hi), 0.5) == answer
