"""Small deterministic tests for CIFAR-100 scheduling and tie-policy contrasts."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import revision_cifar_schedule_random_ties_audit as audit


def test_correct_counts_validate_all_scores_and_reject_wrong_denominators():
    rows = [dict(task=i, step=k, val_accuracy=float(np.float32(k/500)),
                 within_accuracy=float(np.float32(0.502)))
            for i in range(15, 20) for k in audit.STEPS]
    metrics = audit.accuracies(rows)
    assert metrics["early"] == pytest.approx((10 + 25 + 50) / 3)
    assert metrics["early_five_way"] == pytest.approx(50.2)
    assert metrics["step500"] == 100
    with pytest.raises(ValueError, match="Duplicate"):
        audit.accuracies(rows + rows[:1])
    with pytest.raises(ValueError, match="Missing"):
        audit.accuracies(rows[:-1])
    rows[0]["val_accuracy"] = 0.123
    with pytest.raises(ValueError, match="500 official"):
        audit.accuracies(rows)


def test_tie_shift_is_periodic_gain_minus_donor_gain():
    rows = []
    for change in (1, 2, 0):
        scores = {"donor_random": 30, "donor_snr": 31, "donor_snr_random_ties": 31.25,
                  "periodic_random": 30, "periodic_snr": 29, "periodic_snr_random_ties": 29+change}
        rows.append(dict(arms={k: {"early": v} for k, v in scores.items()}))
    summary = audit.compare(rows, ("donor", "periodic"), "early")
    label = "donor_minus_periodic"
    assert summary["stable"][label]["mean_pp"] == -2
    assert summary["change"][label]["seed_values"] == [0.75, 1.75, -0.25]
    assert summary["change"][label]["mean_pp"] == pytest.approx(
        summary["snr_gain"]["periodic"]["mean_pp"] - summary["snr_gain"]["donor"]["mean_pp"])
    assert summary["stable"][label]["snr_to_uniform"] == 3
    assert summary["randomized"][label]["snr_to_uniform"] == 1


def test_cutoff_statistics_first_divergence_and_within_task_repeats():
    raw = dict(reset_events=[[7501, [[0, 2]]], [7600, [[2]]], [8001, [[2]]]],
               selection_events=[[7501, {"0": [1., 0., 0.]}], [7600, {"0": [1., 0., 2.]}],
                                 [8001, {"0": [0., 0., 2.]}]])
    stable = deepcopy(raw)
    stable["reset_events"][0][1] = [[0, 1]]
    metrics = audit.diagnostic_counts(raw, stable)
    assert metrics["all"]["changed_slots"] == metrics["late"]["split_ties"] == 1
    assert metrics["late"]["units"] == 4 and metrics["late"]["first"] == 1
    assert metrics["late"]["zero_tie_slots"] == metrics["late"]["repeat"] == 1
    assert metrics["late_through_50"]["units"] == 3
    stable["reset_events"][0][1] = [[0, 2]]
    with pytest.raises(ValueError, match="Divergence"):
        audit.diagnostic_counts(raw, stable)


@pytest.mark.parametrize("lo,hi,expected", [(.51, .6, "practical_positive"), (-.6, -.51, "practical_negative"),
                                            (-.4, .4, "practically_small"), (.5, .8, "magnitude_unresolved"),
                                            (-.6, .6, "magnitude_unresolved")])
def test_interval_and_health_decisions(lo, hi, expected):
    primary = dict(lower_pp=lo, upper_pp=hi)
    assert audit.decision(primary, {}) == expected
    assert audit.decision(primary, {701: ["periodic_snr"]}) == "unavailable"
