"""An exact replay audit checks times and layers as well as total counts."""
import copy
import hashlib

import pytest

from scripts.revision_cifar_autonomous_pool import periodic_schedule
from scripts.revision_cifar_replay import check_replay, schedule_for, write_json


@pytest.mark.parametrize("change", ["step", "layer"])
def test_replay_rejects_different_grid_at_same_dose(tmp_path, change):
    plan = {"benchmark": {"tasks": 1, "updates_per_task": 20}, "widths": [3, 3]}
    donor = {"seed": 421, "reset_events": [[5, [[0], []]], [15, [[], [0]]]],
             "reset_counts": [[1, 1]]}
    schedule = schedule_for(donor, plan)
    manifest = tmp_path / "schedule.json"
    write_json(manifest, schedule)
    replay = copy.deepcopy(donor)
    replay.update(arm="replay_random", manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    replay["reset_events"] = [[5, [[1], []]], [15, [[], [2]]]]
    check_replay(replay, schedule, manifest, plan)

    if change == "step":
        replay["reset_events"][0][0] = 6
    else:
        replay["reset_events"] = [[5, [[], [2]]], [15, [[1], []]]]
    with pytest.raises(ValueError, match="Reset timing or layer counts differ"):
        check_replay(replay, schedule, manifest, plan)


def test_periodic_budget_keeps_integer_totals_without_exceeding_the_pool():
    plan = {"benchmark": {"tasks": 2, "updates_per_task": 20}, "widths": [3, 4, 6],
            "warmup_updates": 10, "interval_updates": 10}
    schedule = periodic_schedule(plan, [1, 0, 5])
    assert schedule == {"widths": [3, 4, 6],
                        "events": [[20, [0, 0, 1]], [30, [0, 0, 2]], [40, [1, 0, 2]]],
                        "total_resets": 6}
    with pytest.raises(ValueError, match="exceeds the size"):
        periodic_schedule(plan, [1, 0, 10])
