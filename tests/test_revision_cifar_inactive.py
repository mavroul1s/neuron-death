"""Restricted replay retains the dose and samples from the intended pool."""
import copy
import json

import numpy as np
import pytest
import torch

from scripts.revision_cifar_replay_inactive import audit_pool
from scripts.revision_cifar_methods import run
from src.interventions import Recycler, RecyclerConfig
from src.models import MLP


def test_inactive_replay_uses_ratio_and_checkpointed_ties(tmp_path):
    seed = 97
    widths = [6]
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps({"widths": widths, "events": [[1, [1]], [2, [4]]], "total_resets": 5}))
    settings = RecyclerConfig(kind="snr_dose_yoked", yoked_schedule_path=str(schedule),
                              replay_selection="inactive", event_composition=False)
    assert RecyclerConfig.from_dict(settings.to_dict()).replay_selection == "inactive"
    recycler = Recycler(settings, seed)
    recycler.load_snr_dose_yoked_schedule(schedule, widths)
    recycler.observe_activations([torch.zeros(1, widths[0])])
    recycler._snr_ages[0][:] = [400, 4000, 300, 2400, 300, 0]
    recycler._snr_thresholds[0][:] = [100, 4000, 100, 1200, 100, 100]
    model = MLP(in_features=2, hidden_dims=widths, out_features=2)
    x = torch.zeros(1, 2)
    first = recycler.run_event(model, None, x, x, 1, 0)
    assert first.recycled[0][0] in (0, 2, 4)

    restored = Recycler(settings, seed)
    restored.load_snr_dose_yoked_schedule(schedule, widths)
    restored.load_state_dict(copy.deepcopy(recycler.state_dict()))
    clone = copy.deepcopy(model)
    second = recycler.run_event(model, None, x, x, 2, 0)
    resumed = restored.run_event(clone, None, x, x, 2, 0)
    np.testing.assert_array_equal(second.recycled[0], resumed.recycled[0])
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), clone.parameters()))

    events = (first, second)
    trace = dict(seed=seed, reset_events=[[e.step, [e.recycled[0].tolist()]] for e in events],
                 selection_events=[[e.step, {"0": e.selection_scores[0].tolist()}] for e in events])
    assert audit_pool(trace, widths)["expanded_pools"] == 1
    trace["reset_events"][0][1][0] = [5]
    with pytest.raises(ValueError, match="Restricted draw differs"):
        audit_pool(trace, widths)


def test_snr_random_ties_keeps_strict_ranks(tmp_path):
    seed = 97
    widths = [6]
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps({"widths": widths, "events": [[1, [2]]], "total_resets": 2}))
    settings = RecyclerConfig(kind="snr_dose_yoked", yoked_schedule_path=str(schedule),
                              replay_selection="snr_random_ties", event_composition=False)
    assert RecyclerConfig.from_dict(settings.to_dict()).replay_selection == "snr_random_ties"
    recycler = Recycler(settings, seed)
    recycler.load_snr_dose_yoked_schedule(schedule, widths)
    recycler.observe_activations([torch.zeros(1, widths[0])])
    recycler._snr_ages[0][:] = [400, 4000, 300, 2400, 300, 0]
    recycler._snr_thresholds[0][:] = [100, 4000, 100, 1200, 100, 100]
    model = MLP(in_features=2, hidden_dims=widths, out_features=2)
    x = torch.zeros(1, 2)
    event = recycler.run_event(model, None, x, x, 1, 0)
    assert event.recycled[0].tolist() in ([0, 2], [0, 4])
    trace = dict(seed=seed, reset_events=[[1, [event.recycled[0].tolist()]]],
                 selection_events=[[1, {"0": event.selection_scores[0].tolist()}]])
    assert audit_pool(trace, widths, ties_only=True)["cutoff_ties"] == 1
    trace["reset_events"][0][1][0] = [2, 4]
    with pytest.raises(ValueError, match="Ranked draw with random ties differs"):
        audit_pool(trace, widths, ties_only=True)


@pytest.mark.parametrize("channels", [[16, 16], [16, 16, 16]])
def test_tie_replay_resumes_from_last_complete_task(tmp_path, monkeypatch, channels):
    pytest.importorskip("lop.utils.AdamGnT")
    plan = {"benchmark": {"tasks": 2, "classes_in_pair": [5, 1], "batch_size": 2,
                          "updates_per_task": 3, "learning_rate": 0.0003, "validation_per_class": 1,
                          "channel_mean": [0.5] * 3, "channel_std": [0.25] * 3,
                          "eval_steps": [1, 3], "late_hard_tasks_zero_based": [0]},
            "recovery_boost": 2.0, "recovery_steps": 100,
            "cnn": {"channels": channels, "fc_dims": [100, 100], "kernel_size": 5},
            "widths": [*channels, 100, 100]}
    manifest = tmp_path / "schedule.json"
    # Include the last convolution in the event to exercise the channel-to-dense reset slice.
    earlier = [0] * (len(channels) - 1)
    manifest.write_text(json.dumps({"widths": plan["widths"], "events": [[1, [*earlier, 1, 1, 1]],
                                       [5, [*earlier, 1, 2, 1]]], "total_resets": 7}))
    x = torch.randint(0, 256, (200, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(7))
    data = x, torch.arange(100).repeat_interleave(2)
    args = (data, data, 441, "replay_snr_random_ties", plan)
    options = dict(record_reset_events=True, replay_manifest=manifest)
    expected = run(*args, **options)
    checkpoint = (tmp_path / "tie.pt", (441, "replay_snr_random_ties"))
    save = torch.save

    def interrupt_on_second_save(state, path):
        if checkpoint[0].exists():
            raise InterruptedError("interrupted before checkpoint replacement")
        save(state, path)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupt_on_second_save)
        with pytest.raises(InterruptedError):
            run(*args, **options, checkpoint=checkpoint)
    resumed = run(*args, **options, checkpoint=checkpoint)
    expected.pop("elapsed_s")
    resumed.pop("elapsed_s")
    assert resumed == expected
