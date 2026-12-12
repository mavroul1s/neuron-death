"""Check native ConvCBP on the last convolutional layer of the 5+1 CNN."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.revision_cifar_cnn_cbp import DEFAULT_REFERENCE, NativeConvCBP, native_adam
from scripts.revision_cifar_methods import run
from src.models import SmallCNN


def test_native_cbp_reset_has_the_reference_column_and_moment_behavior():
    checkout = Path(os.environ.get("NEURON_DEATH_CBP_REFERENCE", DEFAULT_REFERENCE))
    if not checkout.exists():
        pytest.skip("Pinned Continual Backprop checkout unavailable")

    generator = torch.Generator().manual_seed(7)
    model = SmallCNN(channels=[16, 16], fc_dims=[100, 100], out_features=100,
                     kernel_size=5, generator=generator)
    optimizer = native_adam(model, 0.0003)
    learner = NativeConvCBP(model, optimizer, rate=1 / 16, maturity=100)
    x = torch.randn(2, 3, 32, 32, generator=generator)
    output, _, posts = model.forward_with_activations(x)
    output.square().mean().backward()
    optimizer.step()

    source = model.convs[-1].weight
    destination = model.fcs[0].weight
    previous_source = source.detach().clone()
    previous_destination = destination.detach().clone()
    source_state = optimizer.state[source]
    destination_state = optimizer.state[destination]
    source_state["exp_avg"].fill_(0.25)
    source_state["exp_avg_sq"].fill_(0.5)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        destination_state[key].fill_(0.5)
    learner.gnt.ages[1].fill_(100)

    np.testing.assert_array_equal(learner.step(posts), [0, 1, 0, 0])
    channel = torch.where(learner.gnt.ages[1] == 0)[0].item()
    assert model.flatten_spatial == 64
    columns = slice(channel * 64, (channel + 1) * 64)
    untouched = torch.ones(destination.shape[1], dtype=torch.bool)
    untouched[columns] = False

    assert not torch.equal(source[channel], previous_source[channel])
    assert torch.all(source_state["exp_avg"][channel] == 0.25)
    assert torch.all(source_state["exp_avg_sq"][channel] == 0)
    assert torch.all(source_state["step"][channel] == 0)
    assert torch.all(destination[:, columns] == 0)
    assert torch.equal(destination[:, untouched], previous_destination[:, untouched])
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert torch.all(destination_state[key][:, columns] == 0)
        assert torch.all(destination_state[key][:, untouched] == 0.5)


def test_native_cbp_task_resume_preserves_replacements(tmp_path, monkeypatch):
    checkout = Path(os.environ.get("NEURON_DEATH_CBP_REFERENCE", DEFAULT_REFERENCE))
    if not checkout.exists():
        pytest.skip("Pinned Continual Backprop checkout unavailable")
    plan = {
        "benchmark": dict(tasks=2, classes_in_pair=[2, 1], batch_size=4, updates_per_task=18,
                          learning_rate=0.0003, validation_per_class=2, channel_mean=[0.5] * 3,
                          channel_std=[0.25] * 3, eval_steps=[6, 18], late_hard_tasks_zero_based=[0]),
        "cnn": dict(channels=[4, 4, 4], fc_dims=[8, 8], kernel_size=5),
        "cbp_rate": 0.028,
        "cbp_maturity_updates": 3,
    }
    labels = torch.arange(100).repeat_interleave(10)
    pixels = torch.randint(0, 256, (len(labels), 3, 32, 32), dtype=torch.uint8,
                           generator=torch.Generator().manual_seed(7))
    args = ((pixels, labels), None, 7, "cbp", plan)
    expected = run(*args, record_reset_events=True)
    assert all(sum(counts) > 0 for counts in expected["reset_counts"])
    checkpoint = (tmp_path / "cbp.pt", (7, "cbp"))
    save = torch.save

    def interrupt(*args, **kwargs):
        if checkpoint[0].exists():
            raise InterruptedError("interrupted before checkpoint replacement")
        save(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupt)
        with pytest.raises(InterruptedError):
            run(*args, record_reset_events=True, checkpoint=checkpoint)
    resumed = run(*args, record_reset_events=True, checkpoint=checkpoint)
    expected.pop("elapsed_s")
    resumed.pop("elapsed_s")
    assert resumed == expected
