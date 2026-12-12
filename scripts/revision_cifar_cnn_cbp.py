"""Run the pinned convolutional Continual Backprop code on the revision CNN."""

from functools import lru_cache
from importlib import import_module, util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


CBP_REVISION = "3138c5556859e0e2918d40f113b40699b6575cfa"
DEFAULT_REFERENCE = Path(__file__).resolve().parents[1] / "runs/revision/reference-cbp"


@lru_cache(maxsize=1)
def _reference_classes():
    checkout = Path(os.environ.get("NEURON_DEATH_CBP_REFERENCE", DEFAULT_REFERENCE)).resolve()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args], text=True, stderr=subprocess.PIPE
        ).strip()

    try:
        revision = git("rev-parse", "HEAD")
        tracked_changes = git("status", "--porcelain", "--untracked-files=no")
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Continual Backprop checkout unavailable at {checkout}") from exc
    if revision != CBP_REVISION or tracked_changes:
        raise RuntimeError(f"Continual Backprop requires the clean pinned checkout {CBP_REVISION}")

    sys.path.insert(0, str(checkout))
    modules = ("lop.algos.convGnT", "lop.utils.AdamGnT")
    for module in modules:
        expected = checkout.joinpath(*module.split(".")).with_suffix(".py")
        spec = util.find_spec(module)
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
            raise RuntimeError(f"Expected {module} from {checkout}")
    return import_module(modules[0]).ConvGnT, import_module(modules[1]).AdamGnT


def native_adam(model, learning_rate):
    """Use the reference Adam with element-wise reset counters in every arm."""
    _, AdamGnT = _reference_classes()
    return AdamGnT(model.parameters(), lr=learning_rate)


class NativeConvCBP:
    """Supply the reference with the features used by the next weight layer."""

    state_fields = ("util", "bias_corrected_util", "ages", "mean_feature_act",
                    "mean_abs_feature_act", "accumulated_num_features_to_replace")

    def __init__(self, model, optimizer, rate, maturity):
        ConvGnT, AdamGnT = _reference_classes()
        if (model.activation_name != "relu" or model.norm_name != "none" or model.dropout_p
                or not model.n_conv or not isinstance(optimizer, AdamGnT)
                or any(parameter.device.type != "cpu" for parameter in model.parameters())):
            raise ValueError("Native ConvCBP requires a plain ReLU CNN and shared reference Adam on CPU")
        if not 0 < rate <= 1 or maturity < 0:
            raise ValueError("Invalid Continual Backprop replacement rate or maturity")

        self.model = model
        layers = []
        for layer in model.linears[:-1]:
            layers.extend((layer, model.act))
        layers.append(model.linears[-1])
        self.gnt = ConvGnT(
            layers, "relu", optimizer, decay_rate=0.99, replacement_rate=rate,
            util_type="adaptable_contribution", maturity_threshold=maturity,
            num_last_filter_outputs=model.flatten_spatial, device="cpu",
        )

    def state_dict(self):
        return {field: getattr(self.gnt, field) for field in self.state_fields}

    def load_state_dict(self, state):
        if set(state) != set(self.state_fields):
            raise ValueError("Continual Backprop checkpoint fields differ from the reference")
        for field in self.state_fields:
            setattr(self.gnt, field, state[field])

    @torch.no_grad()
    def step(self, posts):
        features = [self.model.pool(post.detach()) for post in posts[:self.model.n_conv]]
        features[-1] = features[-1].flatten(1)
        features.extend(post.detach() for post in posts[self.model.n_conv:])
        incoming, outgoing, counts = self.gnt.test_features(features)
        self.gnt.gen_new_features(incoming, outgoing, counts)
        self.gnt.update_optim_params(incoming, outgoing, counts)
        return np.asarray(counts, dtype=np.int64)
