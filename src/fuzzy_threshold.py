"""Causal state for the supervisor-requested fuzzy SNR threshold extension.

All feature measurements, memberships and inference live in probes.py. This
module owns only temporal state and reset/checkpoint bookkeeping.
"""
from dataclasses import asdict, dataclass
import copy

import numpy as np

from . import probes


@dataclass(frozen=True)
class FuzzyThresholdConfig:
    gain: float = 0.5
    short_decay: float = 0.9
    long_decay: float = 0.99
    warmup_steps: int = 5
    log_every: int = 100
    mode: str = "fuzzy"  # crisp and constant are attribution controls
    constant_multiplier: float = 1.0
    # V10 transfer experiment only; old MLP configurations remain restricted.
    allow_convolutional: bool = False

    def __post_init__(self):
        if not isinstance(self.allow_convolutional, bool):
            raise ValueError("allow_convolutional must be boolean")
        if not np.isfinite(self.gain) or not 0 <= self.gain <= 1:
            raise ValueError("fuzzy threshold gain must be finite and in [0, 1]")
        if not 0 <= self.short_decay < self.long_decay < 1:
            raise ValueError("require 0 <= short_decay < long_decay < 1")
        for value in (self.warmup_steps, self.log_every):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("fuzzy warmup_steps and log_every must be positive integers")
        if self.mode not in ("fuzzy", "crisp", "constant", "fuzzy_early", "age_only_early", "fuzzy_gradient_zero"):
            raise ValueError("unknown fuzzy threshold control mode")
        if not np.isfinite(self.constant_multiplier) or not 0.5 <= self.constant_multiplier <= 1.5:
            raise ValueError("constant_multiplier must be in [0.5, 1.5]")
        if self.mode != "constant" and self.constant_multiplier != 1.0:
            raise ValueError("constant_multiplier is only valid in constant mode")


class FuzzyThresholdMonitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.layers = []
        self.decisions = []

    def initialize(self, widths):
        self.layers = [dict(short=np.zeros(w), long=np.zeros(w),
                            count=np.zeros(w, dtype=np.int64)) for w in widths]
        self.decisions = []

    def observe(self, model, ages, thresholds, min_age, max_age):
        magnitudes = probes.incoming_gradient_magnitudes(model)
        if not self.layers:
            self.initialize([len(x) for x in ages])
        if len(magnitudes) != len(self.layers):
            raise ValueError("fuzzy threshold layer count mismatch")
        self.decisions = []
        for state, grad, age, threshold in zip(self.layers, magnitudes, ages, thresholds):
            if grad.shape != state["short"].shape:
                raise ValueError("fuzzy threshold width mismatch")
            first = state["count"] == 0
            for key, decay in (("short", self.cfg.short_decay), ("long", self.cfg.long_decay)):
                state[key] *= decay
                state[key] += (1 - decay) * grad
                state[key][first] = grad[first]
            state["count"] += 1
            self.decisions.append(probes.fuzzy_snr_thresholds(
                age, threshold, state["short"], state["long"],
                state["count"] >= self.cfg.warmup_steps,
                gain=self.cfg.gain, min_age=min_age, max_age=max_age,
                mode=self.cfg.mode, constant_multiplier=self.cfg.constant_multiplier,
            ))

    def reset(self, layer, selected):
        # A new incoming feature must not inherit the old feature's evidence.
        for values in self.layers[layer].values():
            values[selected] = 0

    def state_dict(self):
        return copy.deepcopy(dict(version=1, config=asdict(self.cfg),
                                  layers=self.layers, decisions=self.decisions))

    def load_state_dict(self, state, widths):
        saved_config = dict(state.get("config") or {})
        # Existing MLP checkpoints predate the explicit CNN opt-in.
        saved_config.setdefault("allow_convolutional", False)
        if state.get("version") != 1 or saved_config != asdict(self.cfg):
            raise RuntimeError("incompatible fuzzy threshold checkpoint")
        layers = state.get("layers", [])
        if len(layers) != len(widths):
            raise RuntimeError("fuzzy threshold checkpoint layer count mismatch")
        for layer, width in zip(layers, widths):
            for key in ("short", "long", "count"):
                values = np.asarray(layer[key])
                if values.shape != (width,) or not np.isfinite(values).all() or (values < 0).any():
                    raise RuntimeError("invalid fuzzy threshold checkpoint state")
        self.layers = copy.deepcopy(layers)
        self.decisions = copy.deepcopy(state["decisions"])
