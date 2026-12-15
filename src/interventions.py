"""Recycling interventions and regularisers.

Contains ReDo (Sokar et al. 2023), Self-Normalized Resets (SNR; Farias &
Jozefiak 2025), ReGraMa (Liu et al. 2025), our size-matched controls, L2, and
shrink-and-perturb.

Two things in here are load-bearing for the paper:

**Zeroing the outgoing weights.** ReDo re-initialises a recycled neuron's
incoming weights and sets its *outgoing* weights to zero; that is what makes the
event function-preserving for a genuinely dead unit. Applying the mask to
incoming weights only is a known reimplementation bug that turns ReDo into a far
more destructive intervention while still producing plausible curves
(CLAUDE.md §6). ``tests/test_interventions.py::test_redo_preserves_function``
exists solely to catch it.

**Per-event, per-layer cardinality matching.** ``k`` is recomputed at every
event for every layer. Sokar et al.'s own random baseline used a fixed
percentage on a cosine schedule, which confounds *which* neurons are recycled
with *how many*. Removing that confound is the crux of C1, so ``k`` must never
become a schedule or a fixed fraction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import probes
from .probes import LayerProbe, ProbeConfig

#: Recycling arms of the primary experiment (protocol §B.1).
RECYCLE_KINDS = (
    "cbp",
    "none",
    "redo",
    "random_matched",
    "inverse_matched",
    "snr",
    "snr_recovery",
    "snr_dose_yoked",
    "snr_fuzzy",
    "snr_fuzzy_recovery",
    "regrama",
    "fuzzy",
    "fuzzy_trend",
    "fuzzy_v2",
    "fuzzy_v2_yoked_random",
    "fuzzy_budget",
    "fuzzy_budget_yoked_random",
)

# The SNR firing event is ``post_activation > 0``. These activations preserve
# the sign of their pre-activation, so extending the already validated
# ReLU/GELU controller to LeakyReLU and SiLU changes neither the firing rule nor
# the fuzzy inputs. Bounded activations stay behind a separate calibration gate.
FUZZY_SNR_ACTIVATIONS = ("relu", "leaky_relu", "gelu", "silu")


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def select_recycle_indices(
    kind: str,
    scores: np.ndarray,
    tau: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Choose which neurons of one layer to recycle at one event.

    Returns ``(selected_indices, dormant_indices)``; both sorted ascending.
    Every arm recycles exactly ``k = |dormant set|`` neurons, so the arms differ
    only in *which* neurons, never in *how many*.
    """
    scores = np.asarray(scores, dtype=np.float64)
    h = scores.size
    dormant = np.flatnonzero(scores <= tau)  # Sokar: tau-dormant iff s <= tau
    k = int(dormant.size)

    if kind == "none" or k == 0:
        return np.empty(0, dtype=np.int64), dormant
    if kind == "redo":
        return dormant.astype(np.int64), dormant
    if kind == "random_matched":
        # Uniformly at random from the whole layer -- not from the complement of
        # the dormant set. The control asks "does recycling k arbitrary neurons
        # do as well as recycling the k quietest", so the draw must be over all
        # neurons.
        return np.sort(rng.choice(h, size=k, replace=False)).astype(np.int64), dormant
    if kind == "inverse_matched":
        # k highest-scoring neurons. Stable sort so ties break by index and the
        # arm is reproducible.
        order = np.argsort(-scores, kind="stable")
        return np.sort(order[:k]).astype(np.int64), dormant
    raise ValueError(f"unknown recycling kind {kind!r}; known: {RECYCLE_KINDS}")


# ---------------------------------------------------------------------------
# Applying a recycle
# ---------------------------------------------------------------------------


@torch.no_grad()
def _reset_optimizer_slice(
    optimizer: Optional[torch.optim.Optimizer],
    param: torch.Tensor,
    index: torch.Tensor,
    dim: int,
    spatial: int = 1,
) -> None:
    """Zero the optimizer's per-parameter state for the recycled slice.

    Sokar et al.'s Algorithm 1 resets the optimizer state of the recycled
    weights; without it, a freshly re-initialised neuron inherits the momentum
    (or Adam moments) of the dead neuron it replaced and is immediately dragged
    back down.

    Adam's ``step`` counter is a per-parameter scalar and cannot be reset for a
    slice without also resetting it for the untouched weights of the same
    tensor, which would change their bias correction. It is therefore left
    alone -- a deliberate, documented deviation.
    """
    if optimizer is None:
        return
    state = optimizer.state.get(param)
    if not state:
        return
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != param.shape:
            continue  # 'step' scalars and anything else non-conformant
        if dim == 0:
            value[index] = 0
        elif dim == 1:
            if spatial == 1:
                value[:, index] = 0
            else:
                # conv -> flatten -> Linear: mirror the weight slicing exactly,
                # or the moments of the wrong columns get cleared.
                for c in index.tolist():
                    value[:, flattened_channel_columns(int(c), spatial)] = 0
        else:
            raise ValueError(f"unsupported dim {dim}")


def flattened_channel_columns(channel: int, spatial: int) -> slice:
    """Columns of a post-flatten Linear that belong to one conv channel.

    A feature map flattened with ``.reshape(N, -1)`` is channel-major, so
    channel ``c`` owns ``[c*spatial, (c+1)*spatial)``.

    Isolated into its own function because CLAUDE.md §5.5 singles this out:
    "getting that indexing wrong will silently zero the wrong columns". An
    off-by-``spatial`` here recycles one channel and blanks another's outgoing
    weights, and nothing raises.
    """
    return slice(channel * spatial, (channel + 1) * spatial)


@torch.no_grad()
def _zero_outgoing(module, idx_t: torch.Tensor, spatial: int) -> None:
    """Zero the outgoing weights of the given units of the previous layer."""
    if spatial == 1:
        # Linear (H_next, H) or Conv2d (C_next, C, kH, kW): unit is axis 1.
        module.weight[:, idx_t] = 0.0
        return
    # conv -> flatten -> Linear: each unit owns `spatial` contiguous columns.
    for c in idx_t.tolist():
        module.weight[:, flattened_channel_columns(int(c), spatial)] = 0.0


@torch.no_grad()
def recycle_neurons(
    model,
    layer_idx: int,
    indices: np.ndarray,
    weight_generator: Optional[torch.Generator] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    reset_optimizer_state: bool = True,
) -> int:
    """Re-initialise the given units of one hidden layer, in place.

    Sokar et al. 2023, Algorithm 1:
      * incoming weights re-sampled from the layer's *original* init
        distribution, bias reset to its init value;
      * outgoing weights set to **zero**.

    Works for a fully-connected neuron and for a conv channel, where "incoming
    weights" is the whole filter bank ``W[c, :, :, :]`` and the outgoing slice
    may span every spatial position belonging to that channel (CLAUDE.md §5.5).

    Returns the number of units recycled.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return 0

    mod_in = model.incoming_linear(layer_idx)
    mod_out = model.outgoing_linear(layer_idx)
    spatial = getattr(model, "outgoing_spatial", lambda _: 1)(layer_idx)
    device = mod_in.weight.device
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)

    # --- incoming ---------------------------------------------------------
    new_w = model.sample_incoming_weights(layer_idx, int(idx.size), weight_generator)
    mod_in.weight[idx_t] = new_w.to(device=device, dtype=mod_in.weight.dtype)
    if mod_in.bias is not None:
        mod_in.bias[idx_t] = model.init_bias_value(layer_idx)

    # --- outgoing: THE half that gets forgotten ---------------------------
    _zero_outgoing(mod_out, idx_t, spatial)
    # The outgoing layer's *bias* is untouched: it is not a property of this
    # unit, and zeroing it would change the function for every other unit.

    if reset_optimizer_state:
        _reset_optimizer_slice(optimizer, mod_in.weight, idx_t, dim=0)
        if mod_in.bias is not None:
            _reset_optimizer_slice(optimizer, mod_in.bias, idx_t, dim=0)
        _reset_optimizer_slice(
            optimizer, mod_out.weight, idx_t, dim=1, spatial=spatial
        )

    return int(idx.size)


# ---------------------------------------------------------------------------
# The recycler
# ---------------------------------------------------------------------------


@dataclass
class RecyclerConfig:
    kind: str = "none"
    tau: float = 0.0
    freq: int = 1000  # F = 1000 optimizer steps (Sokar et al. 2023)
    score_batch_size: int = 64  # Sokar et al.'s default
    reset_optimizer_state: bool = True
    composition_on_reference: bool = True
    event_composition: bool = True
    # SNR implementation defaults from the authors' official Permuted-MNIST
    # Colab. eta is the upper-tail rejection probability, so the corresponding
    # inter-firing-time percentile is 1 - eta.
    snr_eta: float = 0.08
    snr_tau_max: int = 20_000
    snr_update_every_tasks: int = 16
    snr_expansion_factor: float = 2.0
    snr_min_age: int = 100
    # Recovery-Accelerated SNR: after a reset, temporarily amplify gradients
    # for the zeroed outgoing slice so the new feature reconnects sooner.
    recovery_boost: float = 1.0
    recovery_steps: int = 0
    # Fixed per-step/per-layer reset cardinalities for the V5 dose control.
    # The file is part of the frozen experiment bundle and its hash is pinned
    # in that experiment's plan.
    yoked_schedule_path: str = ""
    replay_selection: str = "snr"
    schedule_sha256: str = ""
    learning_degree: dict = field(default_factory=dict)
    fuzzy_threshold: dict = field(default_factory=dict)
    # Opt-in for the new benchmark, applied identically to ALL its arms.
    # A later layer's incoming reset can otherwise overwrite an earlier
    # layer's zero outgoing slice at their intersection.
    zero_outgoing_after_event: bool = False

    def __post_init__(self):
        if self.kind not in RECYCLE_KINDS:
            raise ValueError(f"unknown recycling kind {self.kind!r}; known: {RECYCLE_KINDS}")
        if not self.event_composition and self.kind not in (
                "snr", "snr_recovery", "snr_fuzzy", "snr_fuzzy_recovery", "snr_dose_yoked"):
            raise ValueError("count-only logging requires an SNR-family reset policy")
        if self.freq <= 0:
            raise ValueError("recycling freq must be positive")
        if not 0.0 < self.snr_eta < 1.0:
            raise ValueError("snr_eta must be strictly between 0 and 1")
        if self.snr_tau_max <= 0:
            raise ValueError("snr_tau_max must be positive")
        if self.snr_update_every_tasks <= 0:
            raise ValueError("snr_update_every_tasks must be positive")
        if self.snr_expansion_factor < 1.0:
            raise ValueError("snr_expansion_factor must be at least 1")
        if not 0 < self.snr_min_age <= self.snr_tau_max:
            raise ValueError("snr_min_age must be in [1, snr_tau_max]")
        if self.kind in ("snr_recovery", "snr_fuzzy_recovery") or (self.kind == "snr_dose_yoked" and self.recovery_steps > 0):
            if not np.isfinite(self.recovery_boost) or self.recovery_boost <= 1.0:
                raise ValueError("snr_recovery recovery_boost must be finite and greater than one")
            if self.recovery_steps <= 0:
                raise ValueError("snr_recovery recovery_steps must be positive")
        elif self.recovery_boost != 1.0 or self.recovery_steps != 0:
            raise ValueError("recovery parameters are only valid for snr_recovery")
        if self.replay_selection not in ("snr", "random", "inactive", "snr_random_ties", "redo") or (
                self.replay_selection != "snr" and self.kind != "snr_dose_yoked"):
            raise ValueError("random replay selection requires a dose-yoked control")
        if self.schedule_sha256 and (
            self.kind != "snr_dose_yoked" or len(self.schedule_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.schedule_sha256)
        ):
            raise ValueError("schedule_sha256 must be a lowercase SHA-256 for a dose-yoked control")
        if self.kind == "snr_dose_yoked" and not self.yoked_schedule_path:
            raise ValueError("snr_dose_yoked requires yoked_schedule_path")
        if self.kind != "snr_dose_yoked" and self.yoked_schedule_path:
            raise ValueError("yoked_schedule_path is only valid for snr_dose_yoked")
        if self.kind in ("snr_fuzzy", "snr_fuzzy_recovery"):
            from .fuzzy_threshold import FuzzyThresholdConfig
            self.fuzzy_threshold = vars(FuzzyThresholdConfig(**self.fuzzy_threshold)).copy()
        elif self.fuzzy_threshold:
            raise ValueError("fuzzy_threshold is only valid for fuzzy SNR arms")

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "RecyclerConfig":
        d = dict(d or {})
        return cls(
            kind=d.get("kind", "none"),
            tau=float(d.get("tau", 0.0)),
            freq=int(d.get("freq", 1000)),
            score_batch_size=int(d.get("score_batch_size", 64)),
            reset_optimizer_state=bool(d.get("reset_optimizer_state", True)),
            composition_on_reference=bool(d.get("composition_on_reference", True)),
            event_composition=bool(d.get("event_composition", True)),
            snr_eta=float(d.get("snr_eta", 0.08)),
            snr_tau_max=int(d.get("snr_tau_max", 20_000)),
            snr_update_every_tasks=int(d.get("snr_update_every_tasks", 16)),
            snr_expansion_factor=float(d.get("snr_expansion_factor", 2.0)),
            snr_min_age=int(d.get("snr_min_age", 100)),
            recovery_boost=float(d.get("recovery_boost", 1.0)),
            recovery_steps=int(d.get("recovery_steps", 0)),
            replay_selection=d.get("replay_selection", "snr"),
            schedule_sha256=d.get("schedule_sha256", ""),
            yoked_schedule_path=str(d.get("yoked_schedule_path", "")),
            learning_degree=dict(d.get("learning_degree", {})),
            fuzzy_threshold=dict(d.get("fuzzy_threshold", {})),
            zero_outgoing_after_event=bool(d.get("zero_outgoing_after_event", False)),
        )

    def to_dict(self) -> dict:
        return {
            **({"fuzzy_threshold": self.fuzzy_threshold} if self.fuzzy_threshold else {}),
            "kind": self.kind,
            "tau": self.tau,
            "freq": self.freq,
            "score_batch_size": self.score_batch_size,
            "reset_optimizer_state": self.reset_optimizer_state,
            "composition_on_reference": self.composition_on_reference,
            **({"event_composition": False} if not self.event_composition else {}),
            "snr_eta": self.snr_eta,
            "snr_tau_max": self.snr_tau_max,
            "snr_update_every_tasks": self.snr_update_every_tasks,
            "snr_expansion_factor": self.snr_expansion_factor,
            "snr_min_age": self.snr_min_age,
            "recovery_boost": self.recovery_boost,
            "recovery_steps": self.recovery_steps,
            "yoked_schedule_path": self.yoked_schedule_path,
            **({"replay_selection": self.replay_selection} if self.replay_selection != "snr" else {}),
            **({"schedule_sha256": self.schedule_sha256} if self.schedule_sha256 else {}),
            "learning_degree": self.learning_degree,
            "zero_outgoing_after_event": self.zero_outgoing_after_event,
        }


@dataclass
class EventResult:
    """Outcome of one recycling event, across all hidden layers."""

    event_idx: int
    step: int
    task_idx: int
    rows: List[dict] = field(default_factory=list)
    recycled: Dict[int, np.ndarray] = field(default_factory=dict)
    selection_scores: Dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def total_recycled(self) -> int:
        return int(sum(v.size for v in self.recycled.values()))


class Recycler:
    """Runs a recycling event every F optimizer steps.

    The intervention and its measurement use deliberately different batches:

    * **selection** uses a fresh 64-example batch from the current task, exactly
      as Sokar et al.'s Algorithm 1 specifies;
    * **composition logging** uses the fixed 2048-example probe batch, because
      "was this neuron genuinely dead" is a claim about the network, not about
      64 draws. Sixty-four samples would systematically over-report
      ``dead_exact`` and inflate exactly the number C1 is about.

    Both random streams (weight resampling, random-matched selection) are
    dedicated generators, checkpointed with the run, so recycling is
    reproducible independently of anything else that consumes randomness.
    """

    def __init__(
        self,
        cfg: RecyclerConfig,
        seed: int,
        probe_cfg: Optional[ProbeConfig] = None,
        run_id: str = "",
    ):
        self.cfg = cfg
        self.run_id = run_id
        self.probe_cfg = probe_cfg or ProbeConfig()
        # CPU generators: recycling must be bit-identical whether a resumed run
        # lands on a T4 or a laptop.
        self._weight_gen = torch.Generator()
        self._weight_gen.manual_seed(int(seed) ^ 0x5EED_1)
        self._select_rng = np.random.default_rng([int(seed), 0x5EED_2])
        self._tie_rng = (np.random.default_rng([int(seed), 0x5EED_3])
                         if cfg.replay_selection in ("inactive", "snr_random_ties") else None)
        self.event_idx = 0
        # SNR state is kept on CPU.  Its histogram is sparse in the age axis:
        # with a mini-batch implementation, observed ages are mostly multiples
        # of batch size, so a dense H x 20,001 array would waste ~120 MB for the
        # default MLP and bloat every checkpoint.
        self._snr_ages: List[np.ndarray] = []
        self._snr_thresholds: List[np.ndarray] = []
        self._snr_hist: List[Dict[int, np.ndarray]] = []
        self._snr_pending: List[np.ndarray] = []
        self._recovery_until: List[np.ndarray] = []
        self.learning_monitor = None
        self.threshold_monitor = None
        if self.cfg.kind in ("snr_fuzzy", "snr_fuzzy_recovery"):
            from .fuzzy_threshold import FuzzyThresholdConfig, FuzzyThresholdMonitor
            self.threshold_monitor = FuzzyThresholdMonitor(FuzzyThresholdConfig(**cfg.fuzzy_threshold))
        self._yoked_schedule: Dict[int, Dict[int, int]] = {}

    @property
    def enabled(self) -> bool:
        return self.cfg.kind != "none"

    def due(self, step: int) -> bool:
        """True on steps 1000, 2000, ... (never on step 0: an event before any
        training would recycle the initialisation itself)."""
        if self.cfg.kind in ("fuzzy", "fuzzy_trend", "fuzzy_v2", "fuzzy_budget"):
            return self.learning_monitor is not None and any(
                self.learning_monitor.selected(li).size
                for li in range(len(self.learning_monitor.widths))
            )
        if self.cfg.kind in ("fuzzy_v2_yoked_random", "fuzzy_budget_yoked_random"):
            return step in self._yoked_schedule
        if self.cfg.kind in ("snr", "snr_recovery", "snr_fuzzy", "snr_fuzzy_recovery"):
            return step > 0 and any(np.any(mask) for mask in self._snr_pending)
        if self.cfg.kind == "snr_dose_yoked":
            return step in self._yoked_schedule
        return self.cfg.kind != "cbp" and self.enabled and step > 0 and step % self.cfg.freq == 0

    @property
    def needs_training_activations(self) -> bool:
        """Whether the training forward must expose hidden activations."""
        return self.cfg.kind in ("snr", "snr_recovery", "snr_dose_yoked", "snr_fuzzy", "snr_fuzzy_recovery")

    def initialize_learning_monitor(self, model) -> None:
        if self.threshold_monitor is not None:
            # Existing configs remain MLP-only. V10 explicitly opts into CNN
            # channels after slice/recovery tests and a separate health gate.
            # Normalized, bounded-activation and dropout extensions stay gated.
            if (getattr(model, "activation_name", None) not in FUZZY_SNR_ACTIVATIONS
                    or (not self.threshold_monitor.cfg.allow_convolutional
                        and any(model.incoming_linear(li).weight.ndim != 2 for li in range(model.n_hidden)))
                    or getattr(model, "norm_name", "none") != "none"
                    or getattr(model, "dropout_p", 0.0) != 0.0):
                allowed = ", ".join(FUZZY_SNR_ACTIVATIONS)
                raise ValueError(
                    f"fuzzy SNR requires a plain MLP with one of [{allowed}], "
                    "without normalization or dropout"
                )
        if self.cfg.kind not in ("fuzzy", "fuzzy_trend", "fuzzy_v2", "fuzzy_budget"):
            return

        if (getattr(model, "activation_name", None) != "relu"
                or getattr(model, "norm_name", None) != "none"
                or getattr(model, "dropout_p", 0.0) != 0.0
                or any(m.weight.ndim != 2 for m in model.linears)):
            raise ValueError("fuzzy controllers require a plain ReLU MLP without dropout")
        settings = dict(self.cfg.learning_degree, kind=self.cfg.kind)
        if self.cfg.kind in ("fuzzy_v2", "fuzzy_budget"):
            from .temporal_fuzzy import TemporalFuzzyConfig, TemporalFuzzyMonitor
            self.learning_monitor = TemporalFuzzyMonitor(
                TemporalFuzzyConfig.from_dict(settings), model
            )
        else:
            from .learning_degree import LearningDegreeConfig, LearningDegreeMonitor
            self.learning_monitor = LearningDegreeMonitor(
                LearningDegreeConfig.from_dict(settings), model.hidden_dims
            )

    def load_yoked_schedule(self, path, widths: Sequence[int]) -> None:
        """Load the exact per-step/per-layer reset counts from a completed V2 run."""
        if self.cfg.kind not in ("fuzzy_v2_yoked_random", "fuzzy_budget_yoked_random"):
            return
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["step", "layer_idx", "k"])
        rows = table.to_pylist()
        schedule: Dict[int, Dict[int, int]] = {}
        for row in rows:
            step, layer_idx, k = int(row["step"]), int(row["layer_idx"]), int(row["k"])
            if layer_idx < 0 or layer_idx >= len(widths) or k < 0 or k > int(widths[layer_idx]):
                raise ValueError("invalid row in fuzzy V2 yoked schedule")
            if layer_idx in schedule.setdefault(step, {}):
                raise ValueError("duplicate step/layer in fuzzy V2 yoked schedule")
            schedule[step][layer_idx] = k
        expected = set(range(len(widths)))
        if not schedule or any(set(layers) != expected for layers in schedule.values()):
            raise ValueError("fuzzy V2 yoked schedule is empty or incomplete")
        self._yoked_schedule = schedule

    def load_snr_dose_yoked_schedule(self, path, widths: Sequence[int]) -> None:
        """Load frozen RA-SNR event times and per-layer cardinalities.

        The control keeps SNR's own inter-firing-age ranking but receives the
        exact reset dose of the paired RA-SNR run.  This tests whether RA-SNR's
        held-out gain can be explained by its 6.7% higher realised reset count.
        Selected identities are deliberately recomputed because the two model
        trajectories differ; only the schedule and dose are yoked.
        """
        if self.cfg.kind != "snr_dose_yoked":
            return
        path = Path(path)
        if self.cfg.schedule_sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != self.cfg.schedule_sha256:
            raise ValueError("dose-yoked schedule SHA-256 mismatch")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        expected_widths = [int(width) for width in widths]
        if payload.get("widths") != expected_widths:
            raise ValueError("SNR dose-yoked schedule widths do not match the model")
        schedule: Dict[int, Dict[int, int]] = {}
        previous_step = 0
        for item in payload.get("events", []):
            step = int(item[0])
            counts = [int(value) for value in item[1]]
            if step <= previous_step or len(counts) != len(expected_widths):
                raise ValueError("invalid SNR dose-yoked event grid")
            if any(k < 0 or k > width for k, width in zip(counts, expected_widths)):
                raise ValueError("invalid SNR dose-yoked cardinality")
            if sum(counts) <= 0:
                raise ValueError("SNR dose-yoked events must contain at least one reset")
            schedule[step] = {layer: k for layer, k in enumerate(counts)}
            previous_step = step
        if not schedule:
            raise ValueError("SNR dose-yoked schedule is empty")
        declared_total = int(payload.get("total_resets", -1))
        actual_total = sum(sum(layers.values()) for layers in schedule.values())
        if declared_total != actual_total:
            raise ValueError("SNR dose-yoked schedule total does not match its manifest")
        self._yoked_schedule = schedule

    def needs_learning_observation(self, step: int) -> bool:
        return (self.learning_monitor is not None
                and self.learning_monitor.should_observe(step))

    def observe_learning(self, model, posts, step, task_idx, step_in_task):
        rows = self.learning_monitor.observe(
            model, posts, step, task_idx, step_in_task
        )
        for row in rows:
            row["run_id"] = self.run_id
        return rows

    def _initialize_snr(self, widths: Sequence[int]) -> None:
        self._snr_ages = [np.zeros(int(h), dtype=np.int64) for h in widths]
        self._snr_thresholds = [
            np.full(int(h), self.cfg.snr_tau_max, dtype=np.int64) for h in widths
        ]
        self._snr_hist = [{} for _ in widths]
        self._snr_pending = [np.zeros(int(h), dtype=bool) for h in widths]
        self._recovery_until = [np.full(int(h), -1, dtype=np.int64) for h in widths]

    def _snr_add_intervals(
        self, layer_idx: int, ages: np.ndarray, mask: np.ndarray
    ) -> None:
        """Add completed/censored inter-firing intervals to the sparse histogram."""
        idx = np.flatnonzero(mask & (ages > 0))
        if idx.size == 0:
            return
        hist = self._snr_hist[layer_idx]
        clipped = np.minimum(ages[idx], self.cfg.snr_tau_max)
        for age in np.unique(clipped):
            age_i = int(age)
            counts = hist.setdefault(
                age_i, np.zeros(ages.size, dtype=np.int64)
            )
            counts[idx[clipped == age]] += 1

    @torch.no_grad()
    def observe_activations(self, posts: Sequence[torch.Tensor]) -> None:
        """Update SNR inter-firing ages from one training mini-batch.

        This follows the released implementation: a unit fires if it is
        positive for at least one example (and, for a convolutional channel,
        at least one spatial position) in the mini-batch.  A non-firing unit's
        age increases by the number of examples in that mini-batch.
        """
        if self.cfg.kind not in ("snr", "snr_recovery", "snr_dose_yoked", "snr_fuzzy", "snr_fuzzy_recovery"):
            return
        widths = [int(probes.as_unit_matrix(p).shape[1]) for p in posts]
        if not self._snr_ages:
            self._initialize_snr(widths)
        if widths != [int(a.size) for a in self._snr_ages]:
            raise ValueError("SNR state does not match the model's hidden widths")

        for layer_idx, post in enumerate(posts):
            units = probes.as_unit_matrix(post.detach())
            fired = (units > 0).any(dim=0).cpu().numpy().astype(bool, copy=False)
            ages = self._snr_ages[layer_idx]
            self._snr_add_intervals(layer_idx, ages, fired)
            ages[fired] = 0
            ages[~fired] += int(post.shape[0])
            self._snr_pending[layer_idx] = ages >= self._snr_thresholds[layer_idx]

    def observe_threshold_gradients(self, model, step: int, task_idx: int) -> list:
        """Called after backward, before any recovery boost or optimizer step."""
        if self.threshold_monitor is None:
            return []
        if not self._snr_ages:
            raise RuntimeError("fuzzy SNR requires the training activation observation first")
        self.threshold_monitor.observe(model, self._snr_ages, self._snr_thresholds,
                                       self.cfg.snr_min_age, self.cfg.snr_tau_max)
        self._snr_pending = [d["selected"].copy() for d in self.threshold_monitor.decisions]
        return probes.fuzzy_threshold_rows(self.run_id, task_idx, step,
                                          self._snr_ages, self._snr_thresholds,
                                          self.threshold_monitor)

    def end_task(self, task_idx: int) -> None:
        """Update SNR's neuron-specific thresholds at the official cadence."""
        if self.cfg.kind not in ("snr", "snr_recovery", "snr_dose_yoked", "snr_fuzzy", "snr_fuzzy_recovery") or not self._snr_ages:
            return
        if (int(task_idx) + 1) % self.cfg.snr_update_every_tasks != 0:
            return

        percentile = 1.0 - self.cfg.snr_eta
        for layer_idx, ages in enumerate(self._snr_ages):
            hist = self._snr_hist[layer_idx]
            total = np.zeros(ages.size, dtype=np.int64)
            for counts in hist.values():
                total += counts
            target = percentile * total
            cumulative = np.zeros(ages.size, dtype=np.int64)
            quantile = np.ones(ages.size, dtype=np.int64)
            unresolved = total > 0
            for age, counts in sorted(hist.items()):
                cumulative += counts
                hit = unresolved & (cumulative >= target)
                quantile[hit] = int(age)
                unresolved[hit] = False

            old = self._snr_thresholds[layer_idx]
            updated = np.where(
                quantile < old,
                quantile,
                np.ceil(self.cfg.snr_expansion_factor * old).astype(np.int64),
            )
            self._snr_thresholds[layer_idx] = np.clip(
                updated, self.cfg.snr_min_age, self.cfg.snr_tau_max
            ).astype(np.int64)
            self._snr_hist[layer_idx] = {}
            self._snr_pending[layer_idx] = (
                ages >= self._snr_thresholds[layer_idx]
            )

    @torch.no_grad()
    def mark_recovery(self, layer_idx: int, selected: np.ndarray, step: int) -> None:
        """Start the post-reset reconnection window for RA-SNR units."""
        if self.cfg.kind not in ("snr_recovery", "snr_fuzzy_recovery", "snr_dose_yoked") or selected.size == 0 or self.cfg.recovery_steps == 0:
            return
        self._recovery_until[layer_idx][selected] = int(step) + self.cfg.recovery_steps

    def apply_recovery_gradient_boost(self, model, step: int) -> None:
        """Amplify only recovering units' zeroed outgoing-weight gradients.

        SNR preserves the current function by zeroing outgoing weights.  That
        also delays useful gradient flow into the reinitialized incoming
        weights.  RA-SNR keeps SNR's detector and reset unchanged, but briefly
        accelerates reconnection of that outgoing slice.  Untouched gradients
        and standard SNR follow their established execution path exactly.
        """
        if self.cfg.kind not in ("snr_recovery", "snr_fuzzy_recovery", "snr_dose_yoked") or not self._recovery_until or self.cfg.recovery_steps == 0:
            return
        factor = self.cfg.recovery_boost
        for layer_idx, until in enumerate(self._recovery_until):
            selected = np.flatnonzero(int(step) <= until)
            if selected.size == 0:
                continue
            outgoing = model.outgoing_linear(layer_idx)
            grad = outgoing.weight.grad
            if grad is None:
                continue
            idx = torch.as_tensor(selected, dtype=torch.long, device=grad.device)
            spatial = getattr(model, "outgoing_spatial", lambda _: 1)(layer_idx)
            if spatial == 1:
                # Advanced indexing returns a copy, so write the scaled block
                # back explicitly; an in-place mul on ``grad[:, idx]`` would
                # silently leave the real gradient unchanged.
                grad.index_copy_(
                    1, idx, grad.index_select(1, idx).mul(factor)
                )
            else:
                for unit in idx.tolist():
                    grad[:, flattened_channel_columns(int(unit), spatial)].mul_(factor)

    @staticmethod
    def _grama_scores(model) -> List[np.ndarray]:
        """Eq. 2 / official ReGraMa implementation, one score per hidden unit."""
        out: List[np.ndarray] = []
        for layer_idx in range(model.n_hidden):
            grad = model.incoming_linear(layer_idx).weight.grad
            if grad is None:
                h = int(model.hidden_dims[layer_idx])
                out.append(np.full(h, np.inf, dtype=np.float64))
                continue
            reduce_dims = tuple(range(1, grad.ndim))
            magnitude = grad.detach().abs().mean(dim=reduce_dims)
            normalized = magnitude / (magnitude.mean() + 1e-9)
            out.append(normalized.to(torch.float64).cpu().numpy())
        return out

    @torch.no_grad()
    def run_event(
        self,
        model,
        optimizer: Optional[torch.optim.Optimizer],
        score_x: torch.Tensor,
        probe_x: torch.Tensor,
        step: int,
        task_idx: int,
        ref_x: Optional[torch.Tensor] = None,
    ) -> EventResult:
        was_training = model.training
        model.eval()
        try:
            if self.cfg.event_composition:
                # 1. Scores, from the 64-example batch (Sokar Algorithm 1).
                _, _, score_posts = model.forward_with_activations(score_x)
                # as_unit_matrix folds a conv layer's (N, C, H, W) to (N*H*W, C) so
                # the unit is the channel. Without it a conv layer yields C*H*W
                # "units" and every index downstream is meaningless.
                layer_scores = [
                    probes.sokar_scores(
                        probes.mean_abs_activation(probes.as_unit_matrix(p))
                    )
                    .cpu()
                    .numpy()
                    for p in score_posts
                ]
                grama_scores = (
                    self._grama_scores(model) if self.cfg.kind == "regrama" else None
                )

                # 2. Composition, from the full probe batch, BEFORE any weights move.
                # compute_erank=False: the composition table does not use effective
                # rank, and the SVD dominates probe cost.
                cur_probes = probes.probe_model(
                    model, probe_x, self.probe_cfg, compute_erank=False
                )
                ref_probes = (
                    probes.probe_model(model, ref_x, self.probe_cfg, compute_erank=False)
                    if (ref_x is not None and self.cfg.composition_on_reference)
                    else None
                )

            elif self.cfg.kind == "snr_dose_yoked" and self.cfg.replay_selection == "redo":
                _, _, score_posts = model.forward_with_activations(score_x)
                layer_scores = [
                    probes.sokar_scores(probes.mean_abs_activation(probes.as_unit_matrix(post)))
                    .cpu().numpy()
                    for post in score_posts
                ]
                cur_probes = ref_probes = grama_scores = None
            else:
                # These policies select from age/threshold state or replay counts.
                layer_scores = [np.full(width, np.nan) for width in model.hidden_dims]
                cur_probes = ref_probes = grama_scores = None

            result = EventResult(event_idx=self.event_idx, step=step, task_idx=task_idx)

            for layer_idx, scores in enumerate(layer_scores):
                dormant = np.flatnonzero(scores <= self.cfg.tau).astype(np.int64)
                method_scores = scores
                method_threshold = self.cfg.tau
                selection_metric = "sokar_activation"
                if self.cfg.kind in ("fuzzy", "fuzzy_trend", "fuzzy_v2", "fuzzy_budget"):
                    selected = self.learning_monitor.selected(layer_idx)
                    selection_metric = self.cfg.kind + "_learning_degree"
                    method_scores = self.learning_monitor.current_degrees(layer_idx)
                    method_threshold = float(self.cfg.learning_degree.get("degree_threshold", 0.2))
                elif self.cfg.kind in ("fuzzy_v2_yoked_random", "fuzzy_budget_yoked_random"):
                    k = self._yoked_schedule[int(step)][layer_idx]
                    selected = (np.sort(self._select_rng.choice(scores.size, size=k, replace=False))
                                .astype(np.int64)) if k else np.empty(0, dtype=np.int64)
                    selection_metric = self.cfg.kind.replace("_yoked_random", "_exact_yoked_random")
                    method_scores = scores
                    method_threshold = float("nan")
                elif self.cfg.kind == "regrama":
                    assert grama_scores is not None
                    method_scores = grama_scores[layer_idx]
                    selected = np.flatnonzero(method_scores <= self.cfg.tau).astype(
                        np.int64
                    )
                    selection_metric = "grama_gradient"
                elif self.cfg.kind in ("snr", "snr_recovery", "snr_fuzzy", "snr_fuzzy_recovery"):
                    selected = np.flatnonzero(self._snr_pending[layer_idx]).astype(
                        np.int64
                    )
                    method_scores = self._snr_ages[layer_idx].astype(np.float64)
                    method_threshold = float("nan")  # neuron-specific thresholds
                    selection_metric = "snr_inter_firing_age"
                elif self.cfg.kind == "snr_dose_yoked":
                    k = self._yoked_schedule[int(step)][layer_idx]
                    ages = self._snr_ages[layer_idx].astype(np.float64)
                    thresholds = self._snr_thresholds[layer_idx].astype(np.float64)
                    method_scores = ages / thresholds
                    if self.cfg.replay_selection == "redo":
                        method_scores = scores
                        order = np.argsort(scores, kind="stable")
                        selection_metric = "sokar_activation_dose_yoked"
                        if k:
                            result.selection_scores[layer_idx] = scores
                    elif self.cfg.replay_selection in ("snr", "snr_random_ties"):
                        if self._tie_rng is None:
                            order = np.argsort(-method_scores, kind="stable")
                        else:
                            tie_order = self._tie_rng.permutation(scores.size)
                            order = tie_order[np.argsort(-method_scores[tie_order], kind="stable")]
                            if k:
                                result.selection_scores[layer_idx] = method_scores
                        selection_metric = "snr_age_ratio_ra_dose_yoked"
                        if self._tie_rng is not None:
                            selection_metric = "snr_random_ties_dose_yoked"
                    else:
                        order = self._select_rng.permutation(scores.size)
                        selection_metric = "random_dose_yoked"
                        if self._tie_rng is not None:
                            tie_order = self._tie_rng.permutation(scores.size)
                            pool_size = max(k, (scores.size + 1) // 2)
                            ranked = tie_order[np.argsort(-method_scores[tie_order], kind="stable")]
                            eligible = np.zeros(scores.size, dtype=bool)
                            eligible[ranked[:pool_size]] = True
                            order = order[eligible[order]]
                            selection_metric = "inactive_random_dose_yoked"
                            if k:
                                result.selection_scores[layer_idx] = method_scores
                    selected = np.sort(order[:k]).astype(np.int64)
                    method_threshold = float("nan")
                else:
                    selected, dormant = select_recycle_indices(
                        self.cfg.kind, scores, self.cfg.tau, self._select_rng
                    )
                if cur_probes is None:
                    row = dict(run_id=self.run_id, event_idx=self.event_idx, step=step,
                               task_idx=task_idx, layer_idx=layer_idx, arm=self.cfg.kind,
                               k=int(selected.size), selection_metric=selection_metric)
                else:
                    comp = probes.composition(cur_probes[layer_idx], selected)
                    row = {
                        "run_id": self.run_id,
                        "event_idx": self.event_idx,
                        "step": step,
                        "task_idx": task_idx,
                        "arm": self.cfg.kind,
                        "layer_idx": layer_idx,
                        "tau": self.cfg.tau,
                        "k": comp.k,
                        "n_neurons": int(scores.size),
                        "n_dormant": int(dormant.size),
                        "score_batch_size": int(score_x.shape[0]),
                        "selection_metric": selection_metric,
                        "selection_threshold": method_threshold,
                        "mean_selection_score_selected": (
                            float(method_scores[selected].mean())
                            if selected.size else float("nan")
                        ),
                        # Mean Sokar score over the *dormant* set on the selection
                        # batch, for reference; the headline number is the mean
                        # score of the neurons actually recycled, below.
                        "mean_sokar_score_dormant_scorebatch": (
                            float(scores[dormant].mean()) if dormant.size else float("nan")
                        ),
                    }
                    if self.cfg.kind in ("snr", "snr_recovery", "snr_dose_yoked", "snr_fuzzy", "snr_fuzzy_recovery"):
                        thresholds = self._snr_thresholds[layer_idx]
                        if self.threshold_monitor is not None:
                            thresholds = self.threshold_monitor.decisions[layer_idx]["effective_threshold"]
                            row["selection_metric"] = "fuzzy_snr_inter_firing_age"
                        row.update(
                            {
                                "snr_eta": self.cfg.snr_eta,
                                "snr_mean_threshold_selected": (
                                    float(thresholds[selected].mean())
                                    if selected.size else float("nan")
                                ),
                                "snr_min_threshold_layer": int(thresholds.min()),
                                "snr_max_threshold_layer": int(thresholds.max()),
                                "recovery_boost": float(self.cfg.recovery_boost),
                                "recovery_steps": int(self.cfg.recovery_steps),
                            }
                        )
                    row.update(comp.as_dict())
                    if ref_probes is not None:
                        row.update(
                            probes.composition(ref_probes[layer_idx], selected).as_dict("_ref")
                        )
                result.rows.append(row)

                # 3. Apply.
                recycle_neurons(
                    model,
                    layer_idx,
                    selected,
                    weight_generator=self._weight_gen,
                    optimizer=optimizer,
                    reset_optimizer_state=self.cfg.reset_optimizer_state,
                )
                if self.cfg.kind in ("snr", "snr_recovery", "snr_dose_yoked", "snr_fuzzy", "snr_fuzzy_recovery") and selected.size:
                    ages = self._snr_ages[layer_idx]
                    mask = np.zeros(ages.size, dtype=bool)
                    mask[selected] = True
                    # A reset terminates the current (right-censored) interval,
                    # exactly as in the released implementation.
                    self._snr_add_intervals(layer_idx, ages, mask)
                    ages[selected] = 0
                    self._snr_pending[layer_idx][selected] = False
                    self.mark_recovery(layer_idx, selected, step)
                    if self.threshold_monitor is not None:
                        self.threshold_monitor.reset(layer_idx, selected)
                result.recycled[layer_idx] = selected

            if self.cfg.zero_outgoing_after_event:
                # Two-phase reset: keep every selected unit's outgoing weights
                # zero, including intersections with a reset in the next layer.
                for layer_idx, selected in result.recycled.items():
                    idx_t = torch.as_tensor(selected, dtype=torch.long,
                                            device=model.incoming_linear(layer_idx).weight.device)
                    spatial = getattr(model, "outgoing_spatial", lambda _: 1)(layer_idx)
                    outgoing = model.outgoing_linear(layer_idx)
                    _zero_outgoing(outgoing, idx_t, spatial)
                    if self.cfg.reset_optimizer_state:
                        _reset_optimizer_slice(optimizer, outgoing.weight, idx_t, 1, spatial)
            if self.learning_monitor is not None:
                for layer_idx, selected in result.recycled.items():
                    self.learning_monitor.after_reset(layer_idx, selected, step, model)

            self.event_idx += 1
            return result
        finally:
            if was_training:
                model.train()

    # -- checkpointing --------------------------------------------------------

    def state_dict(self) -> dict:
        state = {
            "event_idx": self.event_idx,
            "weight_gen": self._weight_gen.get_state(),
            "select_rng": self._select_rng.bit_generator.state,
        }
        if self._tie_rng is not None:
            state["tie_rng"] = self._tie_rng.bit_generator.state
        if self.cfg.kind in ("snr", "snr_recovery", "snr_dose_yoked", "snr_fuzzy", "snr_fuzzy_recovery"):
            state["snr"] = {
                "ages": self._snr_ages,
                "thresholds": self._snr_thresholds,
                "hist": self._snr_hist,
                "pending": self._snr_pending,
                "recovery_until": self._recovery_until,
            }
        if self.learning_monitor is not None:
            state["learning_degree"] = self.learning_monitor.state_dict()
        if self.threshold_monitor is not None:
            state["fuzzy_threshold"] = self.threshold_monitor.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        self.event_idx = int(state["event_idx"])
        self._weight_gen.set_state(state["weight_gen"])
        self._select_rng.bit_generator.state = state["select_rng"]
        if self._tie_rng is not None:
            self._tie_rng.bit_generator.state = state["tie_rng"]
        if self.learning_monitor is not None:
            if "learning_degree" not in state:
                raise RuntimeError("fuzzy checkpoint is missing its monitoring state")
            self.learning_monitor.load_state_dict(state["learning_degree"])
        snr = state.get("snr")
        if snr is not None:
            self._snr_ages = [np.asarray(x, dtype=np.int64) for x in snr["ages"]]
            self._snr_thresholds = [
                np.asarray(x, dtype=np.int64) for x in snr["thresholds"]
            ]
            self._snr_hist = [
                {int(age): np.asarray(v, dtype=np.int64) for age, v in h.items()}
                for h in snr["hist"]
            ]
            self._snr_pending = [
                np.asarray(x, dtype=bool) for x in snr["pending"]
            ]
            self._recovery_until = [
                np.asarray(x, dtype=np.int64) for x in snr.get(
                    "recovery_until", [np.full(x.size, -1, dtype=np.int64)
                                       for x in self._snr_ages]
                )
            ]
        if self.threshold_monitor is not None:
            if snr is None or "fuzzy_threshold" not in state:
                raise RuntimeError("fuzzy SNR checkpoint is missing its threshold state")
            self.threshold_monitor.load_state_dict(state["fuzzy_threshold"],
                                                  [len(a) for a in self._snr_ages])


# ---------------------------------------------------------------------------
# L2
# ---------------------------------------------------------------------------


def l2_penalty(model, include_bias: bool = True) -> torch.Tensor:
    """0.5 * sum(theta^2) over the model's parameters.

    Added to the loss as ``lambda * l2_penalty(model)``, whose gradient is
    ``lambda * theta`` -- identical to passing ``weight_decay=lambda`` to SGD,
    but written out so it is visible in the loss and cannot be confused with
    AdamW's *decoupled* decay. That distinction matters for the C5 AdamW arm
    (protocol §B.3).
    """
    total = None
    for name, p in model.named_parameters():
        if not include_bias and name.endswith("bias"):
            continue
        s = p.pow(2).sum()
        total = s if total is None else total + s
    if total is None:
        raise ValueError("model has no parameters")
    return 0.5 * total


# ---------------------------------------------------------------------------
# Shrink and perturb
# ---------------------------------------------------------------------------


@dataclass
class ShrinkPerturbConfig:
    """Ash & Adams 2020, applied continually (Dohare et al. Fig. 4b arm).

    ``theta <- shrink * theta + perturb * nu``, ``nu`` drawn from the layer's
    original initialisation distribution.
    """

    enabled: bool = False
    shrink: float = 0.5
    perturb: float = 0.01
    every_tasks: int = 1  # applied at task boundaries

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ShrinkPerturbConfig":
        d = dict(d or {})
        return cls(
            enabled=bool(d.get("enabled", False)),
            shrink=float(d.get("shrink", 0.5)),
            perturb=float(d.get("perturb", 0.01)),
            every_tasks=int(d.get("every_tasks", 1)),
        )

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "shrink": self.shrink,
            "perturb": self.perturb,
            "every_tasks": self.every_tasks,
        }


@torch.no_grad()
def shrink_and_perturb(
    model, shrink: float, perturb: float, generator: Optional[torch.Generator] = None
) -> None:
    """Apply shrink-and-perturb to every Linear in the model, in place.

    Biases are shrunk but not perturbed: the bias initialisation distribution is
    the constant 0, so "perturb with noise from the init distribution" adds
    nothing for them.
    """
    for lin, spec in zip(model.linears, model.init_specs):
        noise = spec.sample(tuple(lin.weight.shape), generator).to(
            device=lin.weight.device, dtype=lin.weight.dtype
        )
        lin.weight.mul_(shrink).add_(noise, alpha=perturb)
        if lin.bias is not None:
            lin.bias.mul_(shrink)
