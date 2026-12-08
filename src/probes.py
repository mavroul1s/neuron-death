"""All metric definitions for the neuron-death study.

CLAUDE.md §4: **every metric lives in this file and nowhere else.** If a metric
is computed inline in ``train.py`` or re-derived in ``src/analysis/`` it will
drift from the version used here, and the C2 comparison (which is entirely about
definitions disagreeing) becomes meaningless.

Design rules followed throughout:

* Statistics that feed a threshold are accumulated in ``float64``. The smallest
  ``dead_absolute`` threshold is 1e-6, which is within a factor of ~10 of the
  float32 accumulation error of a 2048-term sum of activations, so a float32
  mean would make that threshold partly an artefact of summation order.
* ``dead_exact`` uses an exact ``!= 0`` comparison on the raw activations. No
  tolerance (CLAUDE.md §5.1, Dohare et al. 2024).
* Nothing here mutates the model, and every entry point runs under
  ``torch.no_grad()`` with the model in ``eval()`` mode (set by the caller).

Model contract (duck-typed, to keep this module independent of ``models.py``):
a probed model must expose

    forward_with_activations(x) -> (logits, pre_activations, post_activations)
    activation_extremes -> tuple[float, ...] | None

where ``pre_activations[i]`` is the input to the nonlinearity of hidden layer
``i`` (i.e. after any normalisation layer) and ``post_activations[i]`` is its
output (before dropout).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Protocol defaults (protocol_weeks_1_2_v2.md §A.3, CLAUDE.md §5)
# ---------------------------------------------------------------------------

#: Sokar et al. 2023 dormancy thresholds. tau=0 is "exactly dead by the Sokar
#: score"; tau=0.1 is the value Sokar et al. report as best.
DEFAULT_TAUS: Tuple[float, ...] = (0.0, 0.01, 0.025, 0.05, 0.1, 0.25)

#: Our fixed absolute thresholds. These are the control that exposes the
#: layer-mean normalisation blind spot in `dormant_tau` (C2).
DEFAULT_ABS_THRESHOLDS: Tuple[float, ...] = (1e-6, 1e-4, 1e-2)

#: Saturation tolerance for bounded activations (Rakitianskaia & Engelbrecht
#: 2015). Not pinned by the protocol; recorded in every run config so it is
#: never an implicit constant.
DEFAULT_SATURATION_EPS: float = 1e-3

#: Probe batch size. CLAUDE.md §5 says 2048; Dohare et al. use 2000. We use
#: 2048 per CLAUDE.md and log the number actually used with every run.
PROBE_BATCH_SIZE: int = 2048

#: "gradient norm averaged over the last 100 steps of the task" (CLAUDE.md §5.3).
GRAD_WINDOW: int = 100


# ---------------------------------------------------------------------------
# Column-name helpers
#
# Parameterised metrics (dormant_tau[tau], dead_absolute[a]) become flat parquet
# columns. The mapping lives here so `src/analysis/` can regenerate the exact
# names instead of hard-coding them.
# ---------------------------------------------------------------------------


def tau_key(tau: float) -> str:
    """0.025 -> '0p025', 0.0 -> '0', 0.1 -> '0p1'."""
    return f"{tau:g}".replace(".", "p").replace("-", "m")


def abs_key(a: float) -> str:
    """1e-6 -> '1em06', 1e-2 -> '1em02'."""
    return f"{a:.0e}".replace("-", "m").replace("+", "p")


def dormant_col(tau: float) -> str:
    return f"dormant_frac_tau_{tau_key(tau)}"


def dead_abs_col(a: float) -> str:
    return f"dead_abs_frac_{abs_key(a)}"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeConfig:
    """Everything that parameterises a measurement. Serialised into run configs."""

    taus: Tuple[float, ...] = DEFAULT_TAUS
    abs_thresholds: Tuple[float, ...] = DEFAULT_ABS_THRESHOLDS
    saturation_eps: float = DEFAULT_SATURATION_EPS
    n_probe: int = PROBE_BATCH_SIZE
    grad_window: int = GRAD_WINDOW

    #: Intra-task probing (CLAUDE.md §5.6). Steps between probes *within* a
    #: task; None disables it and costs nothing.
    #:
    #: The boundary log fires once per task, which cannot see what C5 is about:
    #: Adam is hypothesised to kill units in the first few hundred steps after a
    #: task switch, when m-hat has updated aggressively but v-hat has not.
    #: Sampling once per task is a photograph a day of a lightning strike.
    #:
    #: Like the boundary log, this is NOT recoverable retrospectively -- it must
    #: be switched on before the C5 arm runs, not after.
    intra_task_probe_every: Optional[int] = None
    #: Also probe the reference batch at intra-task points. Doubles the probe
    #: cost; worth it because the reference/current gap turned out to be a
    #: finding in its own right (last-hidden-layer death is distribution-relative).
    intra_task_probe_reference: bool = True

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ProbeConfig":
        d = dict(d or {})
        every = d.get("intra_task_probe_every")
        return cls(
            taus=tuple(float(t) for t in d.get("taus", DEFAULT_TAUS)),
            abs_thresholds=tuple(
                float(a) for a in d.get("abs_thresholds", DEFAULT_ABS_THRESHOLDS)
            ),
            saturation_eps=float(d.get("saturation_eps", DEFAULT_SATURATION_EPS)),
            n_probe=int(d.get("n_probe", PROBE_BATCH_SIZE)),
            grad_window=int(d.get("grad_window", GRAD_WINDOW)),
            intra_task_probe_every=None if every in (None, 0) else int(every),
            intra_task_probe_reference=bool(d.get("intra_task_probe_reference", True)),
        )

    def to_dict(self) -> dict:
        return {
            "taus": list(self.taus),
            "abs_thresholds": list(self.abs_thresholds),
            "saturation_eps": self.saturation_eps,
            "n_probe": self.n_probe,
            "grad_window": self.grad_window,
            "intra_task_probe_every": self.intra_task_probe_every,
            "intra_task_probe_reference": self.intra_task_probe_reference,
        }


# ---------------------------------------------------------------------------
# Primitive metrics -- each one is the single definition used everywhere
# ---------------------------------------------------------------------------


def _f64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(torch.float64)


def as_unit_matrix(h: torch.Tensor) -> torch.Tensor:
    """Fold an activation tensor to (rows, units), where a unit is one neuron.

    * ``(N, U)`` -- a fully-connected layer -- is returned unchanged.
    * ``(N, C, H, W)`` -- a conv layer -- becomes ``(N*H*W, C)``.

    In a conv layer the unit is the **channel** and its activation is a feature
    map, so "dead" must mean zero across all inputs *and* all spatial positions
    (CLAUDE.md §5.5). Folding the spatial axes into the row axis makes every
    metric in this module operate on channels with no second implementation.

    That is the point, not an optimisation: a separate conv code path would be a
    second place for each of the four death definitions to drift, and C2 is
    entirely an argument about definitions. Sokar et al. specify the spatial
    mean for conv layers, and the layer-mean normalisation in `sokar_scores`
    then divides by the mean over channels (H^l = C), which is what they ask for.
    """
    h = h.detach()
    if h.dim() == 2:
        return h
    if h.dim() == 4:
        # (N, C, H, W) -> (N, H, W, C) -> (N*H*W, C). The permute is what makes
        # the channel the column; reshaping without it would interleave units.
        return h.permute(0, 2, 3, 1).reshape(-1, h.shape[1])
    raise ValueError(
        f"expected (N, U) or (N, C, H, W) activations, got {tuple(h.shape)}"
    )


def mean_abs_activation(post: torch.Tensor) -> torch.Tensor:
    """E_x |h_i(x)| per neuron. Shape (N, H) -> (H,), float64.

    The abs() is exact in float32; only the sum is promoted, which is the part
    that matters for the 1e-6 threshold.
    """
    return _f64(post).abs().mean(dim=0)


def active_mask(post: torch.Tensor) -> torch.Tensor:
    """(N, H) bool: h_i(x) != 0, exactly. No tolerance."""
    return post.detach() != 0


def frac_inputs_active(post: torch.Tensor) -> torch.Tensor:
    """Fraction of probe inputs on which the neuron emits a non-zero value.

    This is the exact complement of `dead_exact`, by construction:
    ``dead_exact_mask(h) == (frac_inputs_active(h) == 0)``. The recycled-set
    composition table (CLAUDE.md §6) relies on that identity -- it splits every
    recycled neuron into "genuinely dead" and "alive but quiet" with no gap.

    For unbounded-below activations (tanh, sigmoid) an exact zero essentially
    never occurs, so this is ~1.0 everywhere. That is correct and expected:
    `dead_exact` is a ReLU-family notion (Dohare et al. 2024).
    """
    return active_mask(post).to(torch.float64).mean(dim=0)


def dead_exact_mask(post: torch.Tensor) -> torch.Tensor:
    """`dead_exact` (Dohare et al. 2024): h(x) == 0 for ALL probe inputs.

    Exact comparison to zero -- do NOT introduce a tolerance (CLAUDE.md §5.1).
    """
    return ~active_mask(post).any(dim=0)


def sokar_scores(mean_abs: torch.Tensor) -> torch.Tensor:
    """Sokar et al. 2023 dormancy score.

        s_i^l = E_x|h_i^l(x)| / ( (1/H^l) * sum_k E_x|h_k^l(x)| )

    Note the LAYER-MEAN normalisation: this is a *relative* measure and is
    invariant to any uniform rescaling of the whole layer. That invariance is
    the blind spot C2 exists to demonstrate -- do not "fix" it (CLAUDE.md §5.1).

    Degenerate case: if every neuron in the layer has E|h| == 0 the ratio is
    0/0. We define the score as 0, which makes every neuron tau-dormant for
    every tau >= 0 -- the semantically correct answer for a wholly dead layer.
    """
    layer_mean = mean_abs.mean()
    if float(layer_mean) <= 0.0:
        return torch.zeros_like(mean_abs)
    return mean_abs / layer_mean


def dormant_mask(scores: torch.Tensor, tau: float) -> torch.Tensor:
    """tau-dormant iff s_i^l <= tau (Sokar et al. 2023). Inclusive."""
    return scores <= tau


def dead_absolute_mask(mean_abs: torch.Tensor, a: float) -> torch.Tensor:
    """`dead_absolute[a]` (ours): E_x|h(x)| < a for a FIXED threshold a.

    Strict inequality, per CLAUDE.md §5.1. No layer normalisation -- that
    absence is the whole point.
    """
    return mean_abs < a


def saturated_mask(
    post: torch.Tensor,
    extremes: Optional[Sequence[float]],
    eps: float = DEFAULT_SATURATION_EPS,
) -> Optional[torch.Tensor]:
    """`saturated` (Rakitianskaia & Engelbrecht 2015), bounded activations only.

    A neuron is saturated if, for *every* probe input, its output lies within
    eps of one of the activation's extreme values (tanh: -1/+1, sigmoid: 0/1).

    Returns ``None`` for unbounded activations -- never 0, so that "not
    applicable" is never silently read as "none saturated" (CLAUDE.md §5.1).
    """
    if extremes is None:
        return None
    h = post.detach()
    dist = torch.stack([(h - float(e)).abs() for e in extremes], dim=0).amin(dim=0)
    return (dist < eps).all(dim=0)


def effective_rank(post: torch.Tensor) -> float:
    """Entropy-based effective rank, Roy & Vetterli (2007), as used by Dohare
    et al. 2024 -- NOT the srank_delta of Kumar et al. 2021 (CLAUDE.md §5.2).

        p_k = sigma_k / ||sigma||_1
        erank = exp( -sum_k p_k log p_k )      with 0 log 0 := 0

    Computed on the raw (un-centred) activation matrix, matching Dohare et al.
    SVD is done in float64: the singular-value tail is what the entropy is most
    sensitive to, and float32 truncates it.
    """
    m = _f64(post)
    sv = torch.linalg.svdvals(m)
    total = sv.sum()
    if float(total) <= 0.0:
        # Wholly dead layer: no directions of variation at all.
        return 0.0
    p = sv / total
    zero = torch.zeros((), dtype=p.dtype, device=p.device)
    plogp = torch.where(p > 0, p * torch.log(p), zero)
    return float(torch.exp(-plogp.sum()))


def sign_entropy_per_neuron(pre: torch.Tensor) -> torch.Tensor:
    """Binary entropy of the pre-activation sign, per neuron, in BITS.

    Lewandowski et al. 2024. Let q_i = P_x(z_i(x) > 0); the neuron's sign
    entropy is H(q_i) = -q log2 q - (1-q) log2 (1-q), so 0 means the neuron
    always has the same sign and 1 means it flips half the time.

    Base 2 is our choice (the protocol does not pin it) so the value is
    normalised to [0, 1]; recorded here so analysis code does not have to guess.
    Exactly-zero pre-activations count as non-positive.
    """
    q = (pre.detach() > 0).to(torch.float64).mean(dim=0)
    zero = torch.zeros((), dtype=q.dtype, device=q.device)
    t1 = torch.where(q > 0, q * torch.log2(q), zero)
    t2 = torch.where(q < 1, (1.0 - q) * torch.log2(1.0 - q), zero)
    return -(t1 + t2)


def sign_entropy(pre: torch.Tensor) -> float:
    """Layer-average sign entropy of pre-activations (CLAUDE.md §5.3)."""
    return float(sign_entropy_per_neuron(pre).mean())


def weight_stats(tensors: Iterable[torch.Tensor]) -> Tuple[float, float]:
    """(||theta||_2, mean |w|) over the given tensors, accumulated in float64.

    Dohare et al. report mean absolute weight; CLAUDE.md §5.3 asks for both.
    """
    sq = 0.0
    abs_sum = 0.0
    n = 0
    for t in tensors:
        x = _f64(t)
        sq += float(x.pow(2).sum())
        abs_sum += float(x.abs().sum())
        n += x.numel()
    l2 = float(np.sqrt(sq))
    mean_abs = float(abs_sum / n) if n else float("nan")
    return l2, mean_abs


def out_units(module) -> int:
    """How many units a weight-bearing module produces.

    ``out_features`` for nn.Linear, ``out_channels`` for nn.Conv2d -- the conv
    unit being the channel (CLAUDE.md §5.5).
    """
    for attr in ("out_features", "out_channels"):
        if hasattr(module, attr):
            return int(getattr(module, attr))
    raise TypeError(f"{type(module).__name__} exposes no output-unit count")


def neuron_weight_norms(
    w_in: torch.Tensor, w_out: torch.Tensor, spatial: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-unit incoming and outgoing weight norms for one hidden layer.

    Handles all three shapes the two architectures produce, because the unit
    axis moves around and a wrong reduction here silently mislabels every
    per-neuron weight column in the C4 dataset rather than raising:

    ``w_in``  (U, ...)                 -- Linear (U, fan_in) or Conv2d
                                          (C, C_in, kH, kW). Reduce everything
                                          after the unit axis.
    ``w_out`` (n_next, U)              -- next layer is Linear.
              (C_next, U, kH, kW)      -- next layer is Conv2d; the unit is
                                          axis 1, not axis 0.
              (n_next, U * spatial)    -- next layer is Linear *after a
                                          flatten*, so each unit owns `spatial`
                                          contiguous columns. Pass
                                          ``spatial = H*W`` for this case.
    """
    w_in_norm = _f64(w_in).flatten(1).pow(2).sum(dim=1).sqrt()

    wo = _f64(w_out)
    if spatial > 1:
        # conv -> flatten -> Linear. Channel-major, matching `.reshape(N, -1)`
        # on (N, C, H, W); see interventions.flattened_channel_columns.
        wo = wo.reshape(wo.shape[0], -1, spatial)
        w_out_norm = wo.pow(2).sum(dim=(0, 2)).sqrt()
    else:
        # Bring the unit axis to the front, then reduce everything else.
        w_out_norm = wo.transpose(0, 1).flatten(1).pow(2).sum(dim=1).sqrt()

    return w_in_norm.cpu().numpy(), w_out_norm.cpu().numpy()


# ---------------------------------------------------------------------------
# Learning-degree primitives (prospective method pilot, September 2026).
# These are new metrics, not replacements for any published death definition.
# ---------------------------------------------------------------------------

@torch.no_grad()
def learning_degree_features(
    post: torch.Tensor,
    incoming_weight_gradient: torch.Tensor,
    *,
    gradient_quantile: float = 0.75,
    saliency_quantile: float = 0.75,
) -> Dict[str, np.ndarray]:
    """Three per-neuron training signals, without a layer mean.

    The pilot supports unnormalised ReLU MLPs only. ``post.grad`` must have
    been retained before backward of a batch-MEAN loss. Multiplying it by N
    removes the batch reduction factor (including a short final batch).

    * activity: fraction of examples with h>0 (bounded, so activation magnitude
      outliers cannot dominate this measurement);
    * gradient: Q75 of |dL/dW_i| over incoming weights;
    * saliency: Q75 of |h_i * N*dL/dh_i| among examples where h_i>0.

    The last signal is a first-order loss-sensitivity proxy, NOT an exact
    counterfactual contribution to loss. Conditioning on firing preserves a
    rare but useful unit which an unconditional batch quantile would erase.
    With only one firing example it necessarily has no outlier robustness;
    persistence in the controller addresses transient observations.

    Computation is detached CPU float64. It changes neither gradients nor RNG
    and is intentionally independent of probe/evaluation examples and labels.
    """
    if post.ndim != 2 or incoming_weight_gradient.ndim != 2:
        raise ValueError("learning-degree pilot requires fully connected activations")
    if post.grad is None:
        raise RuntimeError("learning-degree requires post.retain_grad() before backward")
    if post.shape[0] == 0 or post.shape[1] != incoming_weight_gradient.shape[0]:
        raise ValueError("learning-degree activation/gradient dimensions disagree")
    for q in (gradient_quantile, saliency_quantile):
        if not 0 < q < 1:
            raise ValueError("learning-degree quantiles must lie strictly between 0 and 1")
    h = post.detach().to(device="cpu", dtype=torch.float64).numpy()
    dh = post.grad.detach().to(device="cpu", dtype=torch.float64).numpy()
    gw = incoming_weight_gradient.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not all(np.isfinite(v).all() for v in (h, dh, gw)):
        raise FloatingPointError("non-finite learning-degree activation or gradient")
    if (h < 0).any():
        raise ValueError("learning-degree pilot requires nonnegative ReLU activations")
    active = h > 0
    activity = np.count_nonzero(active, axis=0) / float(h.shape[0])
    gradient = np.quantile(np.abs(gw), gradient_quantile, axis=1)
    sensitivity = np.abs(h * (dh * h.shape[0]))
    if not np.isfinite(sensitivity).all():
        raise FloatingPointError("overflow in learning-degree loss-sensitivity proxy")
    # Quantile only on live columns avoids an all-NaN quantile for dead units.
    live = active.any(axis=0)
    saliency = np.zeros(h.shape[1], dtype=np.float64)
    if live.any():
        samples = np.where(active[:, live], sensitivity[:, live], np.nan)
        saliency[live] = np.nanquantile(samples, saliency_quantile, axis=0)
    return {"activity": activity, "gradient": gradient, "saliency": saliency}


@torch.no_grad()
def temporal_learning_features(
    post: torch.Tensor,
    current_weight: torch.Tensor,
    previous_weight: torch.Tensor,
    *,
    saliency_quantile: float = 0.75,
) -> Dict[str, np.ndarray]:
    """Causal signals for the temporal fuzzy V2 controller.

    ``update_ratio`` is the *realised* incoming-weight movement since the last
    monitoring point, ``||W_t-W_{t-1}|| / ||W_{t-1}||``.  Unlike an
    instantaneous gradient, it includes momentum and the actual optimiser
    step.  Activity and conditional loss saliency are measured on the current
    training mini-batch; no evaluation data or future observation is used.
    """
    if post.ndim != 2 or current_weight.ndim != 2 or previous_weight.ndim != 2:
        raise ValueError("temporal fuzzy V2 requires fully connected layers")
    if post.grad is None:
        raise RuntimeError("temporal fuzzy V2 requires post.retain_grad() before backward")
    if current_weight.shape != previous_weight.shape or post.shape[1] != current_weight.shape[0]:
        raise ValueError("temporal fuzzy activation/weight dimensions disagree")
    if not 0 < saliency_quantile < 1:
        raise ValueError("saliency_quantile must lie strictly between 0 and 1")

    h = post.detach().to(device="cpu", dtype=torch.float64).numpy()
    dh = post.grad.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(h).all() or not np.isfinite(dh).all() or (h < 0).any():
        raise FloatingPointError("invalid temporal fuzzy activation or derivative")
    active = h > 0
    activity = np.count_nonzero(active, axis=0) / float(h.shape[0])
    sensitivity = np.abs(h * (dh * h.shape[0]))
    live = active.any(axis=0)
    saliency = np.zeros(h.shape[1], dtype=np.float64)
    if live.any():
        samples = np.where(active[:, live], sensitivity[:, live], np.nan)
        saliency[live] = np.nanquantile(samples, saliency_quantile, axis=0)

    current = current_weight.detach()
    previous = previous_weight.detach().to(device=current.device, dtype=current.dtype)
    delta = torch.linalg.vector_norm((current - previous).flatten(1), dim=1)
    base = torch.linalg.vector_norm(previous.flatten(1), dim=1)
    update_ratio = torch.where(base > 0, delta / base, (delta > 0).to(delta.dtype))
    update_ratio = update_ratio.to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(update_ratio).all():
        raise FloatingPointError("non-finite temporal fuzzy weight-update ratio")
    return {"activity": activity, "update_ratio": update_ratio, "saliency": saliency}


@torch.no_grad()
def incoming_gradient_magnitudes(model) -> list:
    """Per-unit mean |incoming weight gradient|, BEFORE recovery amplification.

    This is the magnitude of the batch-averaged loss gradient, not the mean
    magnitude of per-example gradients (which can differ through cancellation).
    Bias is excluded. No layer-relative normalization is used here.
    """
    result = []
    for li in range(model.n_hidden):
        grad = model.incoming_linear(li).weight.grad
        if grad is None:
            raise RuntimeError("fuzzy SNR requires incoming gradients after backward")
        magnitude = grad.detach().to(torch.float64).flatten(1).abs().mean(dim=1)
        values = magnitude.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("non-finite fuzzy SNR incoming gradient")
        result.append(values)
    return result


def fuzzy_snr_thresholds(ages, base, short, long, ready, *, gain=0.5,
                         min_age=100, max_age=20000, mode="fuzzy",
                         constant_multiplier=1.0) -> dict:
    """Proposed zero-order Sugeno controller; not a death probability.

    Sugeno weighted-singleton inference follows the formulation documented at
    https://www.mathworks.com/help/fuzzy/types-of-fuzzy-inference-systems.html.
    The inputs, membership knots and four consequents below are OUR hypothesis,
    not a published SNR rule. SNR's base percentile history remains independent.
    """
    ages, base, short, long = [np.asarray(x, dtype=np.float64)
                              for x in (ages, base, short, long)]
    ready = np.asarray(ready, dtype=bool)
    if ages.ndim != 1 or any(x.shape != ages.shape for x in (base, short, long, ready)):
        raise ValueError("fuzzy SNR feature shapes must be equal vectors")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (ages, base, short, long)):
        raise ValueError("fuzzy SNR features must be finite and nonnegative")
    if (base <= 0).any() or not 0 < min_age <= max_age:
        raise ValueError("fuzzy SNR thresholds must be positive")
    if not np.isfinite(gain) or not 0 <= gain <= 1:
        raise ValueError("fuzzy SNR gain must be in [0,1]")
    if mode not in ("fuzzy", "crisp", "constant", "fuzzy_early", "age_only_early", "fuzzy_gradient_zero"):
        raise ValueError("unknown fuzzy SNR inference mode")
    if not np.isfinite(constant_multiplier) or not 0.5 <= constant_multiplier <= 1.5:
        raise ValueError("invalid constant threshold multiplier")
    age_ratio = ages / base  # examples / examples, never optimizer steps
    # 0/0 means measured zero gradient history; missing observations use ready.
    gradient_ratio = np.divide(short, long, out=np.zeros_like(short), where=long > 0)
    overdue = np.clip(age_ratio - 0.5, 0, 1)  # shoulder knots 0.5 and 1.5
    breakpoint = 0.0 if mode == "fuzzy_gradient_zero" else 0.1
    learning = np.clip((gradient_ratio - breakpoint) / (1.0 - breakpoint), 0, 1)
    if mode == "age_only_early":
        # V7 ablation: keep age memberships but remove gradient protection.
        learning = np.zeros_like(learning)
    if mode == "crisp":
        overdue = (overdue >= 0.5).astype(float)
        learning = (learning >= 0.5).astype(float)
    # Complete 2x2 rule base, product AND, weights sum to one everywhere.
    weights = np.stack(((1-overdue)*(1-learning), overdue*(1-learning),
                        (1-overdue)*learning, overdue*learning), axis=1)
    # V7 changes only the learning consequents: retain baseline patience rather
    # than extending it. This is a prospective hypothesis motivated by V6,
    # not a change to the historical controller or its archived results.
    consequents = ([1.0, 0.5, 1.0, 1.0] if mode in ("fuzzy_early", "age_only_early", "fuzzy_gradient_zero")
                   else [1.0, 0.5, 1.5, 1.5])
    raw_multiplier = weights @ np.array(consequents)
    if mode == "constant":
        raw_multiplier = np.full_like(base, constant_multiplier)
    multiplier = 1 + gain * (raw_multiplier - 1)
    multiplier = np.where(ready, multiplier, 1.0)
    effective = np.clip(np.ceil(base * multiplier), min_age, max_age).astype(np.int64)
    return dict(age_ratio=age_ratio, gradient_ratio=gradient_ratio,
                overdue_membership=overdue, learning_membership=learning,
                multiplier=multiplier, effective_threshold=effective,
                ready=ready, selected=ages >= effective,
                base_selected=ages >= base, rule_weights=weights,
                short_gradient=short.copy(), long_gradient=long.copy())


def fuzzy_threshold_rows(run_id, task_idx, step, ages, thresholds, monitor):
    """Every selected unit plus periodic complete-layer snapshots, pre-reset."""
    rows = []
    snapshot = step % monitor.cfg.log_every == 0
    for li, (age, base, d) in enumerate(zip(ages, thresholds, monitor.decisions)):
        indices = np.arange(len(age)) if snapshot else np.flatnonzero(d["selected"])
        for i in indices:
            row = dict(run_id=run_id, task_idx=int(task_idx), step=int(step),
                       layer_idx=li, neuron_idx=int(i), snapshot=bool(snapshot),
                       age_examples=int(age[i]), base_threshold=int(base[i]))
            for key in ("age_ratio", "gradient_ratio", "overdue_membership",
                        "learning_membership", "multiplier", "short_gradient", "long_gradient"):
                row[key] = float(d[key][i])
            for key in ("ready", "selected", "base_selected"):
                row[key] = bool(d[key][i])
            row["effective_threshold"] = int(d["effective_threshold"][i])
            for rule in range(4):
                row[f"rule_{rule}_weight"] = float(d["rule_weights"][i, rule])
            rows.append(row)
    return rows


def fuzzy_topsis_degree(
    activity_ema: np.ndarray,
    update_ema: np.ndarray,
    saliency_ema: np.ndarray,
    update_reference: float,
    saliency_reference: float,
    *,
    activity_full: float = 0.1,
    update_full_ratio: float = 0.1,
    saliency_full_ratio: float = 0.1,
) -> Dict[str, np.ndarray]:
    """Temporal fuzzy degree with a TOPSIS-like process-health score.

    Activity and realised update form a two-dimensional distance to the ideal
    sleeping/alive states.  Conditional loss saliency is an importance guard:
    a rare but useful neuron is not recycled merely because its firing process
    is weak.  Fixed warm-up references avoid layer-mean sensitivity to outliers.
    """
    activity = np.asarray(activity_ema, dtype=np.float64)
    update = np.asarray(update_ema, dtype=np.float64)
    saliency = np.asarray(saliency_ema, dtype=np.float64)
    if activity.shape != update.shape or activity.shape != saliency.shape:
        raise ValueError("temporal fuzzy feature shapes disagree")
    if (not np.isfinite(activity).all() or not np.isfinite(update).all()
            or not np.isfinite(saliency).all() or (activity < 0).any()
            or (activity > 1).any() or (update < 0).any() or (saliency < 0).any()):
        raise ValueError("invalid temporal fuzzy feature values")
    if min(activity_full, update_full_ratio, saliency_full_ratio) <= 0:
        raise ValueError("temporal fuzzy health scales must be positive")

    activity_health = np.clip(activity / activity_full, 0.0, 1.0)
    update_scale = float(update_reference) * update_full_ratio
    saliency_scale = float(saliency_reference) * saliency_full_ratio
    update_health = (np.clip(update / update_scale, 0.0, 1.0)
                     if update_scale > 0 else np.zeros_like(update))
    saliency_health = (np.clip(saliency / saliency_scale, 0.0, 1.0)
                       if saliency_scale > 0 else np.zeros_like(saliency))
    distance_alive = np.sqrt(
        0.5 * (1.0 - activity_health) ** 2 + 0.5 * (1.0 - update_health) ** 2
    )
    distance_sleep = np.sqrt(
        0.5 * activity_health ** 2 + 0.5 * update_health ** 2
    )
    denom = distance_alive + distance_sleep
    process_health = np.divide(
        distance_sleep, denom, out=np.zeros_like(denom), where=denom > 0
    )
    degree = np.maximum(process_health, saliency_health)
    return {
        "activity_health": activity_health,
        "update_health": update_health,
        "saliency_health": saliency_health,
        "process_health": process_health,
        "degree": degree,
    }


def learning_degree_reference(values: np.ndarray, quantile: float = 0.75) -> float:
    """Layer quantile of strictly-positive feature values; 0 if none exist.

    Excluding zeros prevents a mostly dead layer from setting its scale to
    zero. The controller takes the median of these warmup references and then
    freezes them, so later uniform layer shrinkage is not normalised away.
    """
    values = np.asarray(values, dtype=np.float64)
    if not 0 < quantile < 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("invalid values or quantile for learning-degree reference")
    positive = values[values > 0]
    return float(np.quantile(positive, quantile)) if positive.size else 0.0


def fuzzy_learning_degree(
    features: Dict[str, np.ndarray],
    gradient_reference: float,
    saliency_reference: float,
    *,
    activity_full: float = 0.1,
    gradient_full_ratio: float = 0.1,
    saliency_full_ratio: float = 0.1,
) -> Dict[str, np.ndarray]:
    """Transparent fuzzy AND=min, OR=max; all memberships lie in [0,1].

    Rules: retain a consequential neuron OR a neuron both active and learning.
    Consequently degree=max(saliency_health,min(activity_health,gradient_health)).
    This is a proposed fuzzy decision score, not a calibrated probability.
    If a warmup reference is zero, positive evidence maps to health=1, zero
    evidence to 0; no arbitrary dimensional epsilon changes the decision.
    """
    def membership(raw, scale):
        raw = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("fuzzy memberships require finite nonnegative features")
        if scale == 0:
            return (raw > 0).astype(np.float64)
        with np.errstate(over="ignore"):
            return np.clip(raw / scale, 0.0, 1.0)

    if not all(np.isfinite(v) and v > 0 for v in
               (activity_full, gradient_full_ratio, saliency_full_ratio)):
        raise ValueError("membership full thresholds must be positive and finite")
    if not all(np.isfinite(v) and v >= 0 for v in
               (gradient_reference, saliency_reference)):
        raise ValueError("learning-degree references must be finite and nonnegative")
    a = membership(features["activity"], activity_full)
    g = membership(features["gradient"], gradient_reference * gradient_full_ratio)
    c = membership(features["saliency"], saliency_reference * saliency_full_ratio)
    if a.shape != g.shape or a.shape != c.shape:
        raise ValueError("learning-degree feature shapes must match")
    return {"activity_health": a, "gradient_health": g, "saliency_health": c,
            "degree": np.maximum(c, np.minimum(a, g))}


def learning_degree_forecast(
    steps: Sequence[int],
    history: np.ndarray,
    *,
    monitor_every: int,
    horizon: int = 2,
    min_points: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Causal Theil-Sen slope, in degree per monitor interval, and forecast.

    The caller supplies observed past/current values only. A reset invalidates
    a unit's previous history with NaN. At least ``min_points`` valid points
    are required; otherwise slope=0 and forecast=current degree. Positive
    slopes never inflate the forecast above the current score.
    """
    y = np.asarray(history, dtype=np.float64)
    t = np.asarray(steps, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] != t.size or not t.size:
        raise ValueError("forecast expects (observations, neurons) and matching steps")
    if monitor_every <= 0 or horizon <= 0 or min_points < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("forecast needs positive intervals and strictly increasing steps")
    if not np.isfinite(y[-1]).all() or np.isinf(y).any():
        raise ValueError("forecast current values must be finite")
    if np.any((y[np.isfinite(y)] < 0) | (y[np.isfinite(y)] > 1)):
        raise ValueError("forecast degrees must be in [0,1]")
    valid = np.isfinite(y).sum(axis=0) >= min_points
    slope = np.zeros(y.shape[1], dtype=np.float64)
    if valid.any():
        pairs = [(y[j, valid] - y[i, valid]) / ((t[j] - t[i]) / monitor_every)
                 for i in range(len(t)) for j in range(i + 1, len(t))]
        slope[valid] = np.nanmedian(np.stack(pairs), axis=0)
    predicted = np.clip(y[-1] + horizon * np.minimum(slope, 0.0), 0.0, 1.0)
    return slope, predicted


# ---------------------------------------------------------------------------
# Per-layer probe result
# ---------------------------------------------------------------------------


@dataclass
class LayerProbe:
    """Every metric for one hidden layer, on one probe batch.

    Per-neuron fields are float64 numpy arrays of length ``n_neurons``; keeping
    them as arrays (not just aggregate counts) is what makes the C4 per-neuron
    log and the C1 composition table derivable from the same measurement.
    """

    layer_idx: int
    n_neurons: int
    n_inputs: int

    mean_abs_act: np.ndarray
    frac_inputs_active: np.ndarray
    exact_zero: np.ndarray  # bool
    sokar_score: np.ndarray
    preact_mean: np.ndarray
    preact_std: np.ndarray
    saturated: Optional[np.ndarray]  # bool, or None for unbounded activations

    erank: float
    sign_entropy: float

    taus: Tuple[float, ...]
    abs_thresholds: Tuple[float, ...]

    #: True for a conv layer, where the unit is a channel and `n_inputs` counts
    #: (example, row, column) positions rather than examples.
    is_spatial: bool = False
    #: Number of examples in the probe batch, regardless of spatial folding.
    n_examples: int = 0

    # ---- derived aggregates -------------------------------------------------

    @property
    def frac_zero_positions(self) -> np.ndarray:
        """Per unit, the fraction of probe positions on which it emits zero.

        For a conv layer these are spatial positions, and CLAUDE.md §5.5 asks
        for this to be logged *separately* from `dead_exact` because the gap
        between them is a conv-specific finding: a channel can be 99% spatially
        silent and still count as alive under Dohare et al.'s definition, which
        requires zero everywhere.
        """
        return 1.0 - self.frac_inputs_active

    @property
    def dead_exact_count(self) -> int:
        return int(self.exact_zero.sum())

    @property
    def dead_exact_frac(self) -> float:
        return float(self.exact_zero.mean())

    def dormant_count(self, tau: float) -> int:
        return int((self.sokar_score <= tau).sum())

    def dormant_frac(self, tau: float) -> float:
        return float((self.sokar_score <= tau).mean())

    def dormant_indices(self, tau: float) -> np.ndarray:
        return np.flatnonzero(self.sokar_score <= tau)

    def dead_absolute_count(self, a: float) -> int:
        return int((self.mean_abs_act < a).sum())

    def dead_absolute_frac(self, a: float) -> float:
        return float((self.mean_abs_act < a).mean())

    @property
    def saturated_frac(self) -> Optional[float]:
        # None, never 0.0, for unbounded activations (CLAUDE.md §5.1).
        return None if self.saturated is None else float(self.saturated.mean())


def probe_layer(
    pre: torch.Tensor,
    post: torch.Tensor,
    layer_idx: int,
    cfg: ProbeConfig,
    extremes: Optional[Sequence[float]] = None,
    compute_erank: bool = True,
) -> LayerProbe:
    """Compute every death metric for one layer from one probe batch.

    All four death definitions are computed from the *same* activation tensor in
    a single pass -- that simultaneity is the C2 measurement (CLAUDE.md §5.1).

    ``compute_erank=False`` skips only the SVD and records ``erank=nan``. It is
    used at recycling events, which need the death metrics for the composition
    table but not the effective rank; the SVD is by far the most expensive part
    of a probe and running it ~100 extra times per run buys nothing. Task-
    boundary probes always compute it.

    Accepts ``(N, U)`` or conv ``(N, C, H, W)`` activations; the latter are
    folded to ``(N*H*W, C)`` by `as_unit_matrix`, so the unit becomes the
    channel and every definition below is unchanged (CLAUDE.md §5.5).
    """
    if pre.shape != post.shape:
        raise ValueError(f"pre {tuple(pre.shape)} and post {tuple(post.shape)} differ")

    is_spatial = post.dim() == 4
    n_examples = int(post.shape[0])
    post = as_unit_matrix(post)
    pre = as_unit_matrix(pre)

    mean_abs = mean_abs_activation(post)
    scores = sokar_scores(mean_abs)
    sat = saturated_mask(post, extremes, cfg.saturation_eps)
    pre64 = _f64(pre)

    return LayerProbe(
        layer_idx=layer_idx,
        n_neurons=int(post.shape[1]),
        n_inputs=int(post.shape[0]),
        mean_abs_act=mean_abs.cpu().numpy(),
        frac_inputs_active=frac_inputs_active(post).cpu().numpy(),
        exact_zero=dead_exact_mask(post).cpu().numpy(),
        sokar_score=scores.cpu().numpy(),
        preact_mean=pre64.mean(dim=0).cpu().numpy(),
        # correction=0 (population std): deterministic and independent of N.
        preact_std=pre64.std(dim=0, correction=0).cpu().numpy(),
        saturated=None if sat is None else sat.cpu().numpy(),
        erank=effective_rank(post) if compute_erank else float("nan"),
        sign_entropy=sign_entropy(pre),
        taus=cfg.taus,
        abs_thresholds=cfg.abs_thresholds,
        is_spatial=is_spatial,
        n_examples=n_examples,
    )


@torch.no_grad()
def probe_model_and_logits(
    model,
    x: torch.Tensor,
    cfg: ProbeConfig,
    compute_erank: bool = True,
) -> Tuple[List[LayerProbe], torch.Tensor]:
    """Run the probe batch through the model and measure every hidden layer.

    The caller is responsible for ``model.eval()``. Probing in eval mode is
    deliberate: dropout and batch-norm training behaviour would make the
    activation statistics a property of the sampling noise rather than of the
    network.

    Logits are returned as well so that held-out probe accuracy comes from the
    same forward pass as the activation statistics -- one pass, one network
    state, no possibility of the two disagreeing.
    """
    logits, pres, posts = model.forward_with_activations(x)
    extremes = getattr(model, "activation_extremes", None)
    layers = [
        probe_layer(pre, post, i, cfg, extremes, compute_erank=compute_erank)
        for i, (pre, post) in enumerate(zip(pres, posts))
    ]
    return layers, logits


def probe_model(
    model,
    x: torch.Tensor,
    cfg: ProbeConfig,
    compute_erank: bool = True,
) -> List[LayerProbe]:
    """As `probe_model_and_logits`, discarding the logits."""
    return probe_model_and_logits(model, x, cfg, compute_erank)[0]


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Top-1 accuracy as a fraction. Ties in the argmax break toward the lowest
    class index, which is torch's behaviour and is not worth overriding."""
    if logits.shape[0] == 0:
        return float("nan")
    return float((logits.argmax(dim=1) == targets).to(torch.float64).mean())


# ---------------------------------------------------------------------------
# Recycled-set composition (the C1 headline measurement, CLAUDE.md §6)
# ---------------------------------------------------------------------------


@dataclass
class Composition:
    """What a recycled set was actually made of."""

    k: int
    n_dead_exact: int
    n_alive_but_quiet: int
    mean_sokar_score: float
    mean_abs_act: float

    def as_dict(self, suffix: str = "") -> dict:
        return {
            f"n_dead_exact{suffix}": self.n_dead_exact,
            f"n_alive_but_quiet{suffix}": self.n_alive_but_quiet,
            f"mean_sokar_score{suffix}": self.mean_sokar_score,
            f"mean_abs_act{suffix}": self.mean_abs_act,
        }


def composition(probe: LayerProbe, indices: np.ndarray) -> Composition:
    """Decompose a recycled set into genuinely-dead vs alive-but-quiet.

    ``n_dead_exact + n_alive_but_quiet == k`` always holds, because
    ``frac_inputs_active > 0`` is the exact complement of ``exact_zero``.

    NOTE on which batch this is measured against: ReDo *selects* neurons using
    a 64-example batch (Sokar et al.'s Algorithm 1 default). Composition is
    measured on the full fixed 2048-example probe batch instead, because
    "was this neuron genuinely dead" is a claim about the network, not about
    64 draws. The two batches are deliberately different; see interventions.py.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return Composition(0, 0, 0, float("nan"), float("nan"))
    dead = probe.exact_zero[idx]
    quiet = probe.frac_inputs_active[idx] > 0.0
    return Composition(
        k=int(idx.size),
        n_dead_exact=int(dead.sum()),
        n_alive_but_quiet=int(quiet.sum()),
        mean_sokar_score=float(probe.sokar_score[idx].mean()),
        mean_abs_act=float(probe.mean_abs_act[idx].mean()),
    )


# ---------------------------------------------------------------------------
# Gradient tracking
# ---------------------------------------------------------------------------


class GradientTracker:
    """Rolling window of gradient norms over the last `window` optimizer steps.

    CLAUDE.md §5.3 asks for the gradient norm averaged over the last 100 steps
    of the task; §5.4 asks for a per-neuron gradient norm. Both come from the
    same buffer so they cannot disagree.

    Per-neuron norm for neuron i of layer l is
        sqrt( ||dL/dW_l[i, :]||^2 + (dL/db_l[i])^2 )
    i.e. the gradient of everything flowing *into* that neuron.

    Call ``update()`` after ``loss.backward()`` and before ``optimizer.step()``.
    Everything stays on-device; there is no host sync until ``layer_mean`` /
    ``neuron_mean`` is called at the task boundary.
    """

    def __init__(
        self,
        linears: Sequence[torch.nn.Linear],
        window: int = GRAD_WINDOW,
        device: Optional[torch.device] = None,
    ):
        self.linears = list(linears)
        self.window = int(window)
        dev = device if device is not None else self.linears[0].weight.device
        self._layer_buf = [
            torch.zeros(self.window, device=dev) for _ in self.linears
        ]
        self._neuron_buf = [
            torch.zeros(self.window, out_units(lin), device=dev)
            for lin in self.linears
        ]
        self._ptr = 0
        self._count = 0

    def reset(self) -> None:
        """Clear the window. Called at each task start so that 'the last 100
        steps of the task' cannot bleed across a task boundary."""
        for b in self._layer_buf:
            b.zero_()
        for b in self._neuron_buf:
            b.zero_()
        self._ptr = 0
        self._count = 0

    @torch.no_grad()
    def update(self) -> None:
        i = self._ptr
        for j, lin in enumerate(self.linears):
            gw = lin.weight.grad
            if gw is None:
                self._neuron_buf[j][i].zero_()
                self._layer_buf[j][i].zero_()
                continue
            # flatten(1) so this works for a Linear gradient (U, fan_in) and a
            # Conv2d gradient (C, C_in, kH, kW) alike: everything after the unit
            # axis is the unit's incoming weights. Summing only dim 1 would
            # leave (C, kH, kW) for a conv and then broadcast against the bias.
            per_neuron_sq = gw.pow(2).flatten(1).sum(dim=1)
            gb = lin.bias.grad if lin.bias is not None else None
            if gb is not None:
                per_neuron_sq = per_neuron_sq + gb.pow(2)
            self._neuron_buf[j][i] = per_neuron_sq.sqrt()
            # Layer norm is the norm of the whole (W, b) gradient, which is the
            # sqrt of the sum of the per-neuron squared norms -- not the mean of
            # the per-neuron norms.
            self._layer_buf[j][i] = per_neuron_sq.sum().sqrt()
        self._ptr = (i + 1) % self.window
        self._count = min(self._count + 1, self.window)

    @property
    def n_steps_in_window(self) -> int:
        return self._count

    def layer_mean(self, j: int) -> float:
        if self._count == 0:
            return float("nan")
        return float(self._layer_buf[j][: self._count].to(torch.float64).mean())

    def neuron_mean(self, j: int) -> np.ndarray:
        if self._count == 0:
            return np.full(out_units(self.linears[j]), np.nan, dtype=np.float64)
        buf = self._neuron_buf[j][: self._count].to(torch.float64)
        return buf.mean(dim=0).cpu().numpy()


# ---------------------------------------------------------------------------
# Row builders -- the on-disk schema
#
# These live here (not in train.py) because the column names encode metric
# parameterisation; keeping them beside the definitions is what stops the log
# schema and the metric set drifting apart.
#
# Convention for the two probe batches (CLAUDE.md §5, "compute every metric on
# both and log both"): unsuffixed columns are the CURRENT task's probe batch;
# ``*_ref`` columns are the fixed reference batch that never changes across the
# run. Weight- and gradient-derived columns are batch-independent and appear
# once.
# ---------------------------------------------------------------------------


def layer_metric_row(
    run_id: str,
    task_idx: int,
    probe_point: str,
    layer_idx: int,
    cur: LayerProbe,
    ref: Optional[LayerProbe],
    weight_l2: float,
    weight_mean_abs: float,
    grad_norm_layer: float,
    grad_window_steps: int,
) -> dict:
    """One row of metrics.parquet: (run_id, task_idx, layer_idx)."""
    row: Dict[str, object] = {
        "run_id": run_id,
        "task_idx": task_idx,
        "probe_point": probe_point,
        "layer_idx": layer_idx,
        "n_neurons": cur.n_neurons,
        "n_probe": cur.n_inputs,
        "weight_l2": weight_l2,
        "weight_mean_abs": weight_mean_abs,
        "grad_norm_layer": grad_norm_layer,
        "grad_window_steps": grad_window_steps,
    }

    def _fill(p: LayerProbe, suffix: str) -> None:
        row[f"dead_exact_frac{suffix}"] = p.dead_exact_frac
        row[f"dead_exact_count{suffix}"] = p.dead_exact_count
        for tau in p.taus:
            row[f"{dormant_col(tau)}{suffix}"] = p.dormant_frac(tau)
        for a in p.abs_thresholds:
            row[f"{dead_abs_col(a)}{suffix}"] = p.dead_absolute_frac(a)
        row[f"saturated_frac{suffix}"] = p.saturated_frac  # None -> null in parquet
        row[f"erank{suffix}"] = p.erank
        row[f"sign_entropy{suffix}"] = p.sign_entropy
        row[f"mean_abs_act_layer{suffix}"] = float(p.mean_abs_act.mean())
        # Logged separately from dead_exact_frac on purpose (CLAUDE.md §5.5):
        # for a conv layer the gap between "this channel is silent at 99% of
        # spatial positions" and "this channel is dead everywhere" is the
        # conv-specific C2 finding, and it is not recoverable from the
        # dead_exact count alone.
        row[f"mean_frac_zero_positions{suffix}"] = float(p.frac_zero_positions.mean())

    row["is_spatial"] = cur.is_spatial
    row["n_examples"] = cur.n_examples
    _fill(cur, "")
    if ref is not None:
        _fill(ref, "_ref")
    return row


def intra_task_metric_row(
    run_id: str,
    task_idx: int,
    step: int,
    step_in_task: int,
    layer_idx: int,
    cur: LayerProbe,
    ref: Optional[LayerProbe],
) -> dict:
    """One row of intra_task.parquet: (run_id, task_idx, step, layer_idx).

    The cheap subset of the boundary metrics (CLAUDE.md §5.6): death counts and
    activation magnitude, but no effective rank -- the float64 SVD is what makes
    a full probe expensive, and running it ~100x more often would dominate the
    run for a quantity C5 does not use.

    ``step_in_task`` is what the C5 analysis actually regresses on: it is the
    distance from the task switch, which is where the predicted death spike
    lives. ``step`` is the global counter, kept so rows join to recycling events.
    """
    row: Dict[str, object] = {
        "run_id": run_id,
        "task_idx": task_idx,
        "step": step,
        "step_in_task": step_in_task,
        "layer_idx": layer_idx,
        "n_neurons": cur.n_neurons,
    }

    def _fill(p: LayerProbe, suffix: str) -> None:
        row[f"dead_exact_frac{suffix}"] = p.dead_exact_frac
        row[f"dead_exact_count{suffix}"] = p.dead_exact_count
        for tau in p.taus:
            row[f"{dormant_col(tau)}{suffix}"] = p.dormant_frac(tau)
        for a in p.abs_thresholds:
            row[f"{dead_abs_col(a)}{suffix}"] = p.dead_absolute_frac(a)
        row[f"mean_abs_act_layer{suffix}"] = float(p.mean_abs_act.mean())
        row[f"sign_entropy{suffix}"] = p.sign_entropy

    _fill(cur, "")
    if ref is not None:
        _fill(ref, "_ref")
    return row


#: Exact column order of neurons.parquet. The first block is the schema
#: mandated by CLAUDE.md §5.4 verbatim; the ``_ref`` block is the same
#: measurement on the reference probe batch (CLAUDE.md §5: "log both").
NEURON_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "task_idx",
    "layer_idx",
    "neuron_idx",
    "mean_abs_act",
    "frac_inputs_active",
    "exact_zero_flag",
    "sokar_score",
    "preact_mean",
    "preact_std",
    "w_in_norm",
    "w_out_norm",
    "bias",
    "grad_norm_neuron",
    "was_recycled_this_task",
    # -- reference probe batch --
    "mean_abs_act_ref",
    "frac_inputs_active_ref",
    "exact_zero_flag_ref",
    "sokar_score_ref",
    "preact_mean_ref",
    "preact_std_ref",
    # -- bookkeeping --
    "saturated_flag",
    "probe_point",
)


def neuron_rows(
    run_id: str,
    task_idx: int,
    probe_point: str,
    layer_idx: int,
    cur: LayerProbe,
    ref: Optional[LayerProbe],
    w_in_norm: np.ndarray,
    w_out_norm: np.ndarray,
    bias: np.ndarray,
    grad_norm_neuron: np.ndarray,
    was_recycled: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Columnar block of neurons.parquet rows for one (task, layer).

    One row per (run, task, layer, neuron), per CLAUDE.md §5.4. This dataset is
    not recoverable retrospectively -- a run that completes without it is a
    wasted run, so treat any failure here as fatal, never a warning.
    """
    h = cur.n_neurons
    for name, arr in (
        ("w_in_norm", w_in_norm),
        ("w_out_norm", w_out_norm),
        ("bias", bias),
        ("grad_norm_neuron", grad_norm_neuron),
        ("was_recycled", was_recycled),
    ):
        if len(arr) != h:
            raise ValueError(f"{name} has length {len(arr)}, expected {h}")

    cols: Dict[str, np.ndarray] = {
        "run_id": np.full(h, run_id, dtype=object),
        "task_idx": np.full(h, task_idx, dtype=np.int32),
        "layer_idx": np.full(h, layer_idx, dtype=np.int32),
        "neuron_idx": np.arange(h, dtype=np.int32),
        "mean_abs_act": cur.mean_abs_act.astype(np.float64),
        "frac_inputs_active": cur.frac_inputs_active.astype(np.float64),
        "exact_zero_flag": cur.exact_zero.astype(bool),
        "sokar_score": cur.sokar_score.astype(np.float64),
        "preact_mean": cur.preact_mean.astype(np.float64),
        "preact_std": cur.preact_std.astype(np.float64),
        "w_in_norm": np.asarray(w_in_norm, dtype=np.float64),
        "w_out_norm": np.asarray(w_out_norm, dtype=np.float64),
        "bias": np.asarray(bias, dtype=np.float64),
        "grad_norm_neuron": np.asarray(grad_norm_neuron, dtype=np.float64),
        "was_recycled_this_task": np.asarray(was_recycled, dtype=bool),
        "saturated_flag": (
            np.full(h, None, dtype=object)
            if cur.saturated is None
            else cur.saturated.astype(bool)
        ),
        "probe_point": np.full(h, probe_point, dtype=object),
    }
    if ref is not None:
        cols.update(
            {
                "mean_abs_act_ref": ref.mean_abs_act.astype(np.float64),
                "frac_inputs_active_ref": ref.frac_inputs_active.astype(np.float64),
                "exact_zero_flag_ref": ref.exact_zero.astype(bool),
                "sokar_score_ref": ref.sokar_score.astype(np.float64),
                "preact_mean_ref": ref.preact_mean.astype(np.float64),
                "preact_std_ref": ref.preact_std.astype(np.float64),
            }
        )
    else:
        nan = np.full(h, np.nan, dtype=np.float64)
        cols.update(
            {
                "mean_abs_act_ref": nan.copy(),
                "frac_inputs_active_ref": nan.copy(),
                "exact_zero_flag_ref": np.full(h, None, dtype=object),
                "sokar_score_ref": nan.copy(),
                "preact_mean_ref": nan.copy(),
                "preact_std_ref": nan.copy(),
            }
        )
    return {name: cols[name] for name in NEURON_COLUMNS}
