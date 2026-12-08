"""Audit policy effects using periodic snapshots and complete reset-event coverage.

Example: python -m scripts.revision_decisions --development runs/revision
    --historical PATH/TO/v10_mechanism_full_s33 PATH/TO/v10_fashion_full_s33
    --output paper/revision/decision_data
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from src.probes import fuzzy_snr_thresholds


def shadow(frame, mode, cfg):
    """Apply a policy to this observed state, preserving integer arithmetic."""
    return fuzzy_snr_thresholds(
        frame.age_examples, frame.base_threshold, frame.short_gradient,
        frame.long_gradient, frame.ready, mode=mode,
        gain=cfg["fuzzy_threshold"]["gain"], min_age=cfg["snr_min_age"],
        max_age=cfg["snr_tau_max"],
    )["selected"]


def read_config(path):
    return json.loads((path / "config.json").read_text())


def progress_window(tasks, total):
    # Same meaning across the original 200-task study and the 20-task pilot.
    change = np.where(tasks < 16, "before first threshold update", "after first update")
    if total == 200:
        return np.where(tasks >= 150, "late (150-199)", change)
    return change


def summarize_states(data, meta, recycle, batch_size):
    snap = data.loc[data.snapshot].copy()
    s = snap
    decisions = s.selected
    cf_age = shadow(s, "age_only_early", recycle)
    cf_full = shadow(s, "fuzzy_early", recycle)
    cf_candidate = shadow(s, "fuzzy_gradient_zero", recycle)
    near = s.ready & s.age_ratio.ge(.75) & s.age_ratio.lt(1)
    events = data.loc[data.selected]
    remaining_age = events.base_threshold - events.age_examples
    return dict(**meta, snapshot_unit_updates=len(s), decision_ready=int(s.ready.sum()),
                threshold_lower=int(s.effective_threshold.lt(s.base_threshold).sum()),
                snapshot_early=int((decisions & ~s.base_selected).sum()),
                early_resets=int((~events.base_selected).sum()), actual_resets=len(events),
                early_more_than_one_batch=int(remaining_age.gt(batch_size).sum()),
                selected_at_floor=int(events.effective_threshold.eq(recycle["snr_min_age"]).sum()),
                snapshot_at_base_floor=int(s.base_threshold.eq(recycle["snr_min_age"]).sum()),
                age_only_extra_snapshot=int((cf_age & ~decisions).sum()),
                full_vs_candidate_snapshot=int((cf_full != cf_candidate).sum()),
                near=int(near.sum()), near_g_le_point1=int((near & s.gradient_ratio.le(.1)).sum()),
                near_g_ge_1=int((near & s.gradient_ratio.ge(1)).sum()))


def audit_dense(frame, meta):
    """Next firing among units left in place, and reconnection after actual resets."""
    s = frame.sort_values(["neuron_idx", "step"]).copy()
    if not s.snapshot.all() or s.duplicated(["neuron_idx", "step"]).any():
        raise ValueError("Lagged analysis requires every unit at every update")
    group = s.groupby("neuron_idx", sort=False)
    next_step = group.step.shift(-1)
    next_task = group.task_idx.shift(-1)
    if not ((next_step - s.step).dropna() == 1).all():
        raise ValueError("Gap in dense sequence")
    risk = (s.ready & ~s.selected & s.age_ratio.ge(.75) & s.age_ratio.lt(1)
            & next_task.eq(s.task_idx))
    follow = s.loc[risk, ["age_ratio", "gradient_ratio", "base_threshold"]].copy()
    follow["next_fired"] = group.age_examples.shift(-1).eq(0)[risk]
    for key, value in meta.items():
        follow[key] = value

    latencies = []
    for _, unit in group:
        reset_positions = np.flatnonzero(unit.selected)
        short = unit.short_gradient.to_numpy()
        firing = unit.age_examples.eq(0).to_numpy()
        for i, t in enumerate(reset_positions):
            # The next replacement happens after its forward and backward passes.
            end = (reset_positions[i+1] + 1 if i+1 < len(reset_positions) else len(unit))
            grads = np.flatnonzero(short[t+1:end] > 0)
            fires = np.flatnonzero(firing[t+1:end])
            latencies.append(dict(**meta, unit=int(unit.neuron_idx.iloc[t]),
                reset_step=int(unit.step.iloc[t]), follow_updates=int(end-t-1),
                next_reset_observed=i+1 < len(reset_positions),
                first_positive_firing=int(fires[0]+1) if len(fires) else np.nan,
                first_positive_gradient=int(grads[0]+1) if len(grads) else np.nan))
    prev_short = group.short_gradient.shift()
    fresh = group.selected.shift(fill_value=False) | prev_short.isna()
    # The short EWMA initializes to G after every reset. At later steps an
    # increment strictly above the decayed previous value implies G > 0.
    # A sufficiently small positive contribution can round away.
    observed_increment = np.where(fresh, s.short_gradient,
                                  s.short_gradient - .9*prev_short)
    silent = s.age_examples.gt(0)
    near = silent & s.ready & s.age_ratio.ge(.75) & s.age_ratio.lt(1)
    grads = dict(**meta, silent_updates=int(silent.sum()),
        positive_gradient_silent=int((silent & (observed_increment > 0)).sum()),
        near_boundary_updates=int(near.sum()),
        positive_gradient_near=int((near & (observed_increment > 0)).sum()))
    return follow, latencies, grads


def model_predictions(train, test, add_gradient):
    """Ridge logistic comparison with identical age and base-threshold controls."""
    def design(frame):
        r = (frame.age_ratio.to_numpy() - .875) / .125
        log_t = np.log(frame.base_threshold.to_numpy()) / 5
        cols = [np.ones(len(r)), r, r*r, log_t, r*log_t]
        if add_gradient:
            cols.append(np.clip((frame.gradient_ratio.to_numpy() - .1) / .9, 0, 1))
        return np.column_stack(cols)

    x, y = design(train), train.next_fired.to_numpy(dtype=float)
    # Penalize slopes only. The intercept uses a half success and a half failure
    # so the fit stays finite when no units in a training fold fire.
    def objective(b):
        z = x @ b
        nll = np.logaddexp(0, z).sum() - y @ z
        prior = np.logaddexp(0, b[0]) - .5*b[0] + .5*(b[1:] @ b[1:])
        jac = x.T @ (expit(z) - y) + np.r_[expit(b[0])-.5, b[1:]]
        return nll + prior, jac

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                   options={"gtol": 1e-5})
    if not fit.success and np.max(np.abs(fit.jac)) > 1e-4:
        raise ValueError(f"Gradient diagnostic fit failed: {fit.message}")
    return expit(design(test) @ fit.x)


def heldout_predictions(follow):
    records = []
    for (dataset, layer), d in follow.groupby(["dataset", "layer"]):
        for seed in sorted(d.seed.unique()):
            test, train = d.loc[d.seed == seed], d.loc[d.seed != seed]
            if train.empty:
                continue
            y = test.next_fired.to_numpy(dtype=float)
            plain = model_predictions(train, test, False)
            grad = model_predictions(train, test, True)
            records.append(dict(dataset=dataset, layer=layer, seed=seed, n=len(y),
                next_firings=int(y.sum()), brier_age=float(np.mean((plain-y)**2)),
                brier_plus_g=float(np.mean((grad-y)**2))))
    return pd.DataFrame(records)


def draw_boundary(near, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = list(near.groupby(["dataset", "seed"], sort=True))
    fig, axes = plt.subplots(len(settings), 2, figsize=(10, 3.3*len(settings)),
                             squeeze=False, layout="constrained")
    colors = ("#487a9c", "#b64739", "#47856c", "#71497d")
    labels = ("Lower × declining", "Prolonged × declining", "Lower × retained", "Prolonged × retained")
    for ((name, seed), frame), (ax, bx) in zip(settings, axes):
        title = {"permuted_mnist": "Permuted MNIST · ReLU",
                 "permuted_fashion_mnist": "Fashion-MNIST · GELU"}.get(name,name)
        for selected, label, col in [(False, "Retained on this update", "#677f91"),
                                     (True, "Selected on this update", "#bf492a")]:
            x = frame.loc[frame.selected == selected]
            ax.scatter(x.age_ratio, x.gradient_ratio.clip(upper=1.2), s=11, alpha=.42,
                       c=col, label=label, linewidth=0, rasterized=True)
        ax.axvline(1,ls="--",lw=1,c="#222")
        ax.axhline(.1,ls=":",lw=1,c="#666")
        ax.set(title=f"{title} · seed {seed}", xlabel="Inactivity age / base threshold",
               ylabel="Short / long gradient (top-coded at 1.2)", xlim=(.745,1.055), ylim=(-.035,1.235))
        ax.legend(fontsize=8, loc="upper left")
        edges = np.linspace(.75, 1.05, 13)
        bins = pd.cut(frame.age_ratio, edges, labels=False, include_lowest=True)
        weights = frame.groupby(bins)[[f"rule_{i}_weight" for i in range(4)]].mean()
        xx = (edges[:-1] + edges[1:])[weights.index] / 2
        for j in range(4):
            bx.plot(xx, weights.iloc[:,j], ".-", color=colors[j], label=labels[j], lw=1.5)
        bx.axvline(1,ls="--",lw=1,c="#222")
        bx.set(title=f"Mean membership product · {len(frame):,} observations",
               xlabel="Inactivity age / base threshold (0.025-wide bins)", ylabel="Rule weight",
               xlim=(.745,1.055), ylim=(-.025,1.025))
        bx.legend(fontsize=8, ncol=2)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def selected_identities(directory):
    keys = ["layer_idx", "step", "neuron_idx"]
    d = pd.read_parquet(directory / "fuzzy_threshold.parquet",
                        columns=keys, filters=[("selected", "==", True)])
    return {li: set(zip(part.step, part.neuron_idx)) for li, part in d.groupby("layer_idx")}


def event_comparisons(root):
    records = []
    for directory in sorted(root.glob("revision_dev_*_full_s*")):
        if not (directory / "summary.json").is_file():
            continue
        cfg = read_config(directory)
        def events(p):
            x = pd.read_parquet(p / "recycling.parquet", columns=["step", "layer_idx", "k"])
            return x.pivot(index="step",columns="layer_idx",values="k").fillna(0).astype(int)
        full = events(directory)
        full_units = selected_identities(directory)
        for arm in ("age", "snr", "candidate"):
            other = directory.with_name(directory.name.replace("_full_s", f"_{arm}_s"))
            if not (other/"summary.json").is_file() or not (other/"recycling.parquet").is_file():
                continue
            a, b = full.align(events(other), join="outer",axis=None,fill_value=0)
            other_units = selected_identities(other) if (other/"fuzzy_threshold.parquet").is_file() else None
            for li in a.columns:
                rows = dict(dataset=cfg["data"]["name"], seed=cfg["seed"], layer=li, other=arm,
                            full_resets=int(a[li].sum()), other_resets=int(b[li].sum()),
                            shared_step_count=int(np.minimum(a[li],b[li]).sum()),
                            full_active_steps=int(a[li].gt(0).sum()),other_active_steps=int(b[li].gt(0).sum()),
                            common_active_steps=int((a[li].gt(0)&b[li].gt(0)).sum()))
                rows["same_unit_same_step"] = (np.nan if other_units is None else
                    len(full_units.get(li,set()) & other_units.get(li,set())))
                records.append(rows)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, nargs="*", default=[])
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    layers, future, latencies, plot_rows, gradients = [], [], [], [], []
    paths = [(p, "historical") for p in args.historical]
    for arm in ("full","candidate"):
        for p in sorted(args.development.glob(f"revision_dev_*_{arm}_s*")):
            if (p/"summary.json").is_file():
                paths.append((p, "development"))
    for directory, stage in paths:
        cfg = read_config(directory)
        src = directory/"fuzzy_threshold.parquet"
        arm = "candidate" if "_candidate_" in directory.name else "full"
        columns = ["task_idx","step","neuron_idx","snapshot","age_examples","base_threshold",
                   "age_ratio","gradient_ratio","short_gradient","long_gradient","ready",
                   "selected","base_selected","effective_threshold",*[f"rule_{j}_weight" for j in range(4)]]
        model = cfg["model"]
        widths = (list(model["channels"]) + list(model["fc_dims"])
                  if model.get("architecture") == "cnn" else model["hidden_dims"])
        tasks = pd.read_parquet(directory / "tasks.parquet",
                                columns=["probe_point", "task_idx", "global_step", "n_recycled"])
        complete = tasks.loc[tasks.probe_point.eq("task_end")].sort_values("task_idx").copy()
        if not np.array_equal(complete.task_idx, np.arange(cfg["data"]["n_tasks"])):
            raise ValueError(f"Incomplete or duplicated task trajectory at {directory}")
        complete["updates"] = np.diff(complete.global_step, prepend=0)
        complete["window"] = progress_window(complete.task_idx, cfg["data"]["n_tasks"])
        steps_in_window = complete.groupby("window").updates.sum().to_dict()
        steps_in_window["all"] = complete.updates.sum()
        logged_events = 0
        for li, width in enumerate(widths):
            d = pq.read_table(src,columns=columns,filters=[("layer_idx","=",li)]).to_pandas()
            if d.empty:
                raise ValueError(f"Missing layer {li} at {src}")
            meta = dict(stage=stage,dataset=cfg["data"]["name"],arm=arm,seed=cfg["seed"],layer=li)
            recycle = dict(snr_min_age=100,snr_tau_max=20000)
            recycle.update(cfg["recycling"])
            samples = d.loc[d.snapshot]
            if samples.duplicated(["step","neuron_idx"]).any() or not samples.groupby("step").size().eq(width).all():
                raise ValueError(f"Incomplete snapshot for layer {li} at {src}")
            logged_events += int(d.selected.sum())
            d["window"] = progress_window(d.task_idx, cfg["data"]["n_tasks"])
            for name, part in [("all",d),*d.groupby("window")]:
                layers.append(summarize_states(part, dict(**meta, window=name,
                    all_unit_updates=int(width * steps_in_window[name])), recycle, cfg["data"]["batch_size"]))
            if stage == "development":
                f, lat, grad = audit_dense(d, meta)
                gradients.append(grad)
                if arm == "full":
                    future.append(f)
                latencies.extend(lat)
            else:
                q = d.loc[d.snapshot & d.ready & d.age_ratio.between(.75,1.05)].copy()
                q["dataset"], q["seed"] = meta["dataset"], meta["seed"]
                plot_rows.append(q)
        if logged_events != tasks.n_recycled.sum():
            raise ValueError(f"Reset rows disagree with per-task counts in {directory}")
    def save(name, table):
        pd.DataFrame(table).to_csv(args.output/f"{name}.csv",index=False)
    save("layer_decisions", layers)
    save("replacement_latency", latencies)
    save("incoming_gradient", gradients)
    save("autonomous_schedule_overlap", event_comparisons(args.development))
    if future:
        save("future_firing", heldout_predictions(pd.concat(future, ignore_index=True)))
    if plot_rows:
        draw_boundary(pd.concat(plot_rows, ignore_index=True), args.output/"historical_boundary.png")


if __name__ == "__main__":
    main()
