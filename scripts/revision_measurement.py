"""Recompute historical fixed-probe reactivation from raw no-recycling panels."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.analysis.fuzzy_comparison import seed_block_bootstrap
from src.analysis.stats import iqm
from src.analysis.survival import death_episodes, iter_panels, transitions


def measure(root):
    by_run, episodes = [], []
    for panel in iter_panels(root):
        if panel.recycled.any():
            raise ValueError(f"{panel.run_id} includes intervention events")
        silent = panel.trained(panel.dead_matrix("reference"))
        if silent.shape[0] != 200:
            raise ValueError(f"{panel.run_id} does not have 200 task boundaries")
        t = transitions(panel, per_layer=False, probe="reference").iloc[0]
        by_run.append(dict(run_id=panel.run_id, recovered=int(t.n_dead_alive),
            remained_silent=int(t.n_dead_dead), reactivated_pct=100*float(t.p_recover),
            ever_silent_pct=100*float(silent.any(axis=0).mean()),
            late_silent_pct=100*float(silent[150:].mean())))
        episodes.append(death_episodes(panel, probe="reference"))
    if not by_run:
        raise ValueError("No compatible run panels")
    d = pd.DataFrame(by_run)
    e = pd.concat(episodes)
    completed = e[~e.censored]
    return dict(runs=by_run,
        iqm_pct={k:iqm(d[k]) for k in ("reactivated_pct","ever_silent_pct","late_silent_pct")},
        reactivated_pct_interval=seed_block_bootstrap(d.reactivated_pct.to_numpy(),
            n_bootstrap=20000, seed=20261208).as_dict(),
        completed_episodes=int(len(completed)), censored_episodes=int(e.censored.sum()),
        median_completed_tasks=float(completed.length_tasks.median()),
        one_task_completed_pct=100*float(completed.length_tasks.eq(1).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(measure(args.runs), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
