"""Measure time from reset to nonzero outgoing contribution on actual training inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.revision_mnist import PLAN, config
from src.train import Trainer


class ReconnectionTrainer(Trainer):
    def setup(self):
        super().setup()
        self.pending = {}
        self.observations = []
        observe = self.recycler.observe_activations
        apply_event = self.recycler.run_event

        @torch.no_grad()
        def track(posts):
            step = self.global_step + 1
            for layer, activation in enumerate(posts):
                out = self.model.outgoing_linear(layer).weight
                active = activation.detach().abs().amax(dim=0) > 0
                connected = out.detach().abs().amax(dim=0) > 0
                for unit in torch.where(active & connected)[0].cpu().tolist():
                    key = (layer, unit)
                    if key in self.pending:
                        self.finish(key, step, "observed")
            observe(posts)

        def record(*args, **kwargs):
            result = apply_event(*args, **kwargs)
            for layer, indices in result.recycled.items():
                for unit in indices.tolist():
                    key = (layer, unit)
                    if key in self.pending:
                        self.finish(key, result.step, "replaced_again")
                    self.pending[key] = result.step
            return result

        self.recycler.observe_activations = track
        self.recycler.run_event = record

    def finish(self, key, step, status):
        reset = self.pending.pop(key)
        self.observations.append(dict(layer=key[0], unit=key[1], reset_step=reset,
            latency=step-reset, status=status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/revision"))
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    for name in ("mnist", "fashion"):
        for seed in plan["seeds"]:
            for arm in ("full","candidate","recovery","snr"):
                cfg = config(plan,name,seed,arm,args.root/"subset",args.root)
                source = args.root/cfg["run_id"]
                cfg["run_id"] = cfg["run_id"].replace("revision_dev_", "revision_latency_")
                runner = ReconnectionTrainer(cfg, args.root/"reconnection")
                runner.run(resume=False)
                for key in list(runner.pending):
                    runner.finish(key, runner.global_step, "end_of_stream")
                # The observer reads data without changing the predictions or events.
                columns = ["task_idx","probe_point","n_recycled","online_accuracy","mean_loss"]
                pd.testing.assert_frame_equal(pd.read_parquet(source/"tasks.parquet")[columns],
                    pd.read_parquet(runner.run_dir/"tasks.parquet")[columns],check_exact=True)
                table = pd.DataFrame(runner.observations)
                assert len(table) == pd.read_parquet(source/"tasks.parquet").n_recycled.sum()
                table.to_csv(runner.run_dir/"reconnection.csv",index=False)


if __name__ == "__main__":
    main()
