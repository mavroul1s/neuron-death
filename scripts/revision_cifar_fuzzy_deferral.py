"""Test fuzzy versus random deferral from matched GELU training states."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from scripts.revision_cifar_gate import images
from scripts.revision_cifar_methods import run, test_images
from scripts.revision_cifar_methods_report import summarize_arm
from scripts.revision_cifar_replay import event_grid, load_arm, write_json
from scripts.revision_replay_confirm import paired_effect
from src.probes import fuzzy_snr_thresholds

PLAN = Path("configs/revision/cifar100_5plus1_fuzzy_deferral.json")
BASE_PLAN = Path("configs/revision/cifar100_5plus1_replay.json")


def read_plan(path, base_path):
    raw, base = path.read_bytes(), base_path.read_bytes()
    study = json.loads(raw)
    if study["base_plan_sha256"] != hashlib.sha256(base).hexdigest():
        raise ValueError("The base protocol differs from the frozen design")
    plan = {**json.loads(base), **study}
    steps = plan["benchmark"]["updates_per_task"]
    end = 0
    for start, stop in plan["windows"]:
        if not end < start <= stop <= steps - plan["followup_updates"]:
            raise ValueError("The probe windows must be ordered and leave room for the follow-up")
        end = stop
    if len(set(plan["seeds"])) != len(plan["seeds"]) or len(plan["seeds"]) < 2:
        raise ValueError("A paired comparison requires distinct fixed seeds")
    return plan, hashlib.sha256(raw).hexdigest()


def random_reset_ids(pool, fuzzy, seed, global_step, layer):
    rng = np.random.default_rng([seed, global_step, layer, 0xDEF3])
    deferred = rng.choice(pool, size=len(pool) - len(fuzzy), replace=False)
    return np.setdiff1d(pool, deferred).tolist()


@torch.no_grad()
def count_correct(model, validation_x, validation_y):
    correct = 0
    for chunk, labels in zip(validation_x.split(64), validation_y.split(64), strict=True):
        logits = model(chunk)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("A deferral branch encountered nonfinite predictions")
        correct += int(logits.argmax(1).eq(labels).sum())
    return correct


class DeferralProbe:
    """Fork one matched pair at the first informative decision in each window."""

    def __init__(self, plan, seed):
        self.plan = plan
        self.seed = seed
        self.events = []
        self.task = None
        self.windows_seen = set()

    def restore(self, events):
        self.events = events

    def begin_task(self, task, batches, training_x, training_y, validation_x, validation_y,
                   batch_hash, validation_hash):
        self.task = task
        self.windows_seen = set()
        self.active_task = task in self.plan["benchmark"]["late_hard_tasks_zero_based"]
        if self.active_task:
            self.data = batches, training_x, training_y, validation_x, validation_y
            self.identities = batch_hash, validation_hash

    def observe(self, step, global_step, model, optimizer, recycler, xb):
        if not self.active_task:
            return
        window = next((i for i, (start, stop) in enumerate(self.plan["windows"])
                       if start <= step <= stop and i not in self.windows_seen), None)
        if window is None:
            return
        monitor = recycler.threshold_monitor
        pools, fuzzy_ids = [], []
        for layer, decision in enumerate(monitor.decisions):
            age = recycler._snr_ages[layer]
            base = recycler._snr_thresholds[layer]
            eligible = fuzzy_snr_thresholds(
                age, base, decision["short_gradient"], decision["long_gradient"], decision["ready"],
                gain=monitor.cfg.gain, min_age=recycler.cfg.snr_min_age,
                max_age=recycler.cfg.snr_tau_max, mode="age_only_early",
            )["selected"]
            pools.append(np.flatnonzero(eligible).tolist())
            fuzzy_ids.append(np.flatnonzero(decision["selected"]).tolist())
        if not any(0 < len(ids) < len(pool) for ids, pool in zip(fuzzy_ids, pools, strict=True)):
            return
        random_ids = [random_reset_ids(pool, ids, self.seed, global_step, layer)
                      for layer, (pool, ids) in enumerate(zip(pools, fuzzy_ids, strict=True))]
        results = {}
        for arm, chosen in (("fuzzy", fuzzy_ids), ("random", random_ids)):
            with torch.random.fork_rng(devices=[]):
                results[arm] = self.branch(step, global_step, model, optimizer, recycler, xb, chosen)
        self.windows_seen.add(window)
        self.events.append(dict(task=self.task, step=step, global_step=global_step, window=window,
                                batch_sha256=self.identities[0], validation_sha256=self.identities[1],
                                eligible=pools, fuzzy_reset=fuzzy_ids, random_reset=random_ids,
                                tested=len(self.data[-1]), results=results))

    def branch(self, step, global_step, model, optimizer, recycler, xb, chosen):
        model, optimizer, recycler = deepcopy((model, optimizer, recycler))
        if {id(p) for p in model.parameters()} != {id(p) for group in optimizer.param_groups for p in group["params"]}:
            raise RuntimeError("The branch optimizer must own only the branch parameters")
        for pending, ids in zip(recycler._snr_pending, chosen, strict=True):
            pending[:] = False
            pending[ids] = True
        event = recycler.run_event(model, optimizer, xb, xb, global_step, self.task)
        if [event.recycled[layer].tolist() for layer in range(len(chosen))] != chosen:
            raise RuntimeError("A branch reset changed from the assigned intervention")
        batches, training_x, training_y, validation_x, validation_y = self.data
        initial = count_correct(model, validation_x, validation_y)
        followup = self.plan["followup_updates"]
        for offset, indices in enumerate(batches[step:step + followup], start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(training_x[indices].permute(0, 3, 1, 2))
            F.cross_entropy(logits, training_y[indices]).backward()
            recycler.apply_recovery_gradient_boost(model, global_step + offset)
            optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("A deferral branch encountered nonfinite parameters")
        return {"correct_at_reset": initial, "correct_after_followup": count_correct(model, validation_x, validation_y)}


def verify_seed(path, seed, plan, digest):
    data, records, samples = load_arm(path, seed, "full", plan, digest)
    event_grid(data, plan, allow_empty=True)
    by_step = dict(data["reset_events"])
    keys = set()
    for event in data["deferral_probes"]:
        task, step, window, global_step = (event[name] for name in ("task", "step", "window", "global_step"))
        start, stop = plan["windows"][window]
        key = (task, window)
        if (key in keys or not 0 <= window < len(plan["windows"])
                or task not in plan["benchmark"]["late_hard_tasks_zero_based"] or not start <= step <= stop
                or global_step != task * plan["benchmark"]["updates_per_task"] + step
                or by_step.get(global_step) != event["fuzzy_reset"]
                or samples[task] != (event["batch_sha256"], event["validation_sha256"])):
            raise ValueError(f"Unpaired event at seed {seed}, task {task}, update {step}")
        keys.add(key)
        for layer, (pool, fuzzy, random, width) in enumerate(zip(
                event["eligible"], event["fuzzy_reset"], event["random_reset"], plan["widths"], strict=True)):
            if (pool != sorted(set(pool)) or any(type(i) is not int or not 0 <= i < width for i in pool)
                    or not set(fuzzy) <= set(pool) or len(random) != len(fuzzy)
                    or random != random_reset_ids(pool, fuzzy, seed, global_step, layer)):
                raise ValueError(f"Different deferral count or pool at seed {seed}, layer {layer}")
        if (not any(0 < len(ids) < len(pool) for ids, pool in zip(event["fuzzy_reset"], event["eligible"], strict=True))
                or event["tested"] != 100 * len(data["task_classes"][task])
                or set(event["results"]) != {"fuzzy", "random"}
                or any(set(result) != {"correct_at_reset", "correct_after_followup"}
                       for result in event["results"].values())
                or any(type(n) is not int or not 0 <= n <= event["tested"]
                       for result in event["results"].values() for n in result.values())):
            raise ValueError(f"Invalid event at seed {seed}, update {global_step}")
    return data["deferral_probes"], summarize_arm(records, data["reset_counts"], plan["benchmark"]), data["torch_version"]


def train_seed(root, plan, digest, seed, train_path, test_path):
    if seed not in plan["seeds"]:
        raise ValueError("The seed is outside the frozen study")
    directory = root / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "full.json"
    checkpoint = output.with_suffix(".pt")
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = output.with_suffix(".pending")
        result = output
        if not output.exists():
            probe = DeferralProbe(plan, seed)
            payload = run(images(train_path), test_images(test_path, plan["test_md5"]), seed, "full", plan,
                          record_reset_events=True, checkpoint=(checkpoint, (digest, seed)), decision_probe=probe)
            payload.update(plan_sha256=digest, deferral_probes=probe.events)
            write_json(pending, payload)
            result = pending
        events, _, _ = verify_seed(result, seed, plan, digest)
        if result == pending:
            pending.replace(output)
        checkpoint.unlink(missing_ok=True)
    print(f"COMPLETE seed={seed} paired_windows={len(events)}", flush=True)


def audit(root, plan, digest):
    rows, runtime = [], set()
    for seed in plan["seeds"]:
        events, metrics, version = verify_seed(root / f"s{seed}" / "full.json", seed, plan, digest)
        runtime.add(version)
        scores = {
            key: {arm: (mean(100 * event["results"][arm][key] / event["tested"] for event in events)
                        if events else None) for arm in ("fuzzy", "random")}
            for key in ("correct_at_reset", "correct_after_followup")
        }
        deferrals = sum(len(pool) - len(ids) for event in events
                        for pool, ids in zip(event["eligible"], event["fuzzy_reset"], strict=True))
        moved = sum(len(set(fuzzy).difference(random)) for event in events
                    for fuzzy, random in zip(event["fuzzy_reset"], event["random_reset"], strict=True))
        rows.append(dict(seed=seed, n_events=len(events), deferrals=deferrals, deferral_swaps=moved,
                         scores=scores, healthy_donor=metrics["healthy"]))
    if len(runtime) != 1:
        raise ValueError("Evaluation runtimes differ")
    complete = all(row["n_events"] for row in rows)
    moments = ("correct_at_reset", "correct_after_followup")
    effects, means = {}, {}
    for key in moments:
        paired = [row["scores"][key]["fuzzy"] - row["scores"][key]["random"]
                  for row in rows if row["n_events"]]
        effects[key] = (dict(**paired_effect(paired, plan["confidence"]), seed_differences_pp=paired)
                        if complete else None)
        means[key] = {arm: (mean(row["scores"][key][arm] for row in rows) if complete else None)
                      for arm in ("fuzzy", "random")}
    return dict(plan_sha256=digest, runtime=runtime.pop(), means=means, fuzzy_minus_random=effects,
                completed_pairs=sum(row["n_events"] for row in rows),
                planned_windows=len(plan["seeds"]) * len(plan["windows"])
                * len(plan["benchmark"]["late_hard_tasks_zero_based"]),
                matched_deferrals=sum(row["deferrals"] for row in rows),
                deferral_swaps=sum(row["deferral_swaps"] for row in rows),
                practical_benefit=(complete and all(row["healthy_donor"] for row in rows)
                                   and effects[moments[-1]]["lower_pp"] > plan["practical_pp"]),
                seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--base-plan", type=Path, default=BASE_PLAN)
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int)
    group.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    plan, digest = read_plan(args.plan, args.base_plan)
    if args.audit:
        report = audit(args.root, plan, digest)
        write_json(args.root / "audit.json", report)
        print(json.dumps(report, indent=2))
    else:
        train_seed(args.root, plan, digest, args.seed, args.train, args.test)


if __name__ == "__main__":
    main()
