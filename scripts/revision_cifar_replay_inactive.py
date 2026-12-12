"""Compare unrestricted, inactive-half and ranked CIFAR-100 exact replay."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.revision_cifar_gate import images
from scripts.revision_cifar_methods import run, test_images
from scripts.revision_cifar_methods_report import summarize_arm
from scripts.revision_cifar_replay import audit as audit_base
from scripts.revision_cifar_replay import check_replay, load_arm, schedule_for, write_json
from scripts.revision_replay_confirm import paired_effect


NEW_ARM = "replay_inactive"
ARMS = ("replay_snr", NEW_ARM, "replay_random")
METRICS = ("early_accuracy_pct", "final_accuracy_pct", "early_within_task_accuracy_pct")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def audit_pool(result, widths, *, ties_only=False):
    priority_rng = np.random.default_rng([result["seed"], 0x5EED_2])
    tie_rng = np.random.default_rng([result["seed"], 0x5EED_3])
    counts = dict(layer_events=0, expanded_pools=0, cutoff_ties=0, positive_cutoffs=0,
                  strictly_more_active_excluded=0, uniform_draws=0, uniform_draws_strictly_more_active=0)
    if ties_only:
        tie_counts = dict(layer_events=0, cutoff_ties=0, changed_events=0, changed_unit_choices=0)
    for (step, chosen), (logged_step, layer_scores) in zip(
            result["reset_events"], result["selection_events"], strict=True):
        if logged_step != step or set(layer_scores) != {str(i) for i, ids in enumerate(chosen) if ids}:
            raise ValueError(f"Missing pre-reset selection scores at step {step}")
        for layer, (ids, width) in enumerate(zip(chosen, widths, strict=True)):
            priority = priority_rng.permutation(width)
            tie_rank = np.argsort(tie_rng.permutation(width))
            if not ids:
                continue
            scores = np.asarray(layer_scores[str(layer)], dtype=float)
            if scores.shape != (width,) or not np.isfinite(scores).all() or (scores < 0).any():
                raise ValueError(f"Invalid pre-reset scores at step {step}, layer {layer}")
            k = len(ids)
            ranked = np.lexsort((tie_rank, -scores))
            if ties_only:
                if ids != sorted(ranked[:k]):
                    raise ValueError(f"Ranked draw with random ties differs at step {step}, layer {layer}")
                stable = np.argsort(-scores, kind="stable")[:k]
                changed = len(set(ids).difference(stable))
                tie_counts["layer_events"] += 1
                tie_counts["cutoff_ties"] += int(k < width and scores[ranked[k - 1]] == scores[ranked[k]])
                tie_counts["changed_events"] += int(changed > 0)
                tie_counts["changed_unit_choices"] += changed
                continue
            half = (width + 1) // 2
            pool_size = max(k, half)
            eligible = set(ranked[:pool_size])
            expected = sorted([index for index in priority if index in eligible][:k])
            if ids != expected:
                raise ValueError(f"Restricted draw differs at step {step}, layer {layer}")
            cutoff = scores[ranked[pool_size - 1]]
            counts["layer_events"] += 1
            counts["expanded_pools"] += k > half
            counts["cutoff_ties"] += int(pool_size < width and scores[ranked[pool_size]] == cutoff)
            counts["positive_cutoffs"] += int(cutoff > 0)
            counts["strictly_more_active_excluded"] += int(np.any(scores < cutoff))
            counts["uniform_draws"] += k
            counts["uniform_draws_strictly_more_active"] += int((scores[priority[:k]] < cutoff).sum())
    return tie_counts if ties_only else counts


def validate_run(path, seed, base_root, plan, plan_digest, followup_digest):
    base_dir = base_root / f"s{seed}"
    manifest = base_dir / "schedule.json"
    donor, _, expected_samples = load_arm(base_dir / "full.json", seed, "full", plan, plan_digest)
    reference = schedule_for(donor, plan)
    if json.loads(manifest.read_bytes()) != reference:
        raise ValueError(f"Donor schedule differs at seed {seed}")
    run_result, records, samples = load_arm(path, seed, NEW_ARM, plan, plan_digest)
    if (run_result["followup_plan_sha256"] != followup_digest or samples != expected_samples
            or run_result["torch_version"] != donor["torch_version"]):
        raise ValueError(f"The new run differs from the frozen settings at seed {seed}")
    check_replay(run_result, reference, manifest, plan)
    return (summarize_arm(records, run_result["reset_counts"], plan["benchmark"]),
            audit_pool(run_result, plan["widths"]))


def train_seed(root, seed, base_root, plan, plan_digest, followup_digest, train_path, test_path):
    directory = root / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{NEW_ARM}.json"
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not path.exists():
            manifest = base_root / f"s{seed}" / "schedule.json"
            result = run(images(train_path), test_images(test_path, plan["test_md5"]), seed, NEW_ARM, plan,
                         record_reset_events=True, replay_manifest=manifest)
            result.update(plan_sha256=plan_digest, followup_plan_sha256=followup_digest)
            staged = path.with_suffix(".pending")
            write_json(staged, result)
            _, pool = validate_run(staged, seed, base_root, plan, plan_digest, followup_digest)
            staged.replace(path)
        else:
            _, pool = validate_run(path, seed, base_root, plan, plan_digest, followup_digest)
        print(f"COMPLETE seed={seed} verified_layer_events={pool['layer_events']}", flush=True)


def audit(root, base_root, plan, plan_digest, followup, followup_digest):
    base_report = audit_base(base_root, plan, plan_digest)
    baseline_bytes = (json.dumps(base_report, indent=2, allow_nan=False) + "\n").encode()
    if sha256(baseline_bytes) != followup["base_audit_sha256"]:
        raise ValueError("The archived baseline cohort no longer reproduces")
    rows = []
    for previous in base_report["seed_results"]:
        seed = previous["seed"]
        metrics, pool = validate_run(root / f"s{seed}" / f"{NEW_ARM}.json", seed, base_root,
                                     plan, plan_digest, followup_digest)
        rows.append(dict(seed=seed, arms={**{arm: previous["arms"][arm] for arm in ARMS if arm != NEW_ARM},
                                         NEW_ARM: metrics}, pool=pool))
    effects = {}
    pairs = (("replay_random", NEW_ARM), (NEW_ARM, "replay_snr"))
    primary_confidence = 1 - (1 - followup["family_confidence"]) / len(pairs)
    for left, right in pairs:
        contrasts = {}
        for metric in METRICS:
            differences = [row["arms"][left][metric] - row["arms"][right][metric] for row in rows]
            confidence = primary_confidence if metric == METRICS[0] else 0.95
            contrasts[metric] = dict(**paired_effect(differences, confidence), seed_differences_pp=differences)
        effects[f"{left}_minus_{right}"] = contrasts
    means = {arm: {metric: float(np.mean([row["arms"][arm][metric] for row in rows]))
                   for metric in METRICS} for arm in ARMS}
    health_failures = {arm: [row["seed"] for row in rows if not row["arms"][arm]["healthy"]] for arm in ARMS}
    pool_counts = {key: sum(row["pool"][key] for row in rows) for key in rows[0]["pool"]}
    return dict(plan_sha256=followup_digest, baseline_sha256=followup["base_audit_sha256"], means=means,
                effects=effects, practical_pp=followup["practical_pp"], health_failures=health_failures,
                matched_resets=base_report["total_matched_resets"], matched_steps=base_report["total_matched_steps"],
                pool_counts=pool_counts, seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--base-root", required=True, type=Path)
    parser.add_argument("--base-plan", type=Path, default=Path("configs/revision/cifar100_5plus1_replay.json"))
    parser.add_argument("--plan", type=Path, default=Path("configs/revision/cifar100_5plus1_replay_inactive.json"))
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--seed", type=int)
    phase.add_argument("--audit", action="store_true")
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    args = parser.parse_args()
    original, raw = args.base_plan.read_bytes(), args.plan.read_bytes()
    plan, followup = json.loads(original), json.loads(raw)
    plan_digest, followup_digest = sha256(original), sha256(raw)
    if (plan_digest != followup["base_plan_sha256"]
            or sha256((args.base_root / "audit.json").read_bytes()) != followup["base_audit_sha256"]):
        parser.error("The archived protocol or audit has changed")
    if args.audit:
        result = audit(args.root, args.base_root, plan, plan_digest, followup, followup_digest)
        write_json(args.root / "audit.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    elif args.seed in plan["seeds"]:
        train_seed(args.root, args.seed, args.base_root, plan, plan_digest, followup_digest, args.train, args.test)
    else:
        parser.error("Seed is outside the frozen study")


if __name__ == "__main__":
    main()
