"""Independent exact-reset replication with an SNR tie-breaking control."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.revision_cifar_gate import images
from scripts.revision_cifar_methods import REPLAY_ARMS, run, test_images
from scripts.revision_cifar_methods_report import summarize_arm
from scripts.revision_cifar_replay import check_replay, load_arm, schedule_for, write_json
from scripts.revision_cifar_replay_inactive import audit_pool
from scripts.revision_replay_confirm import paired_effect


TIES_ARM = "replay_snr_random_ties"
GATE_ARMS = ("continuous", "fresh")
PRIMARY = ((TIES_ARM, "replay_snr"), ("replay_inactive", TIES_ARM))
SECONDARY = (("replay_inactive", "replay_snr"), ("replay_random", "replay_snr"),
             ("replay_random", "replay_inactive"))


def read_study(path, base_path):
    study_bytes, base_bytes = path.read_bytes(), base_path.read_bytes()
    study, base = json.loads(study_bytes), json.loads(base_bytes)
    if hashlib.sha256(base_bytes).hexdigest() != study["base_plan_sha256"]:
        raise ValueError("The base protocol differs from the frozen design")
    seeds = study["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or set(seeds).intersection(base["seeds"]):
        raise ValueError("The study must declare distinct new seeds")
    gate_seeds = study.get("gate_seeds", [])
    if len(set(gate_seeds)) != len(gate_seeds) or not set(gate_seeds).issubset(seeds):
        raise ValueError("Gate seeds must be distinct members of the study")
    return {**base, **study}, hashlib.sha256(study_bytes).hexdigest()


def load_gate_arm(path, seed, arm, plan, digest):
    result, records, samples = load_arm(path, seed, arm, plan, digest)
    zeros = [[0] * len(plan["widths"]) for _ in range(plan["benchmark"]["tasks"])]
    if result["reset_counts"] != zeros or result["reset_events"]:
        raise ValueError(f"Reference model recorded a reset: {path}")
    return summarize_arm(records, zeros, plan["benchmark"]), samples, result["torch_version"]


def load_donor(directory, seed, plan, digest):
    donor, _, samples = load_arm(directory / "full.json", seed, "full", plan, digest)
    reference = schedule_for(donor, plan)
    manifest = directory / "schedule.json"
    return donor, samples, reference, manifest


def verify_arm(path, seed, arm, donor, samples, reference, manifest, plan, digest):
    result, records, recorded_samples = load_arm(path, seed, arm, plan, digest)
    if recorded_samples != samples or result["torch_version"] != donor["torch_version"]:
        raise ValueError(f"Unmatched stream or runtime: {path}")
    check_replay(result, reference, manifest, plan)
    details = {}
    if arm in (TIES_ARM, "replay_inactive"):
        details = audit_pool(result, plan["widths"], ties_only=arm == TIES_ARM)
    elif arm == "replay_random":
        rng = np.random.default_rng([seed, 0x5EED_2])
        for step, layers in result["reset_events"]:
            for ids, width in zip(layers, plan["widths"], strict=True):
                if ids != sorted(rng.permutation(width)[:len(ids)]):
                    raise ValueError(f"Random draw differs from its fixed stream at step {step}: {path}")
    return summarize_arm(records, result["reset_counts"], plan["benchmark"]), details


def train_arm(root, seed, arm, plan, digest, train_path, test_path):
    directory = root / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{arm}.json"
    checkpoint_path = path.with_suffix(".pt")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if arm in GATE_ARMS:
            if not path.exists():
                data = run(images(train_path), test_images(test_path, plan["test_md5"]), seed, arm, plan,
                           record_reset_events=True, checkpoint=(checkpoint_path, (digest, seed, arm)))
                data["plan_sha256"] = digest
                staged = path.with_suffix(".pending")
                write_json(staged, data)
                load_gate_arm(staged, seed, arm, plan, digest)
                staged.replace(path)
            else:
                load_gate_arm(path, seed, arm, plan, digest)
        elif arm == "full":
            if not path.exists():
                data = run(images(train_path), test_images(test_path, plan["test_md5"]), seed, arm, plan,
                           record_reset_events=True, checkpoint=(checkpoint_path, (digest, seed, arm)))
                data["plan_sha256"] = digest
                schedule_for(data, plan)
                write_json(path, data)
            _, _, reference, manifest = load_donor(directory, seed, plan, digest)
            if not manifest.exists():
                write_json(manifest, reference)
            elif json.loads(manifest.read_bytes()) != reference:
                raise ValueError(f"Schedule differs from its donor at seed {seed}")
        else:
            donor, samples, reference, manifest = load_donor(directory, seed, plan, digest)
            if json.loads(manifest.read_bytes()) != reference:
                raise ValueError(f"Schedule differs from its donor at seed {seed}")
            if path.exists():
                verify_arm(path, seed, arm, donor, samples, reference, manifest, plan, digest)
            else:
                data = run(images(train_path), test_images(test_path, plan["test_md5"]), seed, arm, plan,
                           record_reset_events=True, replay_manifest=manifest,
                           checkpoint=(checkpoint_path, (digest, seed, arm, hashlib.sha256(manifest.read_bytes()).hexdigest())))
                data["plan_sha256"] = digest
                staged = path.with_suffix(".pending")
                write_json(staged, data)
                verify_arm(staged, seed, arm, donor, samples, reference, manifest, plan, digest)
                staged.replace(path)
        checkpoint_path.unlink(missing_ok=True)
        print(f"COMPLETE seed={seed} arm={arm}", flush=True)


def audit(root, plan, digest):
    rows = []
    gates = []
    runtimes = set()
    for seed in plan["seeds"]:
        directory = root / f"s{seed}"
        donor, samples, reference, manifest = load_donor(directory, seed, plan, digest)
        if json.loads(manifest.read_bytes()) != reference:
            raise ValueError(f"Schedule differs from its donor at seed {seed}")
        runtimes.add(donor["torch_version"])
        arms, details = {}, {}
        for arm in REPLAY_ARMS:
            arms[arm], details[arm] = verify_arm(directory / f"{arm}.json", seed, arm, donor, samples,
                                                reference, manifest, plan, digest)
        rows.append(dict(seed=seed, arms=arms, details=details, resets=reference["total_resets"],
                         steps=len(reference["events"])))
        if seed in plan.get("gate_seeds", []):
            gate = {}
            for arm in GATE_ARMS:
                gate[arm], gate_samples, runtime = load_gate_arm(directory / f"{arm}.json", seed, arm, plan, digest)
                if runtime != donor["torch_version"] or any(samples[task] != value for task, value in gate_samples.items()):
                    raise ValueError(f"Unmatched gate samples or runtime at seed {seed}, arm {arm}")
            gap = gate["fresh"]["early_accuracy_pct"] - gate["continuous"]["early_accuracy_pct"]
            gates.append(dict(seed=seed, early_gap_pp=gap, arms=gate,
                              passes=gap > plan["gate_min_early_gap_pp"] and all(m["healthy"] for m in gate.values())))
    if len(runtimes) != 1:
        raise ValueError("Runtimes differ across seeds")

    early, final = "early_accuracy_pct", "final_accuracy_pct"
    primary = tuple(map(tuple, plan.get("primary_comparisons", PRIMARY)))
    comparisons = dict.fromkeys((*primary, *PRIMARY, *SECONDARY))
    primary_conf = 1 - (1 - plan["family_confidence"]) / len(primary)
    effects = {}
    for left, right in comparisons:
        contrasts = {}
        for metric in (early, final):
            confidence = primary_conf if metric == early and (left, right) in primary else 0.95
            diffs = [row["arms"][left][metric] - row["arms"][right][metric] for row in rows]
            contrasts[metric] = dict(**paired_effect(diffs, confidence), seed_differences_pp=diffs)
        effects[f"{left}_minus_{right}"] = contrasts
    means = {arm: {metric: float(np.mean([row["arms"][arm][metric] for row in rows])) for metric in (early, final)}
             for arm in REPLAY_ARMS}
    diagnostics = {arm: {key: sum(row["details"][arm][key] for row in rows) for key in rows[0]["details"][arm]}
                   for arm in (TIES_ARM, "replay_inactive")}
    failures = {arm: [row["seed"] for row in rows if not row["arms"][arm]["healthy"]] for arm in REPLAY_ARMS}
    return dict(plan_sha256=digest, runtime=runtimes.pop(), practical_pp=plan["practical_pp"], means=means,
                effects=effects, health_failures=failures, diagnostics=diagnostics,
                matched_resets=sum(row["resets"] for row in rows), matched_steps=sum(row["steps"] for row in rows),
                seed_results=rows, **({"qualification": {"passes": all(row["passes"] for row in gates),
                                                       "seeds": gates}} if gates else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=Path("configs/revision/cifar100_5plus1_replay_ties.json"))
    parser.add_argument("--base-plan", type=Path, default=Path("configs/revision/cifar100_5plus1_replay.json"))
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--seed", type=int)
    phase.add_argument("--audit", action="store_true")
    parser.add_argument("--arm", choices=("full", *REPLAY_ARMS, *GATE_ARMS))
    args = parser.parse_args()
    plan, digest = read_study(args.plan, args.base_plan)
    if args.audit:
        result = audit(args.root, plan, digest)
        write_json(args.root / "audit.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    elif args.seed in plan["seeds"] and args.arm is not None:
        if args.arm in GATE_ARMS and args.seed not in plan.get("gate_seeds", []):
            parser.error("The seed is outside the frozen qualification subset")
        train_arm(args.root, args.seed, args.arm, plan, digest, args.train, args.test)
    else:
        parser.error("Training requires a declared seed and an arm")


if __name__ == "__main__":
    main()
