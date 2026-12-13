"""Calibrate and compare the CIFAR-100 fuzzy, age-only and SNR decision rules."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts.revision_cifar_gate import images
from scripts.revision_cifar_methods import run, test_images
from scripts.revision_cifar_methods_report import summarize_arm, summarize_contrast
from scripts.revision_cifar_replay import event_grid, load_arm, write_json
from scripts.revision_cifar_replay_ties import load_donor, train_arm as train_replay_arm, verify_arm

ARMS = ("full", "age", "recovery")
METRICS = ("early_accuracy_pct", "final_accuracy_pct")
DOSE_FIELDS = ("resets_by_layer", "late_hard_resets_by_layer")
BASE_PLAN = Path("configs/revision/cifar100_5plus1_replay.json")
PLAN = Path("configs/revision/cifar100_5plus1_fuzzy_age.json")


def read_plan(path, base_path):
    raw, base = path.read_bytes(), base_path.read_bytes()
    study = json.loads(raw)
    if study["base_plan_sha256"] != hashlib.sha256(base).hexdigest():
        raise ValueError("The base protocol differs from the frozen design")
    plan = {**json.loads(base), **study}
    calibration, evaluation = plan["calibration_seeds"], plan["evaluation_seeds"]
    cohort = calibration + evaluation
    if (not calibration or len(evaluation) < 2 or len(cohort) != len(set(cohort))
            or set(cohort) & set(plan["seeds"])):
        raise ValueError("The calibration and evaluation cohorts must be distinct")
    return plan, hashlib.sha256(raw).hexdigest()


def artifact(root, seed, arm, calibration_setting=None):
    suffix = f"-{calibration_setting:g}" if calibration_setting is not None else ""
    return root / f"s{seed}" / f"{arm}{suffix}.json"


def study_metrics(path, seed, arm, setting, plan, digest, *, split):
    data, records, samples = load_arm(path, seed, arm, plan, digest, split=split)
    controls = {"setting": setting, "boost": plan["recovery_boost"], "steps": plan["recovery_steps"]}
    if data["policy_controls"] != controls:
        raise ValueError(f"Different policy settings in {path}")
    event_grid(data, plan, allow_empty=True)
    return summarize_arm(records, data["reset_counts"], plan["benchmark"]), samples, data["torch_version"]


def pooled_counts(rows):
    return {field: [sum(layer) for layer in zip(*(row[field] for row in rows), strict=True)]
            for field in DOSE_FIELDS}


def relative_dose(candidate, target):
    return {field: ((sum(candidate[field]) - sum(target[field])) / sum(target[field])
                    if sum(target[field]) else None)
            for field in DOSE_FIELDS}


def worst_dose_gap(gaps):
    return max(abs(value) if value is not None else float("inf") for value in gaps.values())


def calibration(root, plan, digest):
    def measure(arm, setting):
        rows = [study_metrics(artifact(root, seed, arm, setting), seed, arm, setting, plan, digest,
                              split="validation")[0] for seed in plan["calibration_seeds"]]
        counts = pooled_counts(rows)
        return dict(setting=setting, counts=counts)

    full = measure("full", plan["settings"]["full"][0])
    options = {"full": [full]}
    selected = {"full": full["setting"]}
    for arm in ARMS[1:]:
        default, *alternatives = plan["settings"][arm]
        candidates = [measure(arm, default)]
        candidates[0]["relative"] = relative_dose(candidates[0]["counts"], full["counts"])
        if worst_dose_gap(candidates[0]["relative"]) > plan["dose_relative_tolerance"]:
            for setting in alternatives:
                paths = [artifact(root, seed, arm, setting) for seed in plan["calibration_seeds"]]
                if not all(path.exists() for path in paths):
                    return None, [(seed, arm, value) for value in alternatives
                                  for seed in plan["calibration_seeds"]
                                  if not artifact(root, seed, arm, value).exists()]
                item = measure(arm, setting)
                item["relative"] = relative_dose(item["counts"], full["counts"])
                candidates.append(item)
        options[arm] = candidates
        selected[arm] = min(candidates, key=lambda row: worst_dose_gap(row["relative"]))["setting"]
    return dict(plan_sha256=digest, chosen=selected, measured=options), []


def checked_calibration(root, plan, digest):
    expected, pending = calibration(root, plan, digest)
    if pending or json.loads((root / "calibration.json").read_text()) != expected:
        raise ValueError("Frozen calibration differs from the recorded count-only study")
    return expected["chosen"]


def train_arm(root, seed, arm, setting, plan, digest, train_path, test_path, *, selected_settings=None,
              record_age_shadow=False):
    if seed in plan["calibration_seeds"] and setting in plan["settings"][arm]:
        target, split = artifact(root, seed, arm, setting), "validation"
    elif seed in plan["evaluation_seeds"] and setting is None:
        target, split = artifact(root, seed, arm), "test"
        settings = checked_calibration(root, plan, digest) if selected_settings is None else selected_settings
        setting = settings[arm]
    else:
        raise ValueError("Use a declared calibration setting or a seed from the fixed evaluation cohort")
    target.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = target.with_suffix(".pt")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = target.with_suffix(".pending")
        path = target
        if not target.exists():
            test = test_images(test_path, plan["test_md5"]) if split == "test" else None
            runtime_plan = dict(plan)
            if arm == "age":
                runtime_plan["age_only_gain"] = setting
            elif arm == "recovery":
                runtime_plan["recovery_snr_eta"] = setting
            result = run(images(train_path), test, seed, arm, runtime_plan, record_reset_events=True,
                         checkpoint=(checkpoint, (digest, seed, arm, setting, split)),
                         record_age_shadow=record_age_shadow)
            result.update(plan_sha256=digest, policy_controls=dict(
                setting=setting, boost=plan["recovery_boost"], steps=plan["recovery_steps"]))
            write_json(pending, result)
            path = pending
        study_metrics(path, seed, arm, setting, plan, digest, split=split)
        if path == pending:
            pending.replace(target)
        checkpoint.unlink(missing_ok=True)
    print(f"COMPLETE seed={seed} arm={arm} setting={setting:g}", flush=True)


def audit(root, plan, digest):
    settings = checked_calibration(root, plan, digest)
    rows, runtimes = [], set()
    for seed in plan["evaluation_seeds"]:
        arms, reference = {}, None
        for arm in ARMS:
            outcome, samples, runtime = study_metrics(artifact(root, seed, arm), seed, arm, settings[arm],
                                                      plan, digest, split="test")
            if reference is not None and samples != reference:
                raise ValueError(f"Different training minibatches or test samples at {seed}, {arm}")
            reference = samples
            arms[arm] = outcome
            runtimes.add(runtime)
        rows.append(dict(seed=seed, arms=arms))
    if len(runtimes) != 1:
        raise ValueError("Evaluation runtimes differ")
    alpha = (1 - plan["family_confidence"]) / (len(ARMS) - 1)
    effects = {arm: {metric: summarize_contrast(rows, arm, metric, 1 - alpha if index == 0 else 0.95)
                     for index, metric in enumerate(METRICS)} for arm in ARMS[1:]}
    means = {arm: {metric: mean(row["arms"][arm][metric] for row in rows) for metric in METRICS} for arm in ARMS}
    counts = {arm: pooled_counts([row["arms"][arm] for row in rows]) for arm in ARMS}
    relative = {arm: relative_dose(counts[arm], counts["full"]) for arm in ARMS[1:]}
    matched = {arm: worst_dose_gap(gaps) <= plan["dose_relative_tolerance"] for arm, gaps in relative.items()}
    unhealthy = {arm: [row["seed"] for row in rows if not row["arms"][arm]["healthy"]] for arm in ARMS}
    practical = {arm: (matched[arm] and not unhealthy["full"] and not unhealthy[arm]
                       and effects[arm][METRICS[0]]["lower_pp"] > plan["practical_pp"]) for arm in ARMS[1:]}
    return dict(plan_sha256=digest, runtime=runtimes.pop(), settings=settings, means=means, fuzzy_minus=effects,
                pooled_counts=counts, dose_relative_to_fuzzy=relative, dose_within_tolerance=matched,
                unhealthy_seeds=unhealthy, practical_superiority=practical, seed_results=rows)


def matched_snr(root, plan, digest):
    settings = checked_calibration(root, plan, digest)
    rows = []
    matched_resets = 0
    matched_steps = 0
    for seed in plan["evaluation_seeds"]:
        directory = root / f"s{seed}"
        donor, samples, schedule, manifest = load_donor(directory, seed, plan, digest)
        if json.loads(manifest.read_text()) != schedule:
            raise ValueError(f"Manifest differs from the original Fuzzy trajectory at {seed}")
        full, _, _ = study_metrics(directory / "full.json", seed, "full", settings["full"], plan,
                                   digest, split="test")
        ranked, _ = verify_arm(directory / "replay_snr.json", seed, "replay_snr", donor, samples, schedule,
                               manifest, plan, digest)
        rows.append(dict(seed=seed, arms={"full": full, "replay_snr": ranked}))
        matched_resets += schedule["total_resets"]
        matched_steps += len(schedule["events"])
    effects = {metric: summarize_contrast(rows, "replay_snr", metric, 0.95) for metric in METRICS}
    means = {arm: {metric: mean(row["arms"][arm][metric] for row in rows) for metric in METRICS}
             for arm in ("full", "replay_snr")}
    return dict(plan_sha256=digest, exploratory=True, matched_resets=matched_resets, matched_steps=matched_steps,
                means=means, fuzzy_minus_ranked=effects, seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--base-plan", type=Path, default=BASE_PLAN)
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--seed", type=int)
    operation.add_argument("--calibrate", action="store_true")
    operation.add_argument("--audit", action="store_true")
    operation.add_argument("--audit-matched-snr", action="store_true")
    parser.add_argument("--arm", choices=(*ARMS, "replay_snr"))
    parser.add_argument("--setting", type=float)
    args = parser.parse_args()
    if (args.seed is None) != (args.arm is None) or (args.seed is None and args.setting is not None):
        parser.error("--seed and --arm go together, with --setting for calibration trajectories")
    plan, digest = read_plan(args.plan, args.base_plan)
    if args.calibrate:
        result, required = calibration(args.root, plan, digest)
        if required:
            print(json.dumps({"required_calibration_runs": required}))
        else:
            write_json(args.root / "calibration.json", result)
            print(json.dumps(result, indent=2))
    elif args.audit:
        result = audit(args.root, plan, digest)
        write_json(args.root / "audit.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    elif args.audit_matched_snr:
        result = matched_snr(args.root, plan, digest)
        write_json(args.root / "matched-snr.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    elif args.arm == "replay_snr":
        if args.setting is not None or args.seed not in plan["evaluation_seeds"]:
            parser.error("The exploratory replay uses the declared evaluation cohort")
        path = artifact(args.root, args.seed, "full")
        study_metrics(path, args.seed, "full", plan["settings"]["full"][0], plan, digest, split="test")
        for arm in ("full", "replay_snr"):
            train_replay_arm(args.root, args.seed, arm, plan, digest, args.train, args.test)
    else:
        train_arm(args.root, args.seed, args.arm, args.setting, plan, digest, args.train, args.test)


if __name__ == "__main__":
    main()
