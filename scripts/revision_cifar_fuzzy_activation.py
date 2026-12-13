"""Measure whether the fuzzy gradient input helps more with GELU than ReLU."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.revision_cifar_fuzzy_age import (
    BASE_PLAN, METRICS, artifact, pooled_counts, read_plan, relative_dose,
    study_metrics, train_arm, worst_dose_gap,
)
from scripts.revision_cifar_replay import write_json
from scripts.revision_cifar_replay_ties import load_gate_arm, train_arm as train_gate_arm
from scripts.revision_replay_confirm import paired_effect

PLAN = Path("configs/revision/cifar100_5plus1_fuzzy_activation.json")
ACTIVATIONS = ("relu", "gelu")
ARMS = ("full", "age")
GATES = ("continuous", "fresh")
DEFAULT_GAIN = 0.5


def activation_plan(plan, activation):
    return {**plan, "cnn": {**plan["cnn"], "activation": activation},
            "settings": {"full": [DEFAULT_GAIN], "age": plan["age_gains"]}}


def calibration(root, plan, digest):
    def measure(activation, arm, gain):
        subplan = activation_plan(plan, activation)
        return pooled_counts([
            study_metrics(artifact(root / activation, seed, arm, gain), seed, arm, gain,
                          subplan, digest, split="validation")[0] for seed in plan["calibration_seeds"]
        ])

    target = {activation: measure(activation, "full", DEFAULT_GAIN) for activation in ACTIVATIONS}

    def option(gain):
        counts = {activation: measure(activation, "age", gain) for activation in ACTIVATIONS}
        gaps = {activation: relative_dose(counts[activation], target[activation]) for activation in ACTIVATIONS}
        return dict(gain=gain, counts=counts, relative=gaps)

    def max_gap(option):
        return max(worst_dose_gap(gaps) for gaps in option["relative"].values())

    candidates = [option(DEFAULT_GAIN)]
    if max_gap(candidates[0]) > plan["dose_relative_tolerance"]:
        gains = [gain for gain in plan["age_gains"] if gain != DEFAULT_GAIN]
        required = [(activation, seed, "age", gain) for activation in ACTIVATIONS
                    for seed in plan["calibration_seeds"] for gain in gains
                    if not artifact(root / activation, seed, "age", gain).exists()]
        if required:
            return dict(required_calibration_runs=required)
        candidates.extend(option(gain) for gain in gains)
    return dict(plan_sha256=digest, chosen={"full": DEFAULT_GAIN, "age": min(candidates, key=max_gap)["gain"]},
                fuzzy_counts=target, age_candidates=candidates)


def checked_settings(root, plan, digest):
    expected = calibration(root, plan, digest)
    if "chosen" not in expected or json.loads((root / "calibration.json").read_text()) != expected:
        raise ValueError("Frozen age gain differs from the count-only calibration")
    return expected["chosen"]


def shadow_counts(path, plan):
    raw = json.loads(path.read_text())
    rows = raw["age_shadow"]
    benchmark = plan["benchmark"]
    if len(rows) != benchmark["tasks"]:
        raise ValueError(f"Incomplete age-only shadow in {path}")
    for layers, resets in zip(rows, raw["reset_counts"], strict=True):
        for (eligible, vetoes), width, reset in zip(layers, plan["widths"], resets, strict=True):
            if (type(eligible) is not int or type(vetoes) is not int
                    or not 0 <= vetoes <= eligible <= width * benchmark["updates_per_task"]
                    or eligible - vetoes != reset):
                raise ValueError(f"Invalid shadow counts in {path}")
    return [
        [sum(rows[task][layer][field] for task in tasks) for field in range(2)]
        for tasks in (range(len(rows)), benchmark["late_hard_tasks_zero_based"])
        for layer in range(len(plan["widths"]))
    ]


def audited_run(root, seed, activation, arm, plan, digest, settings):
    subplan = activation_plan(plan, activation)
    path = artifact(root / activation, seed, arm)
    metrics, identities, runtime = study_metrics(path, seed, arm, settings[arm], subplan, digest, split="test")
    if arm == "full":
        metrics["age_shadow"] = shadow_counts(path, subplan)
    return metrics, identities, runtime


def audit(root, plan, digest):
    settings = checked_settings(root, plan, digest)
    rows, gate = [], []
    runtimes = set()
    for seed in plan["evaluation_seeds"]:
        arms, reference = {}, None
        for activation in ACTIVATIONS:
            arms[activation] = {}
            for arm in ARMS:
                metrics, samples, runtime = audited_run(root, seed, activation, arm, plan, digest, settings)
                if reference is not None and samples != reference:
                    raise ValueError(f"Paired model samples differ at {seed}, {activation}, {arm}")
                arms[activation][arm] = metrics
                reference = samples
                runtimes.add(runtime)
        rows.append(dict(seed=seed, arms=arms))
        if seed in plan["gelu_gate_seeds"]:
            directory = root / "gelu" / f"s{seed}"
            gate_metrics = {}
            for arm in GATES:
                metrics, samples, runtime = load_gate_arm(directory / f"{arm}.json", seed, arm,
                                                          activation_plan(plan, "gelu"), digest)
                if any(reference[task] != value for task, value in samples.items()):
                    raise ValueError(f"Unpaired GELU benchmark check for seed {seed}")
                gate_metrics[arm] = metrics
                runtimes.add(runtime)
            gap = gate_metrics["fresh"][METRICS[0]] - gate_metrics["continuous"][METRICS[0]]
            gate.append(dict(seed=seed, early_gap_pp=gap, arms=gate_metrics,
                             passes=gap > plan["gelu_gate_min_early_gap_pp"]
                             and all(item["healthy"] for item in gate_metrics.values())))
    if len(runtimes) != 1:
        raise ValueError("Evaluation runtimes differ")

    confidence = 1 - (1 - plan["family_confidence"]) / 2
    contrasts = {}
    for index, metric in enumerate(METRICS):
        diffs = {act: [row["arms"][act]["full"][metric] - row["arms"][act]["age"][metric] for row in rows]
                 for act in ACTIVATIONS}
        diffs["gelu_minus_relu"] = [gelu - relu for relu, gelu in zip(diffs["relu"], diffs["gelu"], strict=True)]
        contrasts[metric] = {
            label: dict(**paired_effect(values, confidence if index == 0 and label != "relu" else 0.95),
                        seed_differences_pp=values)
            for label, values in diffs.items()
        }

    def get(activation, arm):
        return [row["arms"][activation][arm] for row in rows]

    means = {act: {arm: {metric: mean(values[metric] for values in get(act, arm)) for metric in METRICS}
                   for arm in ARMS} for act in ACTIVATIONS}
    counts = {act: {arm: pooled_counts(get(act, arm)) for arm in ARMS} for act in ACTIVATIONS}
    dose_gaps = {act: relative_dose(counts[act]["age"], counts[act]["full"]) for act in ACTIVATIONS}
    dose_ok = {act: worst_dose_gap(gaps) <= plan["dose_relative_tolerance"] for act, gaps in dose_gaps.items()}
    unhealthy = {act: {arm: [row["seed"] for row in rows if not row["arms"][act][arm]["healthy"]]
                       for arm in ARMS} for act in ACTIVATIONS}
    shadow = {act: [[sum(indices) for indices in zip(*layer, strict=True)]
                    for layer in zip(*(values["age_shadow"] for values in get(act, "full")), strict=True)]
              for act in ACTIVATIONS}
    healthy = {act: not any(unhealthy[act].values()) for act in ACTIVATIONS}
    early = contrasts[METRICS[0]]
    qualified = len(gate) == len(plan["gelu_gate_seeds"]) and all(row["passes"] for row in gate)
    gelu_benefit = (qualified and dose_ok["gelu"] and healthy["gelu"]
                    and early["gelu"]["lower_pp"] > plan["practical_pp"])
    activation_advantage = (qualified and all(dose_ok.values()) and all(healthy.values())
                            and early["gelu_minus_relu"]["lower_pp"] > 0)
    return dict(plan_sha256=digest, runtime=runtimes.pop(), settings=settings, means=means, contrasts=contrasts,
                pooled_counts=counts, dose_relative_to_fuzzy=dose_gaps, dose_within_tolerance=dose_ok,
                gelu_qualification=gate, unhealthy_seeds=unhealthy, shadow_totals=shadow,
                practical_gelu_benefit=gelu_benefit, larger_effect_with_gelu=activation_advantage, seed_results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--base-plan", type=Path, default=BASE_PLAN)
    parser.add_argument("--train", type=Path, default=Path("data/cifar100/train"))
    parser.add_argument("--test", type=Path, default=Path("data/cifar100/test"))
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--seed", type=int)
    operation.add_argument("--calibrate", action="store_true")
    operation.add_argument("--audit", action="store_true")
    parser.add_argument("--activation", choices=ACTIVATIONS)
    parser.add_argument("--arm", choices=(*ARMS, *GATES))
    parser.add_argument("--gain", type=float)
    args = parser.parse_args()
    if args.seed is not None and (args.activation is None or args.arm is None):
        parser.error("--seed requires --activation and --arm")
    plan, digest = read_plan(args.plan, args.base_plan)
    if args.calibrate:
        result = calibration(args.root, plan, digest)
        if "chosen" in result:
            write_json(args.root / "calibration.json", result)
        print(json.dumps(result, indent=2))
    elif args.audit:
        result = audit(args.root, plan, digest)
        write_json(args.root / "audit.json", result)
        print(json.dumps({key: value for key, value in result.items() if key != "seed_results"}, indent=2))
    else:
        directory = args.root / args.activation
        subplan = activation_plan(plan, args.activation)
        if args.arm in GATES:
            if args.activation != "gelu" or args.seed not in plan["gelu_gate_seeds"] or args.gain is not None:
                parser.error("The benchmark checks use the declared GELU seeds")
            train_gate_arm(directory, args.seed, args.arm, subplan, digest, args.train, args.test)
        else:
            evaluation = args.seed in plan["evaluation_seeds"]
            settings = checked_settings(args.root, plan, digest) if evaluation else None
            train_arm(directory, args.seed, args.arm, args.gain, subplan, digest, args.train, args.test,
                      selected_settings=settings, record_age_shadow=evaluation and args.arm == "full")


if __name__ == "__main__":
    main()
