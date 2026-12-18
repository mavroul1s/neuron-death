# Rethinking the Evaluation of Neuron Recycling in Continual Learning: The Role of Timing and Training History

**Research code accompanying the manuscript by Nikolaos Mavros and Kostas Kolomvatsos, University of Thessaly.**

Does the same neuron selector win when the reset schedule changes? We compare a ranking based on Self-Normalized Resets (SNR) with uniform selection and also test a ranking based on Recycling Dormant Neurons (ReDo). A separate network running Fuzzy Recovery-Accelerated Self-Normalized Resets (Fuzzy-RA-SNR) supplies reset times and counts. Each replay chooses its own units and must fill every quota.

[Experiments](#experiment-map) · [Setup](#setup) · [Training](#run-all-eight-studies) · [Results](#read-the-results) · [Troubleshooting](#troubleshooting)

## What changes the answer?

On 48 Permuted Fashion-MNIST streams, the ranking's mean early accuracy relative to uniform selection depended on both timing and tie handling. Positive differences favor the ranking. Values are percentage points.

| How equal scores are resolved | Recorded schedule | Periodic schedule |
|---|---:|---:|
| By neuron index throughout | +0.85 | −0.80 |
| Randomly throughout | +0.86 | +0.24 |

Changing only the current tie rule after an index-ordered history changed the schedule effect by **+0.028** points (paired 95% interval [0.005, 0.051]). Changing earlier history under a common randomized current rule contributed **+0.995** [0.688, 1.301]. Omitting the first score reduced the latter estimate to +0.479. On the main CIFAR-100 cohort the effect of randomizing ties throughout remained uncertain at +0.24 [−0.38, 0.86].

These results concern early learning on the current task under imposed budgets. They leave retention and the comparative performance of autonomous recycling policies open.

## Experiment map

The [study revision](https://github.com/mavroul1s/neuron-death/tree/ed0128ec7a76ce4d1624393257ab140b4a5b0eb6) contains the training code. All paths below are relative to the repository root. Each linked JSON file fixes the design. Output directories are under `runs/revision/`.

| Study and plan | Question | Evaluation seeds | Requires | Output directory |
|---|---|---|---|---|
| [A](configs/revision/cifar100_superclass_schedule.json) | CIFAR-100, recorded vs periodic timing | 561–576 | CIFAR qualification | `cifar100-superclass-schedule` |
| [B1](configs/revision/fashion_selector_schedule.json) | Permuted Fashion-MNIST, same comparison | 611–658 | Fashion qualification | `fashion-selector-timing` |
| [B2](configs/revision/fashion_checkpoint_extension.json) | Move resets within scoring intervals and measure disruption | 611–658 | B1 | `fashion-checkpoint-extension` |
| [C](configs/revision/cifar100_checkpoint_matched_schedule.json) | CIFAR-100, match cumulative counts at each score | 701–748 | CIFAR qualification | `cifar100-checkpoint-matched-schedule` |
| [D](configs/revision/cifar100_redo_schedule.json) | CIFAR-100, change the ranking to ReDo | 701–748 | C | `cifar100-redo-schedule` |
| [Fashion ties](configs/revision/fashion_random_ties.json) | Randomize exact SNR ties on three schedules | 611–658 | B2 | `fashion-random-ties` |
| [CIFAR ties](configs/revision/cifar100_schedule_random_ties.json) | Test tie handling on both CIFAR cohorts | 701–748 and 561–576 | A, C, D | `cifar100-schedule-random-ties` |
| [Task boundary](configs/revision/fashion_tie_history.json) | Switch tie handling at task entry | 611–658 | Fashion ties | `fashion-tie-history` |

There are 112 distinct evaluation seeds and 1,056 full replay trajectories. The 3,840 single-task branches reuse the 48 Fashion-MNIST streams. Count each stream once per paired contrast.

## Setup

Use Linux, Bash, Git, curl, tar and Python 3.12. The runners use POSIX file locking. The reference runs used Python 3.12.16 and single-threaded CPU training. Use a fresh checkout for a new replication. The large historical Git LFS results are unnecessary for these studies.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/mavroul1s/neuron-death.git
cd neuron-death
# Optional for an exact checkout of the training source
# git switch --detach ed0128ec7a76ce4d1624393257ab140b4a5b0eb6
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 pandas==2.2.3 pyarrow==18.1.0 scipy==1.17.1
python -m pip install -e '.[dev]'
python -m pip check
```

### Reference optimizer and tests

The CIFAR models use AdamGnT from the [Continual Backprop reference implementation](https://github.com/shibhansh/loss-of-plasticity/tree/3138c5556859e0e2918d40f113b40699b6575cfa). Keep the checkout intact, including its Git metadata. The loader verifies its commit and tracked files.

```bash
mkdir -p runs/revision
git clone https://github.com/shibhansh/loss-of-plasticity.git runs/revision/reference-cbp
git -C runs/revision/reference-cbp checkout --detach 3138c5556859e0e2918d40f113b40699b6575cfa
export PYTHONPATH="$PWD/runs/revision/reference-cbp${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'from scripts.revision_cifar_cnn_cbp import _reference_classes; print(_reference_classes())'
python -m pytest -o addopts="" -q -rs tests/test_revision*.py tests/test_fuzzy_threshold.py
```

Expect 71 passing tests at the study revision with the reference available. These tests exercise the implementation without a full training run. In a new shell, reactivate the environment and repeat the two export commands.

### Prepare the datasets

Use [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) and the [CIFAR-100 Python distribution](https://www.cs.toronto.edu/~kriz/cifar.html). The local download utility supports Fashion-MNIST. CIFAR-100 needs the original Python train and test files. Leave both filenames extensionless.

```bash
set -e
mkdir -p data/cifar100
python -m scripts.prepare_data --dataset fashion_mnist --root data
curl -fL --retry 3 https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -o data/cifar-100-python.tar.gz
tar -xzf data/cifar-100-python.tar.gz -C data/cifar100 --strip-components=1 \
    cifar-100-python/train cifar-100-python/test
sha256sum --check <<'HASHES'
735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b  data/cifar100/train
4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864  data/cifar100/test
c8be4863163984bb4dc83fc5142e8b370558c223ccfa5be27f42aa85ca09d6e0  data/fashion_mnist.npz
HASHES
```

Check all three hashes before training. The Fashion plan pins the compressed archive itself. Compression library differences can change its hash even when the arrays match.

## Run all eight studies

Run the following Bash block from the repository root, or save it as a script and run it with Bash in the activated environment. It uses the original seed ranges. A full run trains hundreds of networks. Start with the tests above if you only need an installation check.

The first two qualification procedures compare continuous training with fresh starts on separate validation streams. A failed gate stops the script. Keep the donor before its replays and each audit before its dependent studies. For Fashion-MNIST alone run B1, B2, Fashion ties and Task boundary. For CIFAR-100 alone run A, C, D and CIFAR ties.

```bash
set -e

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# A. Qualify CIFAR-100 and train the donor and four matched arms
for seed in {551..553}; do
    for arm in continuous fresh; do
        python -m scripts.revision_cifar_schedule --seed "$seed" --arm "$arm"
    done
done
python -m scripts.revision_cifar_schedule --qualify
for seed in {561..576}; do
    for arm in full fuzzy_snr fuzzy_random periodic_snr periodic_random; do
        python -m scripts.revision_cifar_schedule --seed "$seed" --arm "$arm"
    done
done
python -m scripts.revision_cifar_schedule --audit

# B1. Qualify Fashion-MNIST and run the paired comparison
for seed in {601..603}; do
    python -m scripts.revision_fashion_schedule --seed "$seed"
done
python -m scripts.revision_fashion_schedule --qualify
for seed in {611..658}; do
    python -m scripts.revision_fashion_schedule --seed "$seed"
done
python -m scripts.revision_fashion_schedule --audit

# B2. Redistribute within scoring intervals and measure pre/post-reset accuracy
for seed in {611..658}; do
    python -m scripts.revision_fashion_checkpoint --seed "$seed"
done
python -m scripts.revision_fashion_checkpoint_audit

# C. Match counts at CIFAR-100 checkpoints
for seed in {701..748}; do
    python -m scripts.revision_cifar_checkpoint_schedule --seed "$seed"
done
python -m scripts.revision_cifar_checkpoint_schedule --audit

# D. Compare the ReDo-based ranking with uniform selection
for seed in {701..748}; do
    python -m scripts.revision_cifar_redo_schedule --seed "$seed"
done
python -m scripts.revision_cifar_redo_schedule --audit

# Fashion ties. Replay all three schedules with randomized ties
for seed in {611..658}; do
    python -m scripts.revision_fashion_random_ties --seed "$seed"
done
python -m scripts.revision_fashion_random_ties_audit

# CIFAR ties. Keep the main and original cohorts separate
for seed in {701..748} {561..576}; do
    python -m scripts.revision_cifar_schedule_random_ties --seed "$seed"
done
python -m scripts.revision_cifar_schedule_random_ties_audit

# Task boundary. Cross two schedules with two prior tie rules
for seed in {611..658}; do
    for schedule in fuzzy periodic; do
        for history in I R; do
            python -m scripts.revision_fashion_tie_history "$seed" "$schedule" "$history"
        done
    done
done
python -m scripts.revision_fashion_tie_history_audit
```

## Read the results

Each qualification writes `qualification.json` in its study directory. Each completed study writes `audit.json` alongside the per-seed records. The following example reads the task-boundary result in Table 11.

```bash
python - <<'PY'
from pathlib import Path
import json

root = Path("runs/revision")
report = json.loads((root / "fashion-tie-history/audit.json").read_text())
print(report["n_seeds"], report["decision"])
effects = report["outcomes"]["post_early"]["periodic_minus_donor"]
for key in ("current_after_I", "history_with_R", "total"):
    row = effects[key]
    print(key, *(round(row[k], 3) for k in ("mean_pp", "lower_pp", "upper_pp")))
PY
```

Expected output from the reference records, in percentage points with paired 95% interval limits:

```text
48 practically_small
current_after_I 0.028 0.005 0.051
history_with_R 0.995 0.688 1.301
total 1.023 0.713 1.333
```

- **Endpoints.** Fashion-MNIST averages updates 13, 31 and 62 on tasks 81–100. CIFAR-100 averages updates 50, 125 and 250 on tasks 16–20 with all 100 outputs competing. End-of-task scores use updates 125 and 500 respectively.
- **Schedule effect.** Subtract the ranking's advantage over uniform on the recorded schedule from its advantage on the alternative schedule. Negative values mean the ranking loses ground. With index ties, the B1 periodic effect is −1.65 points [−2.00, −1.29]. With randomized ties it is −0.62 [−0.92, −0.32].
- **Task boundary.** I means index order and R means randomized exact ties. The first letter denotes prior tasks and the second denotes the current task. The primary comparison measures IR minus II on periodic timing less the same change on recorded timing. The descriptive history term compares RR with IR. Branches end after one task.
- **Interpretation.** The planned practical margin is ±0.5 points. An inconclusive decision can be a valid result. See the individual plans for the reversal criterion and other study-specific decisions.

### Verify archived measurements without training

The manuscript's **Online Resource 1** (`ESM_1.zip`) is distributed separately. It contains the archived counts, audits and plotting scripts. A Git checkout alone does not include that archive, raw training logs or datasets. If you have the supplement, extract it into a separate directory and run these commands from its root using the activated Python environment.

```bash
set -e
python -m pip install matplotlib==3.11.2
sha256sum --check SHA256SUMS
python verify.py
python supplement/analyze.py
python supplement/ties.py
python supplement/history.py
python supplement/boundary_checks.py
```

After dependencies are installed these checks run offline. The plotting scripts write PDFs in `supplement/`. The boundary checks reproduce the post hoc counts of changes in the leading selector and the analysis omitting update 13. For a fresh replication, use the audit commands in the training block on your own records. Keep them separate from the archived reference files.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Two optimizer tests skipped or an import of `lop` fails | Activate the environment, repeat the reference export from the repository root and verify the checkout with `git -C runs/revision/reference-cbp rev-parse HEAD`. |
| Qualification fails | Inspect the validation gaps and health checks in the corresponding qualification file. Stop before the official test cohort. |
| A parent study or digest check fails | Check the pinned source, data hashes, CPU build, versions and preceding audit. B2, Fashion ties and Task boundary depend on exact parent hashes. Keep differing records and investigate before continuing. |
| A job was interrupted | Repeat its original command with the same inputs. Keep its checkpoints and completed records together. Avoid two workers writing the same seed and condition. Rerun the study audit after all seeds finish. |
| Historical integrity tests fail in the full suite | Five legacy checks expect frozen source snapshots. Run the focused suite above for these studies. Use the matching historical archive for snapshot verification. |

## Earlier experiments

The original work tracked exact silence, low activity and spontaneous reactivation. The following optional **two-task MNIST smoke test** exercises the earlier controller and recovery code. It is separate from the eight manuscript studies.

```bash
python -m scripts.prepare_data --dataset mnist --root data
python -m src.train --config configs/revision/smoke.json
```

For the earlier [paired development study](configs/revision/development.json), prepare MNIST as above and run:

```bash
python -m scripts.revision_mnist --arms snr recovery full candidate age fixed75 fixed90 replay_snr replay_random
python -m scripts.revision_results --out runs/revision/report
```

For its Fashion-MNIST variant, prepare the Fashion cache and add `--dataset fashion` to the development runner. Earlier [notebooks](notebooks/), [results](results/) and [figures](figures/) are retained for context. Some historical result files require Git LFS.

See [LICENSE](LICENSE) for reuse terms.
