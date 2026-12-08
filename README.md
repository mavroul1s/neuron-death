# Neuronal inactivity and recycling in continual learning

This is a research project on how neural networks lose the ability to learn as
tasks change. We track hidden units over time and measure how often an exactly
silent unit becomes active again without a reset. We also compare exact silence
with low absolute activity and low activity relative to the rest of the layer.
Those measures can flag different units on the same inputs.

The code includes Fuzzy-RA-SNR (Fuzzy Recovery-Accelerated Self-Normalized
Resets). It uses each unit's firing history to set a reset threshold. A fuzzy
controller adjusts that threshold using inactivity duration and recent gradients.
After a reset, the method briefly amplifies gradients on the unit's outgoing
weights so the new feature can contribute sooner.

## Evidence

In the archived 200-task permuted MNIST component study, Fuzzy-RA-SNR
improved late-task interquartile mean online accuracy over SNR by 0.115
percentage points across five paired seeds. An age-only control and a control
that imported the full policy's reset schedule gave nearly the same point
estimate as the full procedure. A fixed acceleration achieved slightly higher
accuracy with more resets. The reported Fashion-MNIST and CIFAR-10 transfer
intervals include zero.

The revision code includes the recovered rule (`fuzzy_early`) and a small
development-only adjustment (`fuzzy_gradient_zero`). The original rule's age
membership reaches its endpoint at 1.5 times the SNR threshold. The development
variant moves the lower gradient-retention breakpoint from 0.1 to 0.
The abbreviated CIFAR-100 fresh-start experiments are benchmark checks.
They did not establish a suitable loss-of-plasticity setting.

## Run a small experiment

Use Python 3.10 or newer. From the repository root, create an environment,
install the package, and prepare MNIST locally.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/prepare_data.py --dataset mnist --root data
python -m src.train --config configs/revision/smoke.json
```

The two-task smoke run exercises the original rule and recovery, and writes
the task, reset and controller logs under `runs/`. The paired development
runner uses the plan in [development.json](configs/revision/development.json).

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.revision_mnist \
  --arms snr recovery full candidate age fixed75 fixed90 replay_snr replay_random
python -m scripts.revision_results --out runs/revision/report
```

For Fashion-MNIST, use `python scripts/prepare_data.py --dataset fashion_mnist
--root data`, then pass `--dataset fashion` to the development runner. The
optional reference CBP arm uses [Dohare et al.'s reference
checkout](https://github.com/shibhansh/loss-of-plasticity/tree/3138c5556859e0e2918d40f113b40699b6575cfa).
Clone it at that commit and prepend its root to `PYTHONPATH` for `--arms cbp`
or the reference parity test. The separate ResNet timing check also uses
torchvision and the original CIFAR-100 Python train file.

Run the test suite with `python -m pytest`. Five historical byte-integrity
tests require frozen historical snapshots. They reject the active revision
by design, and the same five rejected the public starting checkout. The
preflight loaders still verify exact bytes when run against a matching old
Kaggle ZIP.

- [`src/`](src/) contains training, neuron probes, reset methods, and analysis.
- [`notebooks/`](notebooks/) contains experiment notebooks.
- [`results/`](results/) and [`figures/`](figures/) contain analysis artifacts and plots.

See [LICENSE](LICENSE) for reuse terms.
