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

## Experiments

The main comparison uses a 200-task permuted MNIST stream. Across five paired
seeds, Fuzzy-RA-SNR improved late-task interquartile mean online accuracy by
0.115 percentage points over SNR. A fixed-acceleration control reached slightly
higher accuracy with about 21% more resets. The replay and age-only controls
leave the separate contribution of the gradient input unresolved. The
Fashion-MNIST and CIFAR-10 comparisons are less conclusive.

## Run a small experiment

Use Python 3.10 or newer. From the repository root, create an environment,
install the package, and prepare MNIST locally.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/prepare_data.py --dataset mnist --root data
python -m src.train --config configs/fuzzy_smoke/fuzzy_smoke_fuzzy_lr0p1_s99.json
```

This four-task smoke run writes logs and a summary under `runs/`. For a full
experiment, select a JSON configuration from [`configs/`](configs/).
Run the test suite with `python -m pytest`.

- [`src/`](src/) contains training, neuron probes, reset methods, and analysis.
- [`notebooks/`](notebooks/) contains experiment notebooks.
- [`results/`](results/) and [`figures/`](figures/) contain analysis artifacts and plots.

See [LICENSE](LICENSE) for reuse terms.
