# genrl

A **fastai-style high-level library** for **Genetic Algorithms (GA)** and
**Reinforcement Learning (RL)**, built from scratch with NumPy (GA) and
PyTorch (RL).

The goal is the same as fastai's: make powerful optimisation accessible behind a
clean, layered API. You get a high-level `Learner` with a `.fit()` loop and a
composable callback system, while still being able to drop down to the
individual operators (selection, crossover, mutation) and networks.

## Installation

```bash
pip install -e ".[dev]"        # development install (tests, lint, gymnasium)
pip install -e .               # runtime only (numpy + torch)
pip install -e ".[gym]"        # add Gymnasium support for real RL envs
```

Requires Python ≥ 3.9.

## Quickstart

### Genetic algorithm (NumPy, from scratch)

Maximise a fitness function — here, the (negated) sphere function whose optimum
is the all-zeros vector:

```python
import numpy as np
from genrl import GALearner, ProgressLogger

def fitness(genome: np.ndarray) -> float:
    return -np.sum(genome ** 2)          # maximised -> optimum at 0

learn = GALearner(
    fitness=fitness,
    n_genes=10,
    pop_size=100,
    selection="tournament",
    crossover="one_point",
    seed=0,
    callbacks=[ProgressLogger(every=10)],
)
learn.fit(generations=50)
best_genome, best_fitness = learn.best
```

### Reinforcement learning (PyTorch)

```python
from genrl import REINFORCELearner, DQNLearner, ProgressLogger
from genrl.envs import CorridorEnv

# Policy gradient on a bundled toy environment (no extra deps):
learn = REINFORCELearner(CorridorEnv(length=6), seed=0,
                         callbacks=[ProgressLogger(every=20)])
learn.fit(episodes=200)

# DQN on CartPole (requires `pip install genrl[gym]`):
learn = DQNLearner("CartPole-v1", seed=0)
learn.fit(episodes=300)
```

> `GALearner.fit` accepts `generations=` and the RL learners accept `episodes=`
> as readable aliases for the underlying `n_epochs` argument.

## Design

The library is organised in layers, mirroring fastai:

| Layer | Module | What it gives you |
|-------|--------|-------------------|
| High level | `genrl.GALearner`, `genrl.REINFORCELearner`, `genrl.DQNLearner` | One-line `.fit()` training |
| Mid level | `genrl.core.Learner`, `genrl.core.Callback` | Custom training loops & callbacks |
| Low level | `genrl.genetic.operators`, `genrl.rl.networks`, `genrl.rl.buffer` | Operators, nets, replay buffer |

### Callbacks

Every learner emits `before_fit`, `before_epoch`, `after_epoch` and `after_fit`
events. Callbacks can read metrics from `learner.metrics` / `learner.history`
and can stop training early by raising `CancelFitException`. Bundled callbacks:

- `ProgressLogger(every=n)` — print metrics every *n* epochs.
- `EarlyStopping(monitor=..., patience=..., mode="max")` — stop when a metric
  plateaus.

## Project layout

```
src/genrl/
  core/       # Learner loop + callback system
  genetic/    # Population, operators, GALearner (NumPy)
  rl/         # networks, replay buffer, REINFORCE, DQN (PyTorch)
  envs/       # spaces, CorridorEnv, optional Gymnasium wrapper
  callbacks/  # logging, early stopping
examples/     # runnable GA and RL scripts
tests/        # pytest suite
```

## Development

```bash
ruff check .          # lint
mypy                  # type-check
pytest                # run the test suite
```

## License

MIT — see [LICENSE](LICENSE).
