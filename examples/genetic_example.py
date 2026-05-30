"""Genetic algorithm example: minimise the Rastrigin function.

Run with::

    python examples/genetic_example.py
"""

import numpy as np

from genrl import GALearner, ProgressLogger
from genrl.callbacks import EarlyStopping


def rastrigin(genome: np.ndarray) -> float:
    """Rastrigin function (global minimum 0 at the origin), negated to maximise."""
    n = genome.shape[0]
    value = 10 * n + np.sum(genome**2 - 10 * np.cos(2 * np.pi * genome))
    return -float(value)


def main() -> None:
    learn = GALearner(
        fitness=rastrigin,
        n_genes=5,
        pop_size=200,
        bounds=(-5.12, 5.12),
        selection="tournament",
        crossover="uniform",
        mutation_rate=0.15,
        mutation_sigma=0.3,
        elitism=2,
        seed=0,
        callbacks=[ProgressLogger(every=20), EarlyStopping("best_fitness", patience=40)],
    )
    learn.fit(generations=300)

    best_genome, best_fitness = learn.best
    print("\nBest fitness:", round(best_fitness, 4))
    print("Best genome :", np.round(best_genome, 3))


if __name__ == "__main__":
    main()
