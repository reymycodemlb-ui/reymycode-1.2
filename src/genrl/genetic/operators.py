"""Genetic operators: selection, crossover and mutation.

All operators are plain NumPy functions so they can be composed or replaced
without touching the learner. Selection operators assume fitness is to be
*maximised*.
"""

from __future__ import annotations

import numpy as np


def tournament_selection(
    genomes: np.ndarray,
    fitness: np.ndarray,
    n_select: int,
    rng: np.random.Generator,
    tournament_size: int = 3,
) -> np.ndarray:
    """Select ``n_select`` parents via repeated tournaments.

    For each slot, ``tournament_size`` individuals are drawn at random and the
    fittest is chosen. Returns an array of shape ``(n_select, n_genes)``.
    """
    pop_size = genomes.shape[0]
    contestants = rng.integers(0, pop_size, size=(n_select, tournament_size))
    contestant_fitness = fitness[contestants]
    winners = contestants[np.arange(n_select), np.argmax(contestant_fitness, axis=1)]
    return genomes[winners].copy()


def roulette_selection(
    genomes: np.ndarray,
    fitness: np.ndarray,
    n_select: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fitness-proportionate selection.

    Fitness is shifted to be non-negative before computing probabilities so the
    operator also works with negative fitness values.
    """
    shifted = fitness - fitness.min()
    total = shifted.sum()
    if total <= 0:
        probs = np.full(genomes.shape[0], 1.0 / genomes.shape[0])
    else:
        probs = shifted / total
    idx = rng.choice(genomes.shape[0], size=n_select, p=probs)
    return genomes[idx].copy()


def one_point_crossover(
    parents: np.ndarray,
    rng: np.random.Generator,
    crossover_rate: float = 0.9,
) -> np.ndarray:
    """Recombine consecutive pairs of parents with a single crossover point."""
    offspring = parents.copy()
    n_genes = parents.shape[1]
    for i in range(0, parents.shape[0] - 1, 2):
        if n_genes > 1 and rng.random() < crossover_rate:
            point = int(rng.integers(1, n_genes))
            offspring[i, point:], offspring[i + 1, point:] = (
                parents[i + 1, point:].copy(),
                parents[i, point:].copy(),
            )
    return offspring


def uniform_crossover(
    parents: np.ndarray,
    rng: np.random.Generator,
    crossover_rate: float = 0.9,
) -> np.ndarray:
    """Recombine consecutive pairs by swapping each gene independently."""
    offspring = parents.copy()
    for i in range(0, parents.shape[0] - 1, 2):
        if rng.random() < crossover_rate:
            mask = rng.random(parents.shape[1]) < 0.5
            offspring[i, mask] = parents[i + 1, mask]
            offspring[i + 1, mask] = parents[i, mask]
    return offspring


def gaussian_mutation(
    genomes: np.ndarray,
    rng: np.random.Generator,
    mutation_rate: float = 0.1,
    sigma: float = 0.1,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Add Gaussian noise to a random subset of genes.

    Each gene is mutated with probability ``mutation_rate``. If ``bounds`` is
    given, mutated genomes are clipped to ``[low, high]``.
    """
    mutated = genomes.copy()
    mask = rng.random(genomes.shape) < mutation_rate
    noise = rng.normal(0.0, sigma, size=genomes.shape)
    mutated[mask] += noise[mask]
    if bounds is not None:
        mutated = np.clip(mutated, bounds[0], bounds[1])
    return mutated


SELECTION_OPS = {
    "tournament": tournament_selection,
    "roulette": roulette_selection,
}

CROSSOVER_OPS = {
    "one_point": one_point_crossover,
    "uniform": uniform_crossover,
}
