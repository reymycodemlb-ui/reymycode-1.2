import numpy as np
import pytest

from genrl import GALearner
from genrl.genetic import (
    Population,
    gaussian_mutation,
    one_point_crossover,
    tournament_selection,
)


def sphere(genome: np.ndarray) -> float:
    """Negated sphere function: maximised at the all-zeros genome."""
    return -float(np.sum(genome**2))


def test_population_random_shape_and_best():
    rng = np.random.default_rng(0)
    pop = Population.random(pop_size=10, n_genes=4, bounds=(-2, 2), rng=rng)
    assert pop.genomes.shape == (10, 4)
    assert pop.size == 10 and pop.n_genes == 4
    with pytest.raises(ValueError):
        pop.best()  # not evaluated yet
    pop.fitness = np.arange(10, dtype=float)
    genome, fit = pop.best()
    assert fit == 9.0
    assert genome.shape == (4,)


def test_tournament_selection_prefers_fit():
    rng = np.random.default_rng(0)
    genomes = np.arange(20, dtype=float).reshape(20, 1)
    fitness = genomes[:, 0]
    selected = tournament_selection(genomes, fitness, n_select=50, rng=rng, tournament_size=5)
    assert selected.shape == (50, 1)
    # With tournaments, the mean of selected should beat the population mean.
    assert selected.mean() > genomes.mean()


def test_crossover_and_mutation_shapes_and_bounds():
    rng = np.random.default_rng(1)
    parents = rng.normal(size=(10, 6))
    children = one_point_crossover(parents, rng, crossover_rate=1.0)
    assert children.shape == parents.shape
    mutated = gaussian_mutation(parents, rng, mutation_rate=1.0, sigma=0.5, bounds=(-1, 1))
    assert mutated.shape == parents.shape
    assert mutated.max() <= 1.0 and mutated.min() >= -1.0


def test_galearner_improves_and_converges():
    learn = GALearner(
        fitness=sphere,
        n_genes=5,
        pop_size=60,
        bounds=(-5, 5),
        mutation_sigma=0.3,
        seed=42,
    )
    learn.fit(generations=80)
    best_genome, best_fit = learn.best
    # Optimum is 0 (fitness 0). We should get close from a random start.
    assert best_fit > -1.0
    assert np.linalg.norm(best_genome) < 1.5
    # best_fitness must be monotonically non-decreasing across generations.
    bests = [h["best_fitness"] for h in learn.history]
    assert all(b2 >= b1 for b1, b2 in zip(bests, bests[1:]))


def test_galearner_roulette_and_uniform_run():
    learn = GALearner(
        fitness=sphere,
        n_genes=3,
        pop_size=30,
        selection="roulette",
        crossover="uniform",
        seed=0,
    )
    learn.fit(generations=10)
    assert len(learn.history) == 10


def test_galearner_validates_args():
    with pytest.raises(ValueError):
        GALearner(sphere, n_genes=3, pop_size=1)
    with pytest.raises(ValueError):
        GALearner(sphere, n_genes=3, pop_size=10, elitism=10)
    with pytest.raises(ValueError):
        GALearner(sphere, n_genes=3, selection="nope").fit(1)
