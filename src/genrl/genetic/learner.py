"""High-level genetic-algorithm learner with a fastai-style ``fit`` API."""

from __future__ import annotations

from typing import Callable

import numpy as np

from genrl.core.callback import Callback
from genrl.core.learner import Learner
from genrl.genetic.operators import (
    CROSSOVER_OPS,
    gaussian_mutation,
    roulette_selection,
    tournament_selection,
)
from genrl.genetic.population import Population

FitnessFn = Callable[[np.ndarray], float]
SelectionFn = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


class GALearner(Learner):
    """Evolve real-valued genomes to maximise a fitness function.

    Example:
        >>> import numpy as np
        >>> learn = GALearner(lambda g: -np.sum(g ** 2), n_genes=5, pop_size=50, seed=0)
        >>> _ = learn.fit(20)
        >>> best_genome, best_fit = learn.best

    Args:
        fitness: Callable mapping a genome ``(n_genes,)`` to a scalar to be
            *maximised*.
        n_genes: Number of genes per genome.
        pop_size: Number of individuals in the population.
        bounds: ``(low, high)`` range for initialisation and mutation clipping.
        selection: ``"tournament"``, ``"roulette"`` or a custom callable.
        crossover: ``"one_point"``, ``"uniform"`` or a custom callable.
        crossover_rate: Probability of recombining a pair of parents.
        mutation_rate: Per-gene probability of Gaussian mutation.
        mutation_sigma: Standard deviation of the Gaussian mutation noise.
        elitism: Number of best genomes copied unchanged into the next gen.
        tournament_size: Contestants per tournament (tournament selection only).
        seed: Optional RNG seed for reproducibility.
        callbacks: Optional list of callbacks.
    """

    def __init__(
        self,
        fitness: FitnessFn,
        n_genes: int,
        pop_size: int = 100,
        bounds: tuple[float, float] = (-1.0, 1.0),
        selection: str = "tournament",
        crossover: str = "one_point",
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.1,
        mutation_sigma: float = 0.1,
        elitism: int = 1,
        tournament_size: int = 3,
        seed: int | None = None,
        callbacks: list[Callback] | None = None,
    ) -> None:
        super().__init__(callbacks=callbacks)
        if pop_size < 2:
            raise ValueError("pop_size must be at least 2.")
        if not 0 <= elitism < pop_size:
            raise ValueError("elitism must be in [0, pop_size).")
        self.fitness_fn = fitness
        self.n_genes = n_genes
        self.pop_size = pop_size
        self.bounds = bounds
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elitism = elitism
        self.tournament_size = tournament_size
        self.rng = np.random.default_rng(seed)

        self._select = self._resolve_selection(selection)
        self._crossover = self._resolve_crossover(crossover)

        self.population = Population.random(pop_size, n_genes, bounds, self.rng)
        self.best_genome: np.ndarray | None = None
        self.best_fitness: float = -np.inf

    # -- operator resolution -------------------------------------------------
    def _resolve_selection(self, selection: str | SelectionFn) -> SelectionFn:
        if callable(selection):
            return selection
        if selection == "tournament":
            def select_tournament(
                genomes: np.ndarray, fit: np.ndarray, n: int
            ) -> np.ndarray:
                return tournament_selection(
                    genomes, fit, n, self.rng, self.tournament_size
                )
            return select_tournament
        if selection == "roulette":
            def select_roulette(
                genomes: np.ndarray, fit: np.ndarray, n: int
            ) -> np.ndarray:
                return roulette_selection(genomes, fit, n, self.rng)
            return select_roulette
        raise ValueError(
            f"Unknown selection '{selection}'. Options: ['tournament', 'roulette']"
        )

    def _resolve_crossover(self, crossover: str | Callable) -> Callable:
        if callable(crossover):
            return crossover
        if crossover not in CROSSOVER_OPS:
            raise ValueError(
                f"Unknown crossover '{crossover}'. Options: {list(CROSSOVER_OPS)}"
            )
        op = CROSSOVER_OPS[crossover]

        def cross(parents: np.ndarray) -> np.ndarray:
            return op(parents, self.rng, self.crossover_rate)
        return cross

    # -- evaluation ----------------------------------------------------------
    def evaluate(self, population: Population) -> np.ndarray:
        fitness = np.array(
            [self.fitness_fn(g) for g in population.genomes], dtype=np.float64
        )
        population.fitness = fitness
        return fitness

    # -- one generation ------------------------------------------------------
    def run_epoch(self) -> dict[str, float]:
        fitness = self.evaluate(self.population)

        gen_best_idx = int(np.argmax(fitness))
        gen_best_fit = float(fitness[gen_best_idx])
        if gen_best_fit > self.best_fitness:
            self.best_fitness = gen_best_fit
            self.best_genome = self.population.genomes[gen_best_idx].copy()

        # Elitism: carry over the top genomes unchanged.
        elite_idx = np.argsort(fitness)[::-1][: self.elitism]
        elites = self.population.genomes[elite_idx].copy()

        n_offspring = self.pop_size - self.elitism
        parents = self._select(self.population.genomes, fitness, n_offspring)
        offspring = self._crossover(parents)
        offspring = gaussian_mutation(
            offspring,
            self.rng,
            self.mutation_rate,
            self.mutation_sigma,
            self.bounds,
        )

        new_genomes = np.vstack([elites, offspring]) if self.elitism else offspring
        self.population = Population(genomes=new_genomes)

        return {
            "best_fitness": self.best_fitness,
            "gen_best_fitness": gen_best_fit,
            "mean_fitness": float(np.mean(fitness)),
        }

    def fit(self, generations: int) -> GALearner:
        """Evolve the population for ``generations`` generations."""
        super().fit(generations)
        return self

    @property
    def best(self) -> tuple[np.ndarray, float]:
        """Return the best genome found so far and its fitness."""
        if self.best_genome is None:
            raise ValueError("Call fit() before accessing the best genome.")
        return self.best_genome.copy(), self.best_fitness
