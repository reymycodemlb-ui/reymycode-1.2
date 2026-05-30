"""Population container for genetic algorithms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Population:
    """A population of real-valued genomes and their (optional) fitness.

    Attributes:
        genomes: Array of shape ``(pop_size, n_genes)``.
        fitness: Array of shape ``(pop_size,)`` or ``None`` if not evaluated.
    """

    genomes: np.ndarray
    fitness: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.genomes = np.asarray(self.genomes, dtype=np.float64)
        if self.genomes.ndim != 2:
            raise ValueError(
                f"genomes must be 2-D (pop_size, n_genes), got shape {self.genomes.shape}"
            )
        if self.fitness is not None:
            self.fitness = np.asarray(self.fitness, dtype=np.float64)
            if self.fitness.shape != (self.size,):
                raise ValueError(
                    f"fitness must have shape ({self.size},), got {self.fitness.shape}"
                )

    @property
    def size(self) -> int:
        return int(self.genomes.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.genomes.shape[1])

    def best(self) -> tuple[np.ndarray, float]:
        """Return the highest-fitness genome and its fitness value."""
        if self.fitness is None:
            raise ValueError("Population has not been evaluated yet.")
        idx = int(np.argmax(self.fitness))
        return self.genomes[idx].copy(), float(self.fitness[idx])

    @classmethod
    def random(
        cls,
        pop_size: int,
        n_genes: int,
        bounds: tuple[float, float] = (-1.0, 1.0),
        rng: np.random.Generator | None = None,
    ) -> Population:
        """Create a population sampled uniformly within ``bounds``."""
        rng = rng or np.random.default_rng()
        low, high = bounds
        genomes = rng.uniform(low, high, size=(pop_size, n_genes))
        return cls(genomes=genomes)
