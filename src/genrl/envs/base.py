"""Minimal environment interface, compatible with the Gymnasium API.

Environments expose ``reset`` and ``step`` with the same signatures used by
Gymnasium so that genrl learners work both with the bundled toy environments
and with real Gymnasium environments (via :class:`GymEnv`).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


class Discrete:
    """A discrete action/observation space with ``n`` elements."""

    def __init__(self, n: int) -> None:
        self.n = n

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(0, self.n))


class Box:
    """A continuous observation space described by its shape."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


@runtime_checkable
class Env(Protocol):
    """Structural type implemented by every environment used in genrl."""

    observation_space: Box
    action_space: Discrete

    def reset(self, seed: int | None = ...) -> tuple[np.ndarray, dict[str, Any]]:
        ...

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        ...
