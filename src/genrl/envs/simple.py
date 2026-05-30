"""Tiny self-contained environments for tests and quick experiments."""

from __future__ import annotations

from typing import Any

import numpy as np

from genrl.envs.base import Box, Discrete


class CorridorEnv:
    """A 1-D corridor where the agent must reach the right-most cell.

    The observation is the one-hot encoded position. Action ``0`` moves left,
    action ``1`` moves right. Reaching the goal yields ``+1`` and terminates the
    episode; every other step yields a small negative reward to encourage
    efficiency. This environment is fully deterministic, which makes it ideal
    for fast, reliable unit tests of the RL learners.
    """

    def __init__(self, length: int = 5, max_steps: int = 50) -> None:
        if length < 2:
            raise ValueError("length must be at least 2.")
        self.length = length
        self.max_steps = max_steps
        self.observation_space = Box(shape=(length,))
        self.action_space = Discrete(2)
        self._pos = 0
        self._steps = 0

    def _obs(self) -> np.ndarray:
        obs = np.zeros(self.length, dtype=np.float32)
        obs[self._pos] = 1.0
        return obs

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self._pos = 0
        self._steps = 0
        return self._obs(), {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if action == 1:
            self._pos = min(self._pos + 1, self.length - 1)
        else:
            self._pos = max(self._pos - 1, 0)
        self._steps += 1

        terminated = self._pos == self.length - 1
        truncated = self._steps >= self.max_steps
        reward = 1.0 if terminated else -0.01
        return self._obs(), reward, terminated, truncated, {}
