"""Optional adapter around Gymnasium environments."""

from __future__ import annotations

from typing import Any

import numpy as np

from genrl.envs.base import Box, Discrete


class GymEnv:
    """Wrap a Gymnasium environment to expose genrl's spaces.

    Only discrete-action environments are supported (matching the bundled
    learners). ``gymnasium`` is an optional dependency; install it with
    ``pip install genrl[gym]``.
    """

    def __init__(self, env_id: str, **kwargs: Any) -> None:
        try:
            import gymnasium as gym
        except ImportError as exc:  # pragma: no cover - exercised only without gym
            raise ImportError(
                "GymEnv requires gymnasium. Install it with `pip install genrl[gym]`."
            ) from exc

        self._env = gym.make(env_id, **kwargs)
        obs_shape = self._env.observation_space.shape
        if obs_shape is None:
            raise ValueError("Only environments with a known observation shape are supported.")
        self.observation_space = Box(shape=tuple(obs_shape))

        action_space = self._env.action_space
        if not hasattr(action_space, "n"):
            raise ValueError("Only discrete-action environments are supported.")
        self.action_space = Discrete(int(action_space.n))

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self._env.step(action)
        return np.asarray(obs, dtype=np.float32), float(reward), terminated, truncated, info

    def close(self) -> None:
        self._env.close()
