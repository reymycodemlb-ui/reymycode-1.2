"""Shared scaffolding for reinforcement-learning learners."""

from __future__ import annotations

import numpy as np
import torch

from genrl.core.callback import Callback
from genrl.core.learner import Learner
from genrl.envs.base import Box, Discrete, Env


class RLLearner(Learner):
    """Base class handling env resolution, seeding and device placement.

    ``env`` may be a Gymnasium id (e.g. ``"CartPole-v1"``) or any object that
    implements the :class:`~genrl.envs.base.Env` protocol.
    """

    def __init__(
        self,
        env: str | Env,
        gamma: float = 0.99,
        hidden_sizes: tuple[int, ...] = (64, 64),
        lr: float = 1e-3,
        seed: int | None = None,
        device: str | None = None,
        callbacks: list[Callback] | None = None,
    ) -> None:
        super().__init__(callbacks=callbacks)
        self.env = self._resolve_env(env)
        self.gamma = gamma
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.seed = seed
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)

        if not isinstance(self.env.observation_space, Box):
            raise TypeError("RL learners require a Box observation space.")
        if not isinstance(self.env.action_space, Discrete):
            raise TypeError("RL learners require a Discrete action space.")
        self.obs_dim = int(np.prod(self.env.observation_space.shape))
        self.n_actions = self.env.action_space.n
        self._reset_env_seeded = False

    @staticmethod
    def _resolve_env(env: str | Env) -> Env:
        if isinstance(env, str):
            from genrl.envs.gym_wrapper import GymEnv

            return GymEnv(env)
        return env

    def reset_env(self) -> np.ndarray:
        """Reset the environment, seeding it once for reproducibility."""
        if self.seed is not None and not self._reset_env_seeded:
            obs, _ = self.env.reset(seed=self.seed)
            self._reset_env_seeded = True
        else:
            obs, _ = self.env.reset()
        return np.asarray(obs, dtype=np.float32)

    def to_tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def fit(self, episodes: int) -> RLLearner:
        """Train the agent for ``episodes`` episodes (one episode per epoch)."""
        super().fit(episodes)
        return self
