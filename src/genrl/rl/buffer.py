"""Experience replay buffer for off-policy learners such as DQN."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class Batch:
    """A sampled mini-batch of transitions."""

    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    """Fixed-capacity circular buffer of transitions."""

    def __init__(self, capacity: int, rng: np.random.Generator | None = None) -> None:
        self.capacity = capacity
        self._buffer: deque[tuple] = deque(maxlen=capacity)
        self.rng = rng or np.random.default_rng()

    def __len__(self) -> int:
        return len(self._buffer)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self._buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int) -> Batch:
        idx = self.rng.integers(0, len(self._buffer), size=batch_size)
        obs, actions, rewards, next_obs, dones = zip(
            *(self._buffer[i] for i in idx)
        )
        return Batch(
            obs=np.asarray(obs, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            next_obs=np.asarray(next_obs, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
        )
