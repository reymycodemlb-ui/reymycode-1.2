"""Deep Q-Network (DQN) learner with a target network and replay buffer."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from genrl.core.callback import Callback
from genrl.envs.base import Env
from genrl.rl.base import RLLearner
from genrl.rl.buffer import ReplayBuffer
from genrl.rl.networks import QNet


class DQNLearner(RLLearner):
    """Off-policy value-based agent for discrete-action environments.

    Each epoch is one episode. Transitions are stored in a replay buffer and the
    Q-network is updated from random mini-batches against a periodically synced
    target network. Exploration uses an epsilon-greedy schedule that decays
    linearly from ``eps_start`` to ``eps_end`` over ``eps_decay_epochs``.

    Example:
        >>> from genrl.envs import CorridorEnv
        >>> learn = DQNLearner(CorridorEnv(length=4), seed=0, warmup=32, batch_size=16)
        >>> _ = learn.fit(50)
    """

    def __init__(
        self,
        env: str | Env,
        gamma: float = 0.99,
        hidden_sizes: tuple[int, ...] = (64, 64),
        lr: float = 1e-3,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        warmup: int = 200,
        target_update: int = 10,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_epochs: int = 100,
        seed: int | None = None,
        device: str | None = None,
        callbacks: list[Callback] | None = None,
    ) -> None:
        super().__init__(
            env=env,
            gamma=gamma,
            hidden_sizes=hidden_sizes,
            lr=lr,
            seed=seed,
            device=device,
            callbacks=callbacks,
        )
        self.batch_size = batch_size
        self.warmup = warmup
        self.target_update = target_update
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_epochs = max(1, eps_decay_epochs)

        self.q_net = QNet(self.obs_dim, self.n_actions, hidden_sizes).to(self.device)
        self.target_net = copy.deepcopy(self.q_net).to(self.device)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, self.rng)
        self.epsilon = eps_start

    def _current_epsilon(self) -> float:
        frac = min(1.0, self.epoch / self.eps_decay_epochs)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, obs: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            q_values = self.q_net(self.to_tensor(obs))
        return int(torch.argmax(q_values).item())

    def _learn_step(self) -> float:
        batch = self.buffer.sample(self.batch_size)
        obs = self.to_tensor(batch.obs)
        next_obs = self.to_tensor(batch.next_obs)
        actions = torch.as_tensor(batch.actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch.rewards, device=self.device)
        dones = torch.as_tensor(batch.dones, device=self.device)

        q_values = self.q_net(obs).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
            target = rewards + self.gamma * next_q * (1.0 - dones)

        loss = nn.functional.smooth_l1_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def run_epoch(self) -> dict[str, float]:
        self.epsilon = self._current_epsilon()
        obs = self.reset_env()
        total_reward = 0.0
        steps = 0
        losses: list[float] = []

        done = False
        while not done:
            action = self.select_action(obs, self.epsilon)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            done = terminated or truncated
            self.buffer.push(obs, action, float(reward), next_obs, terminated)

            obs = next_obs
            total_reward += float(reward)
            steps += 1

            if len(self.buffer) >= max(self.warmup, self.batch_size):
                losses.append(self._learn_step())

        if self.epoch % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return {
            "episode_return": total_reward,
            "episode_length": float(steps),
            "epsilon": self.epsilon,
            "loss": float(np.mean(losses)) if losses else 0.0,
        }
