"""REINFORCE (Monte-Carlo policy gradient) learner."""

from __future__ import annotations

import numpy as np
import torch

from genrl.core.callback import Callback
from genrl.envs.base import Env
from genrl.rl.base import RLLearner
from genrl.rl.networks import PolicyNet


class REINFORCELearner(RLLearner):
    """Vanilla policy-gradient agent for discrete-action environments.

    Each epoch corresponds to one episode: the agent rolls out a trajectory,
    computes discounted returns, and updates the policy to increase the
    likelihood of high-return actions. Returns are normalised to reduce variance.

    Example:
        >>> from genrl.envs import CorridorEnv
        >>> learn = REINFORCELearner(CorridorEnv(length=4), seed=0)
        >>> _ = learn.fit(50)
    """

    def __init__(
        self,
        env: str | Env,
        gamma: float = 0.99,
        hidden_sizes: tuple[int, ...] = (64, 64),
        lr: float = 1e-2,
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
        self.policy = PolicyNet(self.obs_dim, self.n_actions, hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

    def select_action(self, obs: np.ndarray) -> tuple[int, torch.Tensor]:
        dist = self.policy(self.to_tensor(obs))
        action = dist.sample()
        return int(action.item()), dist.log_prob(action)

    def _discounted_returns(self, rewards: list[float]) -> torch.Tensor:
        returns = np.zeros(len(rewards), dtype=np.float32)
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = rewards[t] + self.gamma * running
            returns[t] = running
        tensor = torch.as_tensor(returns, device=self.device)
        if len(tensor) > 1:
            tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)
        return tensor

    def run_epoch(self) -> dict[str, float]:
        obs = self.reset_env()
        log_probs: list[torch.Tensor] = []
        rewards: list[float] = []

        done = False
        while not done:
            action, log_prob = self.select_action(obs)
            obs, reward, terminated, truncated, _ = self.env.step(action)
            obs = np.asarray(obs, dtype=np.float32)
            log_probs.append(log_prob)
            rewards.append(float(reward))
            done = terminated or truncated

        returns = self._discounted_returns(rewards)
        log_prob_tensor = torch.stack(log_probs)
        loss = -(log_prob_tensor * returns).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "episode_return": float(sum(rewards)),
            "episode_length": float(len(rewards)),
            "loss": float(loss.item()),
        }
