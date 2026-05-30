"""Small PyTorch network builders used by the RL learners."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def mlp(
    in_dim: int,
    out_dim: int,
    hidden_sizes: Sequence[int] = (64, 64),
    activation: type[nn.Module] = nn.Tanh,
) -> nn.Sequential:
    """Build a multi-layer perceptron.

    Args:
        in_dim: Input feature dimension.
        out_dim: Output dimension (number of actions or Q-values).
        hidden_sizes: Sizes of the hidden layers.
        activation: Activation module class inserted between linear layers.
    """
    layers: list[nn.Module] = []
    last = in_dim
    for size in hidden_sizes:
        layers.append(nn.Linear(last, size))
        layers.append(activation())
        last = size
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class PolicyNet(nn.Module):
    """Categorical policy network returning a distribution over actions."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: Sequence[int] = (64, 64),
    ) -> None:
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden_sizes)

    def forward(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        logits = self.net(obs)
        return torch.distributions.Categorical(logits=logits)


class QNet(nn.Module):
    """State-action value network mapping observations to per-action Q-values."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: Sequence[int] = (64, 64),
    ) -> None:
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden_sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
