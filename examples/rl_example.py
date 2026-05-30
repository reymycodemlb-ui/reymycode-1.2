"""Reinforcement-learning example.

By default this trains REINFORCE on the bundled ``CorridorEnv`` (no extra
dependencies). Pass ``--cartpole`` to train DQN on Gymnasium's CartPole-v1
(requires ``pip install genrl[gym]``).

Run with::

    python examples/rl_example.py
    python examples/rl_example.py --cartpole
"""

import argparse

import numpy as np

from genrl import DQNLearner, REINFORCELearner
from genrl.callbacks import ProgressLogger
from genrl.envs import CorridorEnv


def run_corridor() -> None:
    env = CorridorEnv(length=8, max_steps=100)
    learn = REINFORCELearner(env, lr=1e-2, seed=0, callbacks=[ProgressLogger(every=25)])
    learn.fit(episodes=300)
    returns = [h["episode_return"] for h in learn.history[-20:]]
    print("\nMean return (last 20 episodes):", round(float(np.mean(returns)), 3))


def run_cartpole() -> None:
    learn = DQNLearner(
        "CartPole-v1",
        lr=1e-3,
        batch_size=64,
        warmup=500,
        eps_decay_epochs=200,
        seed=0,
        callbacks=[ProgressLogger(every=10)],
    )
    learn.fit(episodes=300)
    returns = [h["episode_return"] for h in learn.history[-20:]]
    print("\nMean return (last 20 episodes):", round(float(np.mean(returns)), 3))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cartpole", action="store_true", help="Train DQN on CartPole-v1.")
    args = parser.parse_args()
    if args.cartpole:
        run_cartpole()
    else:
        run_corridor()


if __name__ == "__main__":
    main()
