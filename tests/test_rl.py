import numpy as np

from genrl import DQNLearner, REINFORCELearner
from genrl.envs import CorridorEnv
from genrl.rl import ReplayBuffer


def test_corridor_env_dynamics():
    env = CorridorEnv(length=3, max_steps=10)
    obs, _ = env.reset()
    assert obs.shape == (3,) and obs[0] == 1.0
    # Move right twice -> reach goal.
    obs, reward, terminated, truncated, _ = env.step(1)
    assert not terminated
    obs, reward, terminated, truncated, _ = env.step(1)
    assert terminated and reward == 1.0


def test_replay_buffer_sampling():
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity=100, rng=rng)
    for i in range(50):
        buf.push(np.zeros(3, dtype=np.float32), i % 2, 1.0, np.ones(3, dtype=np.float32), False)
    assert len(buf) == 50
    batch = buf.sample(16)
    assert batch.obs.shape == (16, 3)
    assert batch.actions.shape == (16,)
    assert batch.rewards.shape == (16,)


def test_reinforce_runs_and_learns():
    env = CorridorEnv(length=4, max_steps=40)
    learn = REINFORCELearner(env, lr=1e-2, seed=0)
    learn.fit(episodes=120)
    assert len(learn.history) == 120
    # The agent should improve: later returns beat early returns on average.
    early = np.mean([h["episode_return"] for h in learn.history[:20]])
    late = np.mean([h["episode_return"] for h in learn.history[-20:]])
    assert late > early


def test_dqn_runs():
    env = CorridorEnv(length=4, max_steps=40)
    learn = DQNLearner(
        env,
        lr=1e-3,
        batch_size=16,
        warmup=32,
        eps_decay_epochs=40,
        seed=0,
    )
    learn.fit(episodes=60)
    assert len(learn.history) == 60
    assert "epsilon" in learn.metrics
    # Epsilon should have decayed below its start value.
    assert learn.metrics["epsilon"] < 1.0
