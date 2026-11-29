"""Transition alignment under Gymnasium 1.x vector autoreset.

Scripted env: observation = [step counter within the episode]. So for EVERY transition, the true
next observation is (current observation + 1), whether or not the episode ends there. This lets
us check that the rollout buffer pairs each state with its true successor.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from dr_adapt.algos.normalization import ObsNormalizer, RewardScaler
from dr_adapt.algos.ppo import RolloutCollector


class CountEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (1,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, horizon: int, terminate: bool):
        self.horizon, self.terminate = horizon, terminate

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0], np.float32), {}

    def step(self, action):
        self.t += 1
        end = self.t >= self.horizon
        # reward = observation reached, so we can also check reward alignment
        return (np.array([float(self.t)], np.float32), float(self.t),
                end and self.terminate, end and not self.terminate, {})


class ValueIsTenTimesObs(nn.Module):
    """Dummy agent: V(s) = 10 * s, zero actions."""

    def get_value(self, x):
        return 10.0 * x[:, :1]

    def get_action_and_value(self, x, action=None):
        n = x.shape[0]
        return torch.zeros(n, 1), torch.zeros(n), torch.zeros(n), 10.0 * x[:, :1]


def make_collector(env_fns):
    envs = gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    col = RolloutCollector(envs, ValueIsTenTimesObs(), ObsNormalizer(1, enabled=False),
                           RewardScaler(len(env_fns), 0.99, enabled=False))
    col.reset(seed=0)
    return col


def test_gymnasium_same_step_semantics_assumption():
    """Guard: if a future Gymnasium changes SAME_STEP semantics, this fails loudly."""
    envs = gym.vector.SyncVectorEnv([lambda: CountEnv(2, terminate=False)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    envs.reset(seed=0)
    envs.step(np.zeros((1, 1), np.float32))
    obs, _, term, trunc, info = envs.step(np.zeros((1, 1), np.float32))
    assert trunc[0] and not term[0]
    assert obs[0, 0] == 0.0                   # already the next episode's first obs
    assert info["_final_obs"][0]
    assert info["final_obs"][0][0] == 2.0     # the true last obs


def test_rollout_alignment_truncation_and_termination():
    # env 0 truncates every 3 steps, env 1 terminates every 4 steps
    col = make_collector([lambda: CountEnv(3, terminate=False), lambda: CountEnv(4, terminate=True)])
    T = 13
    ro = col.collect(T)
    obs = ro.obs[:, :, 0]

    # true successor of every stored state is obs + 1 -> V(next) = 10 * (obs + 1), always
    np.testing.assert_allclose(ro.next_values, 10.0 * (obs + 1))
    # reward (= obs reached) is aligned with the transition that produced it
    np.testing.assert_allclose(ro.rewards, obs + 1)
    # flags
    np.testing.assert_array_equal(ro.ended[:, 0].numpy(), (obs[:, 0].numpy() + 1) % 3 == 0)
    np.testing.assert_array_equal(ro.terminated[:, 0].numpy(), 0)           # truncation only
    np.testing.assert_array_equal(ro.ended[:, 1].numpy(), (obs[:, 1].numpy() + 1) % 4 == 0)
    np.testing.assert_array_equal(ro.terminated[:, 1], ro.ended[:, 1])      # termination only
    # after an episode end the next stored obs is the reset obs (0)
    ends = ro.ended[:-1].bool()
    assert torch.all(obs[1:][ends] == 0)


def test_completed_episode_returns_are_raw_and_complete():
    col = make_collector([lambda: CountEnv(3, terminate=False)])
    col.collect(9)
    # three full episodes of rewards 1+2+3
    assert col.completed_episodes == [(6.0, 3), (6.0, 3), (6.0, 3)]


def test_rollout_continues_across_collect_calls():
    col = make_collector([lambda: CountEnv(3, terminate=False)])
    a = col.collect(2)
    b = col.collect(2)
    np.testing.assert_allclose(a.obs[:, 0, 0], [0, 1])
    np.testing.assert_allclose(b.obs[:, 0, 0], [2, 0])
    np.testing.assert_allclose(a.next_values[:, 0], [10, 20])  # last value bootstraps into next batch
