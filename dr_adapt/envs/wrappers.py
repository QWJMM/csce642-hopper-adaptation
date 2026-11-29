"""Observation wrappers.

Phase 1: OracleObsWrapper (M5) appends the normalized dynamics parameters e to the observation.
Phase 2 will add a history-window wrapper here (M2 / RMA adaptation module input).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class OracleObsWrapper(gym.ObservationWrapper):
    """obs -> concat(obs, e_normalized), where e comes from info["dyn_params"].

    Must wrap a DynamicsRandomizationWrapper. We read e from the wrapper's `info` on every
    reset/step, so the Oracle also sees mid-episode changes (change_at_step) immediately.
    """

    def __init__(self, env: gym.Env, const_e: np.ndarray | None = None):
        """const_e: if given, ALWAYS append this vector instead of the true e (the "oracle_const"
        control: same input dimension as the Oracle, but carrying no information)."""
        super().__init__(env)
        param_dim = env.get_wrapper_attr("param_dim")
        self.const_e = None if const_e is None else np.asarray(const_e, dtype=env.observation_space.dtype)
        if self.const_e is not None and self.const_e.shape != (param_dim,):
            raise ValueError(f"const_e must have shape ({param_dim},), got {self.const_e.shape}")
        base = env.observation_space
        # Unbounded: in extrapolation tests normalized e can leave [-1, 1].
        low = np.concatenate([base.low, np.full(param_dim, -np.inf)]).astype(base.dtype)
        high = np.concatenate([base.high, np.full(param_dim, np.inf)]).astype(base.dtype)
        self.observation_space = gym.spaces.Box(low, high, dtype=base.dtype)
        self._e = np.zeros(param_dim, dtype=base.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._e = np.asarray(info["dyn_params"], dtype=self.observation_space.dtype)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._e = np.asarray(info["dyn_params"], dtype=self.observation_space.dtype)
        return self.observation(obs), reward, terminated, truncated, info

    def observation(self, obs):
        e = self._e if self.const_e is None else self.const_e
        return np.concatenate([obs, e]).astype(self.observation_space.dtype)


# ----------------------------------------------------------------------------------------------
# Phase 2: history window (M2 history_mlp, M4 rma)
# ----------------------------------------------------------------------------------------------
from dataclasses import asdict, dataclass  # noqa: E402


@dataclass(frozen=True)
class ObsLayout:
    """Layout of the flat observation vector used by the history-based methods:

        [ base obs (base_dim) | history (H * (base_dim + act_dim)) | mask (H) | e (e_dim) ]

    history is time-major, oldest first / newest last; each step is [obs_i, action_i].
    e_dim = 0 for history_mlp (no privileged information), nu + 2 for rma.
    """

    base_dim: int
    act_dim: int
    history_len: int = 0
    e_dim: int = 0

    @property
    def step_dim(self) -> int:
        return self.base_dim + self.act_dim

    @property
    def base(self) -> slice:
        return slice(0, self.base_dim)

    @property
    def hist(self) -> slice:
        start = self.base_dim
        return slice(start, start + self.history_len * self.step_dim)

    @property
    def mask(self) -> slice:
        start = self.hist.stop
        return slice(start, start + self.history_len)

    @property
    def e(self) -> slice:
        start = self.mask.stop
        return slice(start, start + self.e_dim)

    @property
    def total_dim(self) -> int:
        return self.e.stop

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ObsLayout":
        return cls(**d)


class HistoryObsWrapper(gym.Wrapper):
    """obs_t -> [obs_t, flattened history, mask].

    The history at time t holds the H most recent COMPLETED steps (obs_i, action_i), i = t-H..t-1:
    the observation the agent saw and the action it then executed (this wrapper sits inside
    ClipAction, so it records the clipped, actually executed action). Oldest first, newest last.
    At the start of an episode the window is empty: zeros with mask = 0 (padding on the old side).
    reset() -- including the reset triggered by vector-env autoreset -- always clears the history.

    Observations are stored RAW (unnormalized); the learner normalizes them with the same running
    statistics as the current observation (see LayoutObsNormalizer and README).
    """

    def __init__(self, env: gym.Env, history_len: int):
        super().__init__(env)
        if history_len < 1:
            raise ValueError("history_len must be >= 1")
        self.history_len = history_len
        self.base_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]
        step_dim = self.base_dim + self.act_dim
        dim = self.base_dim + history_len * step_dim + history_len
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float64)
        self._hist = np.zeros((history_len, step_dim))
        self._mask = np.zeros(history_len)
        self._last_obs = None

    def _clear(self) -> None:
        self._hist[:] = 0.0
        self._mask[:] = 0.0

    def _push(self, obs, action) -> None:
        # slide the window by one (drop the oldest), append the newest step at the end
        self._hist[:-1] = self._hist[1:]
        self._mask[:-1] = self._mask[1:]
        self._hist[-1] = np.concatenate([np.asarray(obs, np.float64), np.asarray(action, np.float64)])
        self._mask[-1] = 1.0

    def _obs(self, obs) -> np.ndarray:
        return np.concatenate([np.asarray(obs, np.float64), self._hist.ravel(), self._mask])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._clear()
        self._last_obs = np.array(obs, dtype=np.float64)
        return self._obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._push(self._last_obs, action)
        self._last_obs = np.array(obs, dtype=np.float64)
        return self._obs(obs), reward, terminated, truncated, info
