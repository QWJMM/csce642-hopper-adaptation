"""Running observation normalization and reward scaling.

Semantics follow gymnasium's NormalizeObservation / NormalizeReward wrappers (which CleanRL
uses), but live in the training loop instead of inside each env so that:
  - one set of observation statistics is shared by all parallel envs,
  - statistics can be frozen during evaluation and saved next to the model.
"""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    """Streaming mean/variance with the parallel (Chan et al.) merge formula."""

    def __init__(self, shape=(), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon  # small prior count avoids division by zero at the start

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.mean, self.var, self.count = new_mean, m2 / total, total

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state_dict(self, d: dict) -> None:
        self.mean = np.asarray(d["mean"], dtype=np.float64).copy()
        self.var = np.asarray(d["var"], dtype=np.float64).copy()
        self.count = float(d["count"])


class ObsNormalizer:
    """(obs - mean) / sqrt(var + eps), clipped. `update=False` freezes the statistics."""

    def __init__(self, obs_dim: int, clip: float = 10.0, epsilon: float = 1e-8, enabled: bool = True):
        self.rms = RunningMeanStd(shape=(obs_dim,))
        self.clip, self.epsilon, self.enabled = clip, epsilon, enabled

    def __call__(self, obs: np.ndarray, update: bool) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if not self.enabled:
            return obs.astype(np.float32)
        if update:
            self.rms.update(obs.reshape(-1, obs.shape[-1]))
        out = (obs - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)


class RewardScaler:
    """Divide rewards by the running std of the discounted return (per env), then clip.

    This does NOT center rewards (same as gymnasium NormalizeReward): it only rescales, which
    keeps the sign of rewards and the optimal policy unchanged.
    """

    def __init__(self, num_envs: int, gamma: float, clip: float = 10.0, epsilon: float = 1e-8,
                 enabled: bool = True):
        self.rms = RunningMeanStd(shape=())
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.gamma, self.clip, self.epsilon, self.enabled = gamma, clip, epsilon, enabled

    def __call__(self, rewards: np.ndarray, ended: np.ndarray) -> np.ndarray:
        rewards = np.asarray(rewards, dtype=np.float64)
        if not self.enabled:
            return rewards.astype(np.float32)
        self.returns = self.returns * self.gamma + rewards
        self.rms.update(self.returns)
        scaled = rewards / np.sqrt(self.rms.var + self.epsilon)
        self.returns[np.asarray(ended, dtype=bool)] = 0.0  # new episode starts next step
        return np.clip(scaled, -self.clip, self.clip).astype(np.float32)


class LayoutObsNormalizer(ObsNormalizer):
    """Normalizer for the history layout [base | history | mask | e] (see envs.wrappers.ObsLayout).

    One RunningMeanStd over the BASE observation only, updated with the current observation.
    The same (current) statistics normalize both the current observation and every observation
    stored in the history window, so the policy and the history encoder see observations on the
    same scale -- and the RMA adaptation module sees exactly what the M2 encoder sees.
    Padded (mask = 0) history steps stay exactly 0. Actions (already in [-1, 1] after ClipAction),
    the mask, and e (already normalized to [-1, 1] by the randomization wrapper) pass through.
    """

    def __init__(self, layout, clip: float = 10.0, epsilon: float = 1e-8, enabled: bool = True):
        super().__init__(layout.base_dim, clip=clip, epsilon=epsilon, enabled=enabled)
        self.layout = layout

    def _norm_base(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon)
        return np.clip(out, -self.clip, self.clip)

    def __call__(self, obs: np.ndarray, update: bool) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if not self.enabled:
            return obs.astype(np.float32)
        L = self.layout
        flat = obs.reshape(-1, obs.shape[-1])
        if update:
            self.rms.update(flat[:, L.base])
        out = flat.copy()
        out[:, L.base] = self._norm_base(flat[:, L.base])
        if L.history_len:
            hist = flat[:, L.hist].reshape(-1, L.history_len, L.step_dim).copy()
            mask = flat[:, L.mask][..., None]
            hist[..., : L.base_dim] = self._norm_base(hist[..., : L.base_dim]) * mask
            out[:, L.hist] = hist.reshape(flat.shape[0], -1)
        return out.reshape(obs.shape).astype(np.float32)
