"""Evaluation on a fixed, shared set of dynamics parameters.

- `make_eval_param_set` draws N parameter vectors from the TRAINING ranges using a dedicated
  evaluation seed, and the result is saved as JSON so every method is evaluated on exactly the
  same dynamics.
- `evaluate_policy` runs deterministic (mean) actions with FROZEN observation statistics.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from dr_adapt.envs.factory import DEFAULT_HISTORY_LEN, make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, sample_params


def make_eval_param_set(env_id: str, rand_cfg: RandomizationConfig, n: int, seed: int) -> dict:
    nu = int(gym.make(env_id).unwrapped.model.nu)
    rng = np.random.default_rng(seed)
    params = [sample_params(rng, rand_cfg, nu).to_dict() for _ in range(n)]
    return {"env_id": env_id, "seed": seed, "ranges": rand_cfg.to_dict(), "params": params}


def save_param_set(param_set: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(param_set, f, indent=2)


def load_param_set(path) -> dict:
    with open(path) as f:
        return json.load(f)


def min_gain_groups(param_set: dict, n: int, threshold: float = 0.5) -> dict[str, np.ndarray]:
    """Boolean masks over the first n parameter sets, split by the WEAKEST actuator gain.

    "weak" : min(gains) <  threshold  (at least one motor is badly weakened)
    "strong": min(gains) >= threshold
    """
    min_gain = np.array([min(p["gains"]) for p in param_set["params"][:n]])
    if len(min_gain) != n:
        raise ValueError(f"param set has {len(min_gain)} entries, scores have {n}")
    return {f"min_gain<{threshold}": min_gain < threshold, f"min_gain>={threshold}": min_gain >= threshold}


def run_episode(env: gym.Env, agent, obs_normalizer, seed: int, z_error_log: list | None = None,
                z_recorder=None) -> tuple[float, int]:
    """Deterministic episode. RMA diagnostics: if z_error_log is a list, append one entry per step:
    z_recorder(x) (a dict of per-dimension errors, see eval.zdiag) or, without a recorder, MSE(z_hat, z)."""
    obs, _ = env.reset(seed=seed)
    total, length, done = 0.0, 0, False
    while not done:
        x = torch.as_tensor(obs_normalizer(obs[None], update=False))  # frozen statistics
        if z_error_log is not None:
            z_error_log.append(z_recorder(x) if z_recorder else {"z_mse": float(agent.z_error(x)[0])})
        action = agent.act_deterministic(x)[0].numpy()
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        length += 1
        done = terminated or truncated
    return total, length


def evaluate_policy(agent, obs_normalizer, env_id: str, method: str, rand_cfg: RandomizationConfig,
                    params_list: list[DynParams], episodes_per_param: int, seed: int,
                    history_len: int = DEFAULT_HISTORY_LEN, z_error_rows: list | None = None,
                    z_recorder=None) -> pd.DataFrame:
    """One row per episode: param_idx, episode, return, length.

    z_error_rows (RMA): if a list is given, one row per STEP is appended:
    {param_idx, episode, t, z_mse, ...} with z_mse = mean((z_hat - mu(e))^2) at that step, plus the
    per-dimension columns of z_recorder (eval.zdiag.ZErrorRecorder) when given.
    """
    rows = []
    for idx, params in enumerate(params_list):
        env = make_env(env_id, method, rand_cfg, mode="fixed", fixed_params=params, history_len=history_len)
        for ep in range(episodes_per_param):
            # Deterministic, distinct episode seeds (they only affect the initial-state noise).
            errs = [] if z_error_rows is not None else None
            ret, length = run_episode(env, agent, obs_normalizer, seed=seed + 1000 * idx + ep, z_error_log=errs,
                                      z_recorder=z_recorder)
            rows.append({"param_idx": idx, "episode": ep, "return": ret, "length": length})
            if errs is not None:
                z_error_rows.extend({"param_idx": idx, "episode": ep, "t": t, **e} for t, e in enumerate(errs))
        env.close()
    return pd.DataFrame(rows)
