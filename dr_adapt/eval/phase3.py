"""Phase 3 evaluation protocol (evaluation of trained models only; no training).

(a) Extrapolation: deterministic episodes under dynamics OUTSIDE the training range
    * one actuator's gain in {0.1, 0.2} (every other gain, mass and friction nominal = 1.0)
    * mass scale in {0.5, 1.5}, friction scale in {0.3, 2.0} (all gains nominal)
    * plus the nominal parameters as a reference
(b) Mid-episode change: nominal parameters, then at step t0 (default 300) one actuator's gain drops
    to `value` (default 0.3) for the rest of the episode (DynamicsRandomizationWrapper.change_at_step:
    actions from step t0 on are executed with the new gain).

Per-episode change metrics (rewards r_t, t = 0..T-1; the episode must reach t0 to count):
    pre_rate      mean reward over [t0 - pre_window, t0)
    post_rate     mean reward over [t0, t0 + post_window) (only the steps actually lived)
    drop          pre_rate - post_rate
    fall_after    1 if the episode terminated (fell) after the change, before the time limit
    recovered     1 if a rolling mean of `roll` consecutive post-change rewards reaches
                  frac * pre_rate before the episode ends
    recovery_time steps after t0 until the end of the first such window (NaN if not recovered)
Rewards include Hopper's per-step healthy bonus; all methods are measured the same way.

Counterfactual control (added because the reward-rate "recovery" is uninformative on Hopper, where
failure means falling, not slowing down, and where policies may fall before the time limit anyway):
every change episode is paired with a CONTROL episode with the same seed and the same nominal
parameters but no change. Policy and physics are deterministic, so both are identical up to t0 (this
is checked), and the difference isolates the effect of the change:
    d_survival_after   (steps survived after t0 with change) - (same without change)
    d_return_after     (return collected after t0 with change) - (same without change)
    fell_within        fell within `within` steps after t0 (change episode), and the same for control
"""

from __future__ import annotations

import numpy as np
import torch

from dr_adapt.envs.randomization import DynParams

EXTRAP_GAINS = (0.1, 0.2)
EXTRAP_MASS = (0.5, 1.5)
EXTRAP_FRICTION = (0.3, 2.0)


def extrap_conditions(joint_names: list[str]) -> list[tuple[str, DynParams]]:
    nu = len(joint_names)
    conds = [("nominal", DynParams.nominal(nu))]
    for j, name in enumerate(joint_names):
        for g in EXTRAP_GAINS:
            gains = np.ones(nu)
            gains[j] = g
            conds.append((f"gain_{name}={g}", DynParams(gains)))
    conds += [(f"mass={m}", DynParams(np.ones(nu), mass_scale=m)) for m in EXTRAP_MASS]
    conds += [(f"friction={f}", DynParams(np.ones(nu), friction_scale=f)) for f in EXTRAP_FRICTION]
    return conds


def change_conditions(joint_names: list[str], t0: int, value: float) -> list[tuple[str, DynParams, dict]]:
    nu = len(joint_names)
    return [(f"{name}->{value}@{t0}", DynParams.nominal(nu),
             {"change_at_step": t0, "change_actuator": j, "change_value": value})
            for j, name in enumerate(joint_names)]


def run_episode_steps(env, agent, obs_normalizer, seed: int, z_recorder=None):
    """Deterministic episode; returns (rewards array, terminated flag, list of per-step z rows)."""
    obs, _ = env.reset(seed=seed)
    rewards, zrows, done, terminated = [], [], False, False
    while not done:
        x = torch.as_tensor(obs_normalizer(obs[None], update=False))
        if z_recorder is not None:
            zrows.append(z_recorder(x))
        action = agent.act_deterministic(x)[0].numpy()
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        done = terminated or truncated
    return np.asarray(rewards), bool(terminated), zrows


def change_metrics(rewards: np.ndarray, t0: int, terminated: bool, pre_window: int = 50,
                   post_window: int = 100, roll: int = 25, frac: float = 0.9) -> dict:
    T = len(rewards)
    out = {"length": T, "reached_change": T > t0}
    if T <= t0:
        return {**out, "pre_rate": np.nan, "post_rate": np.nan, "drop": np.nan, "fall_after": np.nan,
                "recovered": np.nan, "recovery_time": np.nan}
    pre = float(rewards[max(0, t0 - pre_window):t0].mean())
    post = float(rewards[t0:t0 + post_window].mean())
    after = rewards[t0:]
    recovery_time = np.nan
    if len(after) >= roll:
        rolling = np.convolve(after, np.ones(roll) / roll, mode="valid")   # rolling[k] = mean(after[k:k+roll])
        hit = np.flatnonzero(rolling >= frac * pre)
        if len(hit):
            recovery_time = float(hit[0] + roll)                           # steps after t0 to the window end
    return {**out, "pre_rate": pre, "post_rate": post, "drop": pre - post, "fall_after": float(terminated),
            "recovered": float(not np.isnan(recovery_time)), "recovery_time": recovery_time}


def after_metrics(rewards: np.ndarray, t0: int, terminated: bool, within: int = 200) -> dict:
    """Post-t0 quantities of one episode (NaN if it did not reach t0)."""
    T = len(rewards)
    if T <= t0:
        return {"return_after": np.nan, "survival_after": np.nan, "fell_within": np.nan}
    return {"return_after": float(rewards[t0:].sum()), "survival_after": float(T - t0),
            "fell_within": float(terminated and T - t0 <= within)}


def paired_change_effect(r_change: np.ndarray, term_change: bool, r_control: np.ndarray, term_control: bool,
                         t0: int, within: int = 200) -> dict:
    """Change-vs-control effect for one episode seed; verifies the trajectories agree before t0."""
    n = min(t0, len(r_change), len(r_control))
    if not np.array_equal(r_change[:n], r_control[:n]):
        raise AssertionError("change and control episodes differ before t0 -- they are not a valid pair")
    a = after_metrics(r_change, t0, term_change, within)
    c = after_metrics(r_control, t0, term_control, within)
    return {**a, "control_return_after": c["return_after"], "control_survival_after": c["survival_after"],
            "control_fell_within": c["fell_within"],
            "d_survival_after": a["survival_after"] - c["survival_after"],
            "d_return_after": a["return_after"] - c["return_after"]}
