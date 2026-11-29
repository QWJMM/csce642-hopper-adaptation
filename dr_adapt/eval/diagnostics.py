"""Survival and convergence diagnostics (pure functions on eval / progress DataFrames).

Survival (for tasks with early termination, e.g. Hopper):
    length          steps alive in an evaluation episode
    fall            1 if the episode ended before the time limit (terminated), else 0
    return_per_step return / length: reward rate while alive. For Hopper-v5 the per-step reward is
                    healthy_reward (1) + forward velocity term - control cost, so return_per_step - 1
                    is roughly "how fast it runs"; length is "how long it stays up".

Convergence (from progress.csv training curves):
    slope_per_1M    least-squares slope of episodic_return_mean vs global_step over the last
                    `slope_frac` of training, in return units per 1M environment steps
    tail_diff       mean over the last `tail_frac` minus mean over the `tail_frac` before it
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def episode_survival(df: pd.DataFrame, max_steps: int) -> pd.DataFrame:
    """Per-episode survival columns added to an eval CSV (param_idx, episode, return, length)."""
    out = df.copy()
    out["fall"] = (out["length"] < max_steps).astype(float)
    out["return_per_step"] = out["return"] / out["length"]
    return out


def per_param_survival(df: pd.DataFrame, max_steps: int) -> pd.DataFrame:
    """Mean over the episodes of each parameter set -> one row per param_idx (sorted)."""
    ep = episode_survival(df, max_steps)
    return ep.groupby("param_idx")[["return", "length", "fall", "return_per_step"]].mean().sort_index()


def convergence_stats(progress: pd.DataFrame, slope_frac: float = 0.2, tail_frac: float = 0.1) -> dict:
    d = progress.dropna(subset=["episodic_return_mean"])
    total = progress["global_step"].max()
    if d.empty or total <= 0:
        return {"slope_per_1M": np.nan, "tail_diff": np.nan, "final_return": np.nan}
    last = d[d["global_step"] > (1 - slope_frac) * total]
    if len(last) >= 2:
        slope = float(np.polyfit(last["global_step"] / 1e6, last["episodic_return_mean"], 1)[0])
    else:
        slope = np.nan
    tail = d[d["global_step"] > (1 - tail_frac) * total]["episodic_return_mean"]
    before = d[(d["global_step"] > (1 - 2 * tail_frac) * total)
               & (d["global_step"] <= (1 - tail_frac) * total)]["episodic_return_mean"]
    diff = float(tail.mean() - before.mean()) if len(tail) and len(before) else np.nan
    return {"slope_per_1M": slope, "tail_diff": diff, "final_return": float(tail.mean()) if len(tail) else np.nan}


def one_sample_t(values, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and t-interval of the mean (NaN interval with < 2 values)."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    m = float(v.mean())
    if len(v) < 2:
        return m, np.nan, np.nan
    half = stats.t.ppf(1 - alpha / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, float(m - half), float(m + half)


def feasibility_table(best_by_param: np.ndarray, best_label: list[str], params: list[dict],
                      actuator_names: list[str], threshold: float) -> pd.DataFrame:
    """One row per evaluation parameter set with the BEST return any (method, seed) achieved on it.

    A set is flagged `infeasible` if even the best run stays below `threshold`. Gain features:
    min_gain and which actuator is the weakest (index and name), plus mass / friction scales.
    """
    rows = []
    for i, p in enumerate(params[: len(best_by_param)]):
        g = np.asarray(p["gains"], dtype=float)
        j = int(np.argmin(g))
        rows.append({"param_idx": i, "best_return": float(best_by_param[i]), "best_run": best_label[i],
                     "infeasible": bool(best_by_param[i] < threshold), "min_gain": float(g[j]),
                     "weakest_actuator": j, "weakest_actuator_name": actuator_names[j],
                     "mean_gain": float(g.mean()), "mass_scale": float(p["mass_scale"]),
                     "friction_scale": float(p["friction_scale"])})
    return pd.DataFrame(rows)


def actuator_names(model) -> list[str]:
    """Readable name per actuator: its own name, or (e.g. Hopper-v5, whose motors are unnamed) the
    name of the joint it drives."""
    names = []
    for j in range(model.nu):
        name = model.actuator(j).name
        if not name:
            name = model.joint(int(model.actuator_trnid[j, 0])).name
        names.append(name or f"actuator_{j}")
    return names
