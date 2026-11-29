"""Aggregation statistics and plots for the gap test.

Score matrix convention (rliable): shape (num_runs, num_tasks) where runs = training seeds and
tasks = evaluation parameter sets (each entry = mean return over that set's episodes).
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")  # headless (cluster) safe

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rliable import library as rly
from rliable import metrics


def iqm(scores: np.ndarray) -> float:
    """Interquartile mean over all entries (rliable's definition)."""
    return float(metrics.aggregate_iqm(np.asarray(scores)))


def iqm_with_ci(score_dict: dict[str, np.ndarray], reps: int = 2000, seed: int = 0) -> dict:
    """{method: (point, lo, hi)} using rliable's stratified bootstrap (95% CI)."""
    np.random.seed(seed)  # rliable uses the global numpy RNG internally
    point, ci = rly.get_interval_estimates(score_dict, lambda x: np.array([metrics.aggregate_iqm(x)]),
                                           reps=reps)
    return {k: (float(point[k][0]), float(ci[k][0, 0]), float(ci[k][1, 0])) for k in score_dict}


def iqm_difference_ci(a: np.ndarray, b: np.ndarray, reps: int = 2000, seed: int = 0,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Bootstrap CI for IQM(a) - IQM(b).

    Runs (rows) are resampled independently per method (different training seeds are
    independent), while tasks (columns = evaluation parameter sets) are resampled jointly,
    because both methods were evaluated on the same parameter sets (paired over tasks).
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("both methods must be evaluated on the same parameter sets")
    rng = np.random.default_rng(seed)
    n_tasks = a.shape[1]
    diffs = np.empty(reps)
    for r in range(reps):
        cols = rng.integers(0, n_tasks, n_tasks)
        ra = rng.integers(0, a.shape[0], a.shape[0])
        rb = rng.integers(0, b.shape[0], b.shape[0])
        diffs[r] = iqm(a[np.ix_(ra, cols)]) - iqm(b[np.ix_(rb, cols)])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return iqm(a) - iqm(b), float(lo), float(hi)


def seed_level_diff(treatment: np.ndarray, control: np.ndarray, reps: int = 10000, seed: int = 0,
                    alpha: float = 0.05) -> dict:
    """CI for mean(treatment) - mean(control) where each entry is ONE seed's mean return.

    Each seed is first averaged over the parameter sets, so the only source of variability left
    is between training seeds. Seeds are independent runs, so the two groups are treated as
    unpaired. Two intervals are reported:
      - percentile bootstrap (resample seeds within each method, independently);
      - Welch t-interval (unequal variances; needs >= 2 seeds per method, else NaN).
    """
    from scipy import stats

    t, c = np.asarray(treatment, float), np.asarray(control, float)
    diff = float(t.mean() - c.mean())
    rng = np.random.default_rng(seed)
    boots = (rng.choice(t, (reps, len(t))).mean(1) - rng.choice(c, (reps, len(c))).mean(1))
    b_lo, b_hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    if len(t) >= 2 and len(c) >= 2:
        vt, vc = t.var(ddof=1) / len(t), c.var(ddof=1) / len(c)
        se = np.sqrt(vt + vc)
        dof = (vt + vc) ** 2 / (vt**2 / (len(t) - 1) + vc**2 / (len(c) - 1)) if se > 0 else np.inf
        q = stats.t.ppf(1 - alpha / 2, dof)
        t_lo, t_hi = diff - q * se, diff + q * se
    else:
        t_lo = t_hi = float("nan")
    return {"diff": diff, "boot_lo": float(b_lo), "boot_hi": float(b_hi),
            "t_lo": float(t_lo), "t_hi": float(t_hi), "n_treatment": len(t), "n_control": len(c)}


def interaction_ci(a_treat, a_base, b_treat, b_base, reps: int = 20000, seed: int = 0,
                   alpha: float = 0.05) -> dict:
    """Difference-in-differences of seed-level means:

        I = (mean(a_treat) - mean(a_base)) - (mean(b_treat) - mean(b_base))

    e.g. a = oracle, b = dr, treat = target_kl, base = no target_kl. All four groups are independent
    training runs, so each is resampled independently (seeds are NOT paired by seed number).
    Returns the percentile bootstrap CI and, for reference, a Welch-type t-interval
    (SE = sqrt(sum of var/n), Welch-Satterthwaite degrees of freedom).
    """
    from scipy import stats

    groups = [np.asarray(g, float) for g in (a_treat, a_base, b_treat, b_base)]
    signs = np.array([1.0, -1.0, -1.0, 1.0])
    point = float(sum(s * g.mean() for s, g in zip(signs, groups)))
    rng = np.random.default_rng(seed)
    boots = sum(s * rng.choice(g, (reps, len(g))).mean(1) for s, g in zip(signs, groups))
    b_lo, b_hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    if all(len(g) >= 2 for g in groups):
        v = [g.var(ddof=1) / len(g) for g in groups]
        se = float(np.sqrt(sum(v)))
        dof = sum(v) ** 2 / sum(vi**2 / (len(g) - 1) for vi, g in zip(v, groups)) if se > 0 else np.inf
        q = stats.t.ppf(1 - alpha / 2, dof)
        t_lo, t_hi = point - q * se, point + q * se
    else:
        t_lo = t_hi = float("nan")
    return {"interaction": point, "boot_lo": float(b_lo), "boot_hi": float(b_hi),
            "t_lo": float(t_lo), "t_hi": float(t_hi), "n": [len(g) for g in groups]}


def failed_seeds(seed_means: dict[str, dict[int, float]], reference: str = "dr",
                 fraction: float = 0.5) -> tuple[float, dict[str, list[int]]]:
    """Seeds whose mean return is below `fraction` x median of the reference method's seed means.

    seed_means: {method: {seed: mean return}}. Returns (threshold, {method: [failed seed ids]}).
    """
    threshold = fraction * float(np.median(list(seed_means[reference].values())))
    return threshold, {m: sorted(s for s, v in d.items() if v < threshold) for m, d in seed_means.items()}


def plot_seed_means(per_seed: pd.DataFrame, conditions: list[str], methods: list[str], path) -> None:
    """One point per seed (seed-level mean return) per method, one panel per condition.

    Complements the (seed x parameter set) boxplot, where one strong seed contributes 50 points
    and can dominate the visual impression.
    """
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.2 * len(conditions), 3.6), squeeze=False)
    rng = np.random.default_rng(0)  # jitter only
    for ax, cond in zip(axes[0], conditions):
        for i, m in enumerate(methods):
            vals = per_seed.loc[per_seed["method"] == m, cond].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color=f"C{i}", alpha=0.8, s=22)
            ax.hlines(vals.mean(), i - 0.3, i + 0.3, color=f"C{i}", lw=2)
        ax.set_xticks(range(len(methods)), methods)
        ax.set_title(cond, fontsize=10)
    axes[0][0].set_ylabel("seed-level mean return")
    fig.suptitle("one point per seed; bar = mean over seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(curves: dict[str, list[pd.DataFrame]], path, title: str = "") -> None:
    """curves: {method: [progress.csv DataFrame per seed]}. Thin lines = seeds, thick = mean."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (method, dfs) in enumerate(curves.items()):
        color = f"C{i}"
        grid = None
        interp = []
        for df in dfs:
            d = df.dropna(subset=["episodic_return_mean"])
            if d.empty:
                continue
            ax.plot(d["global_step"], d["episodic_return_mean"], color=color, alpha=0.3, lw=0.8)
            grid = d["global_step"].to_numpy() if grid is None else grid
            interp.append(np.interp(grid, d["global_step"], d["episodic_return_mean"]))
        if interp:
            ax.plot(grid, np.mean(interp, axis=0), color=color, lw=2, label=f"{method} (n={len(interp)})")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("training episodic return")
    ax.set_title(title)
    if ax.get_legend_handles_labels()[0]:  # no curves yet in very short runs
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_return_boxplot(score_dict: dict[str, np.ndarray], path, title: str = "") -> None:
    """Distribution over all (seed, parameter set) cells per method."""
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(score_dict)
    ax.boxplot([np.asarray(score_dict[n]).ravel() for n in names], showmeans=True)
    ax.set_xticks(range(1, len(names) + 1), names)
    ax.set_ylabel("return on eval parameter sets")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_iqm_ci(results: dict, path, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    names = list(results)
    for i, n in enumerate(names):
        p, lo, hi = results[n]
        ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="o", color=f"C{i}", capsize=4)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("IQM return (95% bootstrap CI)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
