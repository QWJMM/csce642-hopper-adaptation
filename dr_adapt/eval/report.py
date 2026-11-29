"""Shared helpers for the final-report assets (scripts/report/make_report_assets.py).

Everything here READS existing results; nothing trains or evaluates.

* METHODS / FEATURES: the single place that defines display names and colours (colour-blind
  friendly: Okabe-Ito palette plus three colours from Paul Tol's "muted" scheme for the variants).
* seed-level statistics (t intervals), the normalized score with an independent seed bootstrap and a
  denominator-stability check, learning-curve binning and AUC, figure saving (PNG 300 dpi + PDF).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dr_adapt.eval.diagnostics import one_sample_t, per_param_survival


# ------------------------------------------------------------------------------------ naming
@dataclass(frozen=True)
class MethodStyle:
    label: str
    color: str
    run_dir: str        # directory with seed_* (relative to the root given for its group)
    root: str           # which input root: "screen", "frozen", "enclr", "kl005", "nokl"
    suffix: str = ""    # evaluation-variant suffix of the CSVs ("" or "_true_z" / "_const_z")


METHODS: dict[str, MethodStyle] = {
    "nominal": MethodStyle("Nominal", "#999999", "nominal", "screen"),
    "dr": MethodStyle("DR", "#0072B2", "dr", "screen"),
    "oracle": MethodStyle("Oracle", "#000000", "oracle", "screen"),
    "history_mlp": MethodStyle("History-MLP (learned encoder)", "#D55E00", "history_mlp", "screen"),
    "hmlp_frozen": MethodStyle("History-MLP (frozen encoder)", "#E69F00", "history_mlp_frozen", "frozen"),
    "rma": MethodStyle("RMA", "#009E73", "rma", "screen"),
    "rma_true_z": MethodStyle("RMA (true z)", "#56B4E9", "rma", "screen", "_true_z"),
    "rma_const_z": MethodStyle("RMA (nominal z)", "#CC79A7", "rma", "screen", "_const_z"),
    "hmlp_enclr": MethodStyle("History-MLP (enc LR 1e-4)", "#882255", "history_mlp", "enclr"),
    "hmlp_kl005": MethodStyle("History-MLP (target_kl 0.05)", "#DDCC77", "history_mlp", "kl005"),
    "hmlp_nokl": MethodStyle("History-MLP (no target_kl)", "#44AA99", "history_mlp", "nokl"),
}

# probe features -> (display label, colour); learned representations reuse their method's colour
FEATURES: dict[str, tuple[str, str]] = {
    "hmlp_actor": ("History-MLP actor encoder", METHODS["history_mlp"].color),
    "hmlp_frozen_actor": ("Frozen (random) actor encoder", METHODS["hmlp_frozen"].color),
    "random_enc": ("Random encoder (control)", "#999999"),
    "raw_history": ("Raw history window (History-MLP rollouts)", "#AA4499"),
    "rma_raw_history": ("Raw history window (RMA rollouts)", "#117733"),
    "rma_zhat": ("RMA z_hat", METHODS["rma"].color),
}


def label(m: str) -> str:
    return METHODS[m].label if m in METHODS else FEATURES[m][0]


def color(m: str) -> str:
    return METHODS[m].color if m in METHODS else FEATURES[m][1]


def savefig(fig, stem: Path) -> list[Path]:
    """Save as PNG (300 dpi) and PDF; returns both paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    return paths


# ------------------------------------------------------------------------------------ evaluation data
def seed_dirs(run_dir: Path) -> list[Path]:
    return sorted((d for d in Path(run_dir).glob("seed_*") if d.is_dir()), key=lambda p: int(p.name.split("_")[1]))


def load_eval(run_dir: Path, suffix: str, max_steps: int, keep=None) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-seed summary (seed-level means over parameter sets) and the seed x parameter-set return matrix.

    Uses the same per-parameter aggregation as scripts/analyze_gap.py (per_param_survival), so the
    numbers match the existing gap summaries. `keep`: optional collection of param_idx; only those
    parameter sets enter the training-range means and the matrix (the nominal evaluation is unaffected).
    """
    rows, mats = [], []
    for sd in seed_dirs(run_dir):
        f = sd / f"eval_train_range{suffix}.csv"
        if not f.exists():
            continue
        s = per_param_survival(pd.read_csv(f), max_steps)
        if keep is not None:
            s = s[s.index.isin(list(keep))]
        nom = sd / f"eval_nominal{suffix}.csv"
        rows.append({"seed": int(sd.name.split("_")[1]), "return": s["return"].mean(), "length": s["length"].mean(),
                     "fall": s["fall"].mean(), "return_per_step": s["return_per_step"].mean(),
                     "nominal_return": float(pd.read_csv(nom)["return"].mean()) if nom.exists() else np.nan})
        mats.append(s["return"].to_numpy())
    return pd.DataFrame(rows), (np.stack(mats) if mats else np.empty((0, 0)))


def t_ci(values) -> tuple[float, float, float]:
    return one_sample_t(np.asarray(values, dtype=float))


# ------------------------------------------------------------------------------------ normalized score
def normalized_score(m, dr, oracle, n_boot: int = 10_000, seed: int = 0, near_zero: float = 0.1,
                     max_near_zero_frac: float = 0.05) -> dict:
    """score = (mean(m) - mean(dr)) / (mean(oracle) - mean(dr)) on seed-level values.

    Interval: percentile bootstrap, resampling the seeds of m, dr and oracle INDEPENDENTLY (n_boot times).
    Denominator check: the bootstrap distribution of (oracle - dr) is reported; the ratio is flagged as
    unreliable if the denominator's 95% interval includes 0, or if more than `max_near_zero_frac` of the
    bootstrap denominators have |value| < near_zero * |point denominator|.
    """
    m, dr, oracle = (np.asarray(x, dtype=float) for x in (m, dr, oracle))
    den = oracle.mean() - dr.mean()
    num = m.mean() - dr.mean()
    rng = np.random.default_rng(seed)
    bm = rng.choice(m, (n_boot, len(m))).mean(1)
    bd = rng.choice(dr, (n_boot, len(dr))).mean(1)
    bo = rng.choice(oracle, (n_boot, len(oracle))).mean(1)
    b_den = bo - bd
    with np.errstate(divide="ignore", invalid="ignore"):
        b_score = (bm - bd) / b_den
    den_lo, den_hi = np.quantile(b_den, [0.025, 0.975])
    near_frac = float(np.mean(np.abs(b_den) < near_zero * abs(den))) if den != 0 else 1.0
    unstable = bool(den == 0 or den_lo <= 0 <= den_hi or near_frac > max_near_zero_frac)
    finite = b_score[np.isfinite(b_score)]
    lo, hi = (np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan))
    return {"score": num / den if den != 0 else np.nan, "ci_lo": float(lo), "ci_hi": float(hi),
            "numerator": num, "denominator": den, "den_ci_lo": float(den_lo), "den_ci_hi": float(den_hi),
            "den_near_zero_frac": near_frac, "denominator_unstable": unstable, "n_boot": n_boot,
            "n_m": len(m), "n_dr": len(dr), "n_oracle": len(oracle)}


# ------------------------------------------------------------------------------------ learning curves
def bin_series(steps, values, bin_size: int, max_step: int) -> pd.Series:
    """Mean of `values` per bin of `bin_size` env steps; index = bin END step (bin_size, 2*bin_size, ...).

    Bin k covers (k-1)*bin_size < step <= k*bin_size, so every seed shares the same grid; bins with
    no finite value are NaN.
    """
    steps, values = np.asarray(steps, dtype=float), np.asarray(values, dtype=float)
    n_bins = int(np.ceil(max_step / bin_size))
    idx = np.ceil(steps / bin_size).astype(int)
    out = np.full(n_bins, np.nan)
    for k in range(1, n_bins + 1):
        v = values[(idx == k) & np.isfinite(values)]
        if len(v):
            out[k - 1] = v.mean()
    return pd.Series(out, index=np.arange(1, n_bins + 1) * bin_size)


def curve_band(binned: list[pd.Series]) -> pd.DataFrame:
    """Across seeds: mean and t 95% interval per bin (NaN interval with < 2 seeds in a bin)."""
    mat = pd.concat(binned, axis=1)
    rows = []
    for step, r in mat.iterrows():
        v = r.dropna().to_numpy()
        m, lo, hi = t_ci(v) if len(v) else (np.nan, np.nan, np.nan)
        rows.append({"step": step, "mean": m, "lo": lo, "hi": hi, "n_seeds": len(v)})
    return pd.DataFrame(rows)


def auc(binned: pd.Series, cutoff: int, bin_size: int) -> float:
    """Area under a binned curve up to `cutoff` steps (sum of bin means x bin size); NaN if any bin is missing."""
    part = binned[binned.index <= cutoff]
    if len(part) < cutoff // bin_size or part.isna().any():
        return float("nan")
    return float(part.sum() * bin_size)
