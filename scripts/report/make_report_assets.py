"""Build every table and figure used in the final report from EXISTING results (no training, no evaluation).

    .venv/Scripts/python.exe scripts/report/make_report_assets.py                 # writes results_replication/
    .venv/Scripts/python.exe scripts/report/make_report_assets.py --only-phase3   # redo only the Phase 3 figure

All numbers come from files under runs/ (per-run evaluation CSVs, progress logs, analysis outputs).
Quantities that cannot be computed from those files are reported as missing, never estimated.
See <out>/README.md (generated) for the list of outputs, their inputs and the statistics used.
The default output is results_replication/. Methods whose run directories do not exist (e.g. the History-MLP
variants, which were only run on an earlier machine; their summaries are in results_kl_variants/) are skipped and
listed in the README.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from dr_adapt.eval.diagnostics import one_sample_t  # noqa: E402
from dr_adapt.eval.plots import iqm_with_ci, seed_level_diff  # noqa: E402
from dr_adapt.eval.report import (FEATURES, METHODS, auc, bin_series, color, curve_band, label,  # noqa: E402
                                  load_eval, normalized_score, savefig, seed_dirs, t_ci)

MAIN_ROWS = ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma", "rma_true_z", "rma_const_z"]
PAIRS = [("rma", "history_mlp"), ("rma", "hmlp_frozen"), ("rma", "dr"), ("hmlp_frozen", "history_mlp"),
         ("hmlp_frozen", "dr"), ("history_mlp", "dr"), ("oracle", "dr"), ("oracle", "rma"),
         ("rma_true_z", "rma"), ("rma_true_z", "rma_const_z")]
RMA_FAMILY = {"rma", "rma_true_z", "rma_const_z"}  # evaluations of the same trained RMA models
METRICS = ["return", "length", "fall", "return_per_step"]
SCORE_METHODS = ["history_mlp", "hmlp_frozen", "rma", "rma_true_z", "rma_const_z", "hmlp_enclr", "hmlp_kl005",
                 "hmlp_nokl"]
CURVE_MAIN = ["dr", "oracle", "history_mlp", "hmlp_frozen", "rma"]
CURVE_APPENDIX = ["history_mlp", "hmlp_enclr", "hmlp_kl005", "hmlp_nokl", "hmlp_frozen"]
VARIANTS = ["hmlp_enclr", "hmlp_kl005", "hmlp_nokl"]
HEADLINE_PAIRS = ["rma-history_mlp", "hmlp_frozen-history_mlp", "rma-hmlp_frozen", "history_mlp-dr"]
COMPARE_METRICS = ["return", "return_per_step"]
PROBE_FEATURES = ["hmlp_actor", "hmlp_frozen_actor", "random_enc", "raw_history", "rma_raw_history", "rma_zhat"]

GENERATED: list[dict] = []  # (file, description, inputs) for results/README.md
CAPTIONS: dict[str, str] = {}  # figure stem -> caption text (results/captions.md)
STATS_NOTES: list[str] = []  # extra "Statistics" bullets of the optional parts (feasible-only, narrow vs wide)


def is_paired(a: str, b: str) -> bool:
    """Both are evaluations of the same trained models (RMA with z_hat / true z / nominal z)."""
    return a in RMA_FAMILY and b in RMA_FAMILY


def parse_pairs(specs) -> list[tuple[str, str]]:
    """["a:b", ...] -> [(a, b), ...] (treatment a minus control b)."""
    return [tuple(s.split(":", 1)) for s in specs]


def given(p) -> bool:
    """An optional path argument was set (empty string / None = not given) and exists."""
    return bool(p) and str(p) not in (".", "") and Path(p).exists()


def setting_text(root) -> tuple[str, str]:
    """(long, short) description of the experiment setting, read from <root>/eval_params.json and a DR config."""
    p = json.loads((Path(root) / "eval_params.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((seed_dirs(Path(root) / "dr")[0] / "config.yaml").read_text(encoding="utf-8"))
    r = p["ranges"]
    short = f"{p['env_id']}, gains {r['gain_range']}, mass {r['mass_range']}"
    long = (f"{short}, friction {r['friction_range']}, {int(cfg['run']['total_steps']) / 1e6:g}M steps, "
            f"target_kl = {cfg['ppo']['target_kl']}")
    return long, short


def finish(fig, stem: Path, caption: str, y: float, tight: bool = False) -> None:
    """Save <stem>_nocap.{png,pdf} (figure only) and <stem>.{png,pdf} (caption embedded below the axes);
    the caption text is also collected for results/captions.md."""
    if tight:
        fig.tight_layout()
    savefig(fig, stem.parent / f"{stem.name}_nocap")
    fig.text(0.01, y, caption, fontsize=7, va="top", wrap=True)
    savefig(fig, stem)
    plt.close(fig)
    CAPTIONS[stem.name] = caption


def note(path: Path, what: str, inputs: str) -> None:
    GENERATED.append({"file": Path(path).name, "what": what, "inputs": inputs})


def fmt_ci(m, lo, hi, f="{:.1f}") -> str:
    if not np.isfinite(m):
        return "n/a"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f.format(m)
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


# ============================================================================== inputs
def method_dir(m: str, roots: dict) -> Path:
    st = METHODS[m]
    return Path(roots[st.root]) / st.run_dir


def load_all(roots: dict, max_steps: int, keep=None) -> tuple[dict, dict]:
    """keep: optional param_idx subset (see load_eval)."""
    per_seed, mats = {}, {}
    for m, st in METHODS.items():
        d = method_dir(m, roots)
        if not d.exists():
            continue
        df, mat = load_eval(d, st.suffix, max_steps, keep)
        if len(df):
            per_seed[m], mats[m] = df, mat
    return per_seed, mats


# ============================================================================== 2. main table + pairwise
def main_table(per_seed, mats, out: Path, roots,
               setting: str = "Hopper-v5, gain range [0.3, 1.3], 2M steps, target_kl = 0.02") -> pd.DataFrame:
    iqm = iqm_with_ci({m: mats[m] for m in MAIN_ROWS if m in mats}, reps=2000)
    rows, md_rows = [], []
    for m in MAIN_ROWS:
        if m not in per_seed:
            continue
        s = per_seed[m]
        r = {"method": m, "label": label(m), "n_seeds": len(s)}
        md = {"Method": label(m), "Seeds": len(s)}
        for col, name, f in [("return", "Return (train range)", "{:.1f}"), ("length", "Episode length", "{:.1f}"),
                             ("fall", "Fall rate", "{:.3f}"), ("return_per_step", "Return per step", "{:.3f}"),
                             ("nominal_return", "Return (nominal params)", "{:.1f}")]:
            mean, lo, hi = t_ci(s[col].dropna())
            r.update({col: mean, f"{col}_lo": lo, f"{col}_hi": hi})
            md[name] = fmt_ci(mean, lo, hi, f)
        r.update({"iqm": iqm[m][0], "iqm_lo": iqm[m][1], "iqm_hi": iqm[m][2]})
        md["IQM return (rliable CI*)"] = fmt_ci(*iqm[m])
        rows.append(r)
        md_rows.append(md)
    df = pd.DataFrame(rows)
    df.to_csv(out / "main_table.csv", index=False)
    text = [f"# Main results ({setting})", "",
            "Deterministic evaluation on the 50 training-range parameter sets (2 episodes each) and on the nominal "
            "parameters (10 episodes). Each seed's value is the mean over parameter sets; cells show the mean over "
            "seeds with a t-distribution 95% interval over seeds.", "",
            md_table(pd.DataFrame(md_rows)), "",
            "\\* IQM over all (seed, parameter set) cells with rliable's stratified-bootstrap interval, which "
            "resamples seeds within each parameter set and keeps the parameter sets fixed; it is therefore narrower "
            "than the seed-level t intervals and should not be used alone for conclusions.",
            "RMA (true z) / RMA (nominal z) are evaluations of the same trained RMA models with z = mu(e) or "
            "z = mu(e_nominal) instead of z_hat (no extra training)."]
    (out / "main_table.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    inp = f"{roots['screen']}/<method>/seed_*/eval_*.csv, {roots['frozen']}/history_mlp_frozen/seed_*/eval_*.csv"
    note(out / "main_table.md", "main results table (mean + t CI over seeds, IQM + rliable CI)", inp)
    note(out / "main_table.csv", "same, machine readable", inp)
    return df


def pairwise_rows(per_seed, pairs=PAIRS, metrics=METRICS) -> pd.DataFrame:
    """Seed-level differences (Welch t; paired t as well for same-model pairs) for the pairs present in per_seed."""
    rows = []
    for a, b in pairs:
        if a not in per_seed or b not in per_seed:
            continue
        A, B = per_seed[a].set_index("seed"), per_seed[b].set_index("seed")
        for met in metrics:
            r = seed_level_diff(A[met].to_numpy(), B[met].to_numpy(), reps=2000)
            row = {"pair": f"{a}-{b}", "metric": met, "diff": r["diff"], "welch_lo": r["t_lo"], "welch_hi": r["t_hi"],
                   "n_a": r["n_treatment"], "n_b": r["n_control"], "paired_lo": np.nan, "paired_hi": np.nan}
            if is_paired(a, b):
                common = A.index.intersection(B.index)
                _, row["paired_lo"], row["paired_hi"] = one_sample_t((A.loc[common, met] - B.loc[common, met]).to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def pair_label(p: str) -> str:
    return " − ".join(label(x) for x in p.split("-"))


def show_pairs(df: pd.DataFrame) -> pd.DataFrame:
    show = df.copy()
    show["pair"] = [pair_label(p) for p in show["pair"]]
    for c in ["diff", "welch_lo", "welch_hi", "paired_lo", "paired_hi"]:
        show[c] = show[c].map(_num)
    return show


def pairwise(per_seed, out: Path, roots, pairs=PAIRS, metrics=METRICS) -> pd.DataFrame:
    df = pairwise_rows(per_seed, pairs, metrics)
    df.to_csv(out / "pairwise.csv", index=False)
    text = ["# Pairwise comparisons (seed level)", "",
            "Difference of seed-level means (training-range evaluation). `welch_*`: Welch t 95% interval over "
            "independent seeds. `paired_*`: paired t interval (only for pairs among RMA / RMA (true z) / RMA (nominal "
            "z), which are evaluations of the same trained models).", "",
            md_table(show_pairs(df)), "",
            f"Note: {len(df)} intervals are reported ({df.pair.nunique()} comparisons x {len(metrics)} metrics) and "
            "**no multiple-comparison correction** is applied; with unadjusted 95% intervals about 5% are expected to "
            "exclude 0 by chance."]
    (out / "pairwise.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    note(out / "pairwise.md", f"pairwise seed-level comparisons (Welch / paired t), {len(metrics)} metrics",
         f"{roots['screen']}, {roots['frozen']} (eval CSVs)")
    note(out / "pairwise.csv", "same, machine readable", "as above")
    return df


def consistency_check(pw: pd.DataFrame, reference_files: list[Path], gap_summaries: list[Path], out: Path,
                      tol: float = 0.01) -> pd.DataFrame:
    """Compare recomputed pairwise numbers with the existing analysis outputs; raise on any mismatch."""
    rows = []
    for f in reference_files:
        if not Path(f).exists():
            continue
        ref = pd.read_csv(f)
        for _, r in ref.iterrows():
            mine = pw[(pw.pair == r["pair"]) & (pw.metric == r["metric"])]
            if mine.empty:
                continue
            for c in ["diff", "welch_lo", "welch_hi"]:
                rows.append({"source": str(f), "pair": r["pair"], "metric": r["metric"], "quantity": c,
                             "reference": r[c], "recomputed": float(mine[c].iloc[0]),
                             "abs_diff": abs(r[c] - float(mine[c].iloc[0]))})
    for f in gap_summaries:  # the two headline numbers, read straight from the markdown reports
        if not Path(f).exists():
            continue
        txt = Path(f).read_text(encoding="utf-8")
        for pair in HEADLINE_PAIRS:
            mt = re.search(rf"^\s*{re.escape(pair)}\s+return\s+(-?[\d.]+)", txt, re.M)
            mine = pw[(pw.pair == pair) & (pw.metric == "return")]
            if mt and not mine.empty:
                rows.append({"source": str(f), "pair": pair, "metric": "return", "quantity": "diff (markdown)",
                             "reference": float(mt.group(1)), "recomputed": float(mine["diff"].iloc[0]),
                             "abs_diff": abs(float(mt.group(1)) - float(mine["diff"].iloc[0]))})
    df = pd.DataFrame(rows)
    ok = bool(len(df)) and bool((df["abs_diff"] <= tol).all())
    lines = ["# Consistency check: recomputed pairwise numbers vs existing analysis outputs", "",
             f"Tolerance {tol}. Result: **{'PASS' if ok else 'FAIL'}** ({len(df)} numbers compared).", "",
             md_table(df.assign(reference=df.reference.round(4), recomputed=df.recomputed.round(4),
                                abs_diff=df.abs_diff.map(lambda v: f"{v:.2e}"))) if len(df) else "(no reference files)"]
    (out / "consistency_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(out / "consistency_check.md", "recomputed pairwise numbers vs existing gap summaries / phase2_pairs.csv",
         ", ".join(str(f) for f in [*reference_files, *gap_summaries]))
    if not ok:
        raise SystemExit("consistency check FAILED -- see consistency_check.md")
    return df


# ============================================================================== 3. normalized score
def normalized_scores(per_seed, out: Path, metric: str, stem: str, n_boot: int) -> pd.DataFrame:
    dr, orc = per_seed["dr"][metric].to_numpy(), per_seed["oracle"][metric].to_numpy()
    rows = []
    for m in SCORE_METHODS:
        if m in per_seed:
            r = normalized_score(per_seed[m][metric].to_numpy(), dr, orc, n_boot=n_boot, seed=0)
            rows.append({"method": m, "label": label(m), **r})
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{stem}.csv", index=False)
    den = df.iloc[0]
    status = ("**UNSTABLE denominator: ratio intervals are unreliable**" if den.denominator_unstable
              else "stable (95% interval excludes 0 and < 5% of bootstrap denominators are near 0)")
    md = pd.DataFrame({
        "Method": df["label"], "Seeds": df["n_m"],
        "Score": [f"{v:.3f}" for v in df.score],
        "Bootstrap 95% interval": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(df.ci_lo, df.ci_hi)],
        "Note": ["denominator unstable, ratio interval unreliable" if u else "" for u in df.denominator_unstable]})
    name = "return" if metric == "return" else "return per step"
    text = [f"# Normalized score ({name})", "",
            f"score(M) = (mean_M − mean_DR) / (mean_Oracle − mean_DR), with seed-level means of the {name} over all "
            "50 training-range parameter sets. 0 = DR, 1 = Oracle. Interval: percentile bootstrap with "
            f"{n_boot} replicates, resampling the seeds of M, DR and Oracle independently.", "",
            f"**Denominator** Oracle − DR = {den.denominator:.3f}, bootstrap 95% interval "
            f"[{den.den_ci_lo:.3f}, {den.den_ci_hi:.3f}]; fraction of bootstrap denominators with |value| < 10% of the "
            f"point value: {den.den_near_zero_frac:.3f}. Status: {status}.", "",
            md_table(md), ""]
    (out / f"{stem}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    note(out / f"{stem}.md", f"normalized score on {name} with bootstrap interval and denominator check",
         "eval CSVs of all methods (see main_table)")
    note(out / f"{stem}.csv", "same, machine readable (includes denominator bootstrap diagnostics)", "as above")
    return df


# ============================================================================== 4. learning curves
def curves_for(m: str, roots, bin_size: int, max_step: int) -> tuple[list[pd.Series], dict]:
    info = {}
    binned = []
    for sd in seed_dirs(method_dir(m, roots)):
        p = sd / "progress.csv"
        if p.exists():
            d = pd.read_csv(p)
            binned.append(bin_series(d.global_step, d.episodic_return_mean, bin_size, max_step))
        if m == "rma":
            cfg = yaml.safe_load((sd / "config.yaml").read_text(encoding="utf-8"))
            info.setdefault("phase1_end", set()).add(cfg["rma"]["phase1_env_steps"])
            info.setdefault("phase2_action", set()).add(cfg["rma"]["phase2_action"])
            p2 = sd / "progress_phase2.csv"
            if p2.exists():
                d2 = pd.read_csv(p2)
                info.setdefault("phase2", []).append(bin_series(d2.global_step, d2.episodic_return_mean, bin_size,
                                                                max_step))
    return binned, info


def plot_curves(methods, roots, out: Path, stem: str, title: str, bin_size: int, max_step: int, caption: list[str]):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    curve_rows, rma_info = [], {}
    for m in methods:
        binned, info = curves_for(m, roots, bin_size, max_step)
        if not binned:
            continue
        band = curve_band(binned)
        band = band[band.n_seeds > 0]
        if m == "rma":
            rma_info = info
            end = min(info["phase1_end"])
            band = band[band.step <= end]
        name = "RMA phase 1 (true z)" if m == "rma" else label(m)
        ax.plot(band.step, band["mean"], color=color(m), lw=1.6, label=f"{name} (n={len(binned)})")
        ax.fill_between(band.step, band.lo, band.hi, color=color(m), alpha=0.2, lw=0)
        curve_rows.append(band.assign(method=m, series="training (stochastic policy)"))
        if m == "rma" and info.get("phase2"):
            b2 = curve_band(info["phase2"])
            b2 = b2[b2.n_seeds > 0]
            ax.plot(b2.step, b2["mean"], color=color(m), lw=1.2, ls="--",
                    label="RMA phase 2 (separate log: deterministic actions with z_hat)")
            curve_rows.append(b2.assign(method=m, series="rma phase 2 (deterministic, z_hat)"))
    if rma_info:
        for x in sorted(rma_info["phase1_end"]):
            ax.axvline(x, color=color("rma"), ls=":", lw=1)
        ax.text(min(rma_info["phase1_end"]), ax.get_ylim()[1], " RMA phase 1 | phase 2", color=color("rma"),
                fontsize=7, va="top")
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"training episodic return ({bin_size // 1000}k-step bins)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    finish(fig, out / stem, " ".join(caption), y=-0.02)
    return pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame(), rma_info


def learning_curves(roots, out: Path, bin_size: int, max_step: int, setting: str = "Hopper-v5, gains [0.3, 1.3]"):
    base_cap = ["Training returns of the stochastic (sampled-action) policy on randomized dynamics, from progress.csv; "
                "these are NOT the deterministic evaluation returns of the main table.",
                "Each seed is averaged within 20k-step bins on a common grid; line = mean over seeds, band = t 95% "
                "interval over seeds."]
    rma_cap = ["RMA: the solid curve is phase 1, trained with the TRUE z = mu(e) (privileged), so it is not directly "
               "comparable to the other methods; the dotted vertical line marks the end of phase 1 (from config).",
               "RMA phase 2 has no training-return record in progress.csv; its separate log (progress_phase2.csv) "
               "records returns of the frozen policy acting with DETERMINISTIC mean actions and z_hat (dashed), a "
               "different quantity."]
    main, rma_info = plot_curves(CURVE_MAIN, roots, out, "fig_learning_curves",
                                 f"Learning curves ({setting})", bin_size, max_step, base_cap + rma_cap)
    frames = [main]
    if any(seed_dirs(method_dir(m, roots)) for m in VARIANTS):
        app, _ = plot_curves(CURVE_APPENDIX, roots, out, "fig_learning_curves_appendix",
                             "History-MLP variants (appendix)", bin_size, max_step, base_cap)
        frames.append(app)
        note(out / "fig_learning_curves_appendix.png", "learning curves of the History-MLP variants (+ .pdf)",
             "runs/hmlp_*/history_mlp/seed_*/progress.csv, runs/screen_hopper/history_mlp")
    pd.concat(frames).drop_duplicates(["method", "series", "step"]).to_csv(out / "learning_curves.csv", index=False)
    note(out / "fig_learning_curves.png", "learning curves: DR, Oracle, History-MLP, frozen encoder, RMA (+ .pdf)",
         "<root>/<method>/seed_*/progress.csv (+ RMA progress_phase2.csv, config.yaml)")
    note(out / "learning_curves.csv", "binned curve values plotted in the learning-curve figure(s)", "as above")

    rows = []
    for m in dict.fromkeys(CURVE_MAIN + CURVE_APPENDIX):
        binned, _ = curves_for(m, roots, bin_size, max_step)
        if not binned:
            continue
        for cutoff in (1_000_000, 2_000_000):
            vals = []
            for b in binned:
                if m == "rma" and cutoff > min(rma_info.get("phase1_end", {cutoff})):
                    vals.append(np.nan)  # phase 1 ends before the cutoff; phase 2 is a different quantity
                else:
                    vals.append(auc(b, cutoff, bin_size))
            v = np.asarray(vals, dtype=float)
            mean, lo, hi = t_ci(v[np.isfinite(v)]) if np.isfinite(v).any() else (np.nan, np.nan, np.nan)
            rows.append({"method": m, "label": label(m), "cutoff_steps": cutoff, "n_seeds": int(np.isfinite(v).sum()),
                         "auc_mean": mean, "auc_lo": lo, "auc_hi": hi,
                         "mean_return_over_window": mean / cutoff if np.isfinite(mean) else np.nan,
                         "note": ("RMA phase 1 uses the true z" if m == "rma" and cutoff <= 1_000_000 else
                                  "not reported: RMA phase 1 ends at 1.5M; phase 2 has no stochastic training return"
                                  if m == "rma" else "")})
    pd.DataFrame(rows).to_csv(out / "auc.csv", index=False)
    note(out / "auc.csv", "area under the training curve per seed (1M / 2M cut-off), mean + t CI over seeds",
         "progress.csv of every method")
    return rma_info


# ============================================================================== 5. KL trigger
def load_kl_module():
    path = Path(__file__).resolve().parents[1] / "diagnose" / "kl_early_stop.py"
    spec = importlib.util.spec_from_file_location("kl_early_stop", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kl_figure(roots, kl_dir: Path, out: Path):
    """Actual early-stop fraction over training, from the outputs of scripts/diagnose/kl_early_stop.py (task A).

    The binned values are READ from <kl_dir>/kl_early_stop_binned.csv; if that file does not exist, the KL script
    is run first (it only reads progress.csv / config.yaml) and writes into kl_dir."""
    kl = load_kl_module()
    kl_dir = Path(kl_dir)
    if not (kl_dir / "kl_early_stop_binned.csv").exists():
        kl.main(["--out", str(kl_dir), "--screen", str(roots["screen"]), "--frozen", str(roots["frozen"])])
    binned = pd.read_csv(kl_dir / "kl_early_stop_binned.csv")
    per_seed = pd.read_csv(kl_dir / "kl_early_stop_per_seed.csv")
    bins = np.diff(sorted(binned.step.unique()))
    bin_size = int(bins[0]) if len(bins) else 0
    lr_info = {"anneal": set(), "first": np.nan, "last": np.nan}
    for m in dict.fromkeys(binned.method):
        for sd in seed_dirs(method_dir(m, roots)):
            cfg = yaml.safe_load((sd / "config.yaml").read_text(encoding="utf-8"))
            lr_info["anneal"].add(bool(cfg["ppo"]["anneal_lr"]))
            if np.isnan(lr_info["first"]) and m != "rma":
                p = pd.read_csv(sd / "progress.csv", usecols=["learning_rate"])
                lr_info["first"], lr_info["last"] = p.learning_rate.iloc[0], p.learning_rate.iloc[-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    kl.plot_trigger(binned, ax, bin_size)
    ue = sorted(per_seed.update_epochs.unique())
    tk = sorted(per_seed.target_kl.unique())
    cap = (f"Share of PPO iterations that stopped before update_epochs = {', '.join(map(str, ue))} because approx_kl "
           f"exceeded target_kl = {', '.join(map(str, tk))}, read directly from the logged epochs_done (no "
           f"inference). Each seed is averaged within {bin_size // 1000}k-step bins; line = mean over seeds, band = t "
           "95% interval over seeds. RMA: phase 1 only (PPO with the true z); phase 2 is not a PPO update. Whole-run "
           "and per-phase values, the approx_kl > target_kl proxy and Welch comparisons are in kl_early_stop.md.")
    if lr_info["anneal"] == {True} and np.isfinite(lr_info["first"]):
        cap += (f" All runs use a linearly annealed learning rate (anneal_lr: true; logged rate "
                f"{lr_info['first']:.1e} at the first iteration and {lr_info['last']:.1e} at the last of a 2M-step "
                "run), so the decline of the curves towards the end of training coincides with the shrinking update "
                "size and should not be read as a change in the methods' behaviour alone.")
    elif lr_info["anneal"]:
        cap += f" anneal_lr settings of the plotted runs: {sorted(lr_info['anneal'])}."
    finish(fig, out / "fig_kl_trigger", cap, y=-0.03)
    src = f"{kl_dir}/kl_early_stop_binned.csv (scripts/diagnose/kl_early_stop.py)"
    note(out / "fig_kl_trigger.png", "actual target_kl early-stop fraction over training, all methods (+ .pdf)", src)
    if kl_dir.resolve() == out.resolve():
        for f, what in [("kl_early_stop.md", "KL early stopping: per method, per phase, Welch comparisons"),
                        ("kl_early_stop.csv", "same, method level (mean + t CI over seeds), machine readable"),
                        ("kl_early_stop_per_seed.csv", "per-seed values for every window"),
                        ("kl_early_stop_pairs.csv", "Welch comparisons, machine readable"),
                        ("kl_early_stop_binned.csv", "100k-step bins (plotted in fig_kl_trigger)")]:
            note(out / f, what, "<root>/<method>/seed_*/progress.csv + config.yaml (scripts/diagnose/kl_early_stop.py)")


# ============================================================================== 6. other figures
def fig_main_returns(per_seed, out: Path):
    methods = [m for m in ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma"] if m in per_seed]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rng = np.random.default_rng(0)
    for ax, col, ttl in [(axes[0], "return", "Return (training-range parameter sets)"),
                         (axes[1], "return_per_step", "Return per step (return / episode length)")]:
        for i, m in enumerate(methods):
            v = per_seed[m][col].to_numpy()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=color(m), alpha=0.75, zorder=3)
            mean, lo, hi = t_ci(v)
            ax.errorbar(i + 0.3, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color="k", ms=4, capsize=3, zorder=4)
        ax.set_xticks(range(len(methods)), [label(m) for m in methods], rotation=30, ha="right", fontsize=7)
        ax.set_title(ttl, fontsize=9)
    finish(fig, out / "fig_main_returns", "Dots: one training seed (mean over 50 parameter sets x 2 deterministic "
           "episodes). Black: mean over seeds with t 95% interval. Axes are matplotlib defaults (not truncated for "
           "emphasis).", y=-0.12, tight=True)
    note(out / "fig_main_returns.png", "seed-level return and return-per-step of the main methods (+ .pdf)",
         "eval CSVs (as main_table)")


def fig_probe(probe_files: list[Path], out: Path):
    frames = [pd.read_csv(f) for f in probe_files if given(f)]
    if not frames:
        return
    ps = pd.concat(frames)
    ps = ps.drop_duplicates(["feature", "seed"])  # random_enc / raw_history exist in both roots: keep the first
    dims = [c for c in ps.columns if c.startswith("r2_") and c != "r2_mean"] + ["r2_mean"]
    feats = [f for f in PROBE_FEATURES if f in set(ps.feature)]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(feats)
    rows = []
    for i, f in enumerate(feats):
        s = ps[ps.feature == f]
        stats = [t_ci(s[d].to_numpy()) for d in dims]
        m = np.array([x[0] for x in stats])
        err = np.array([[x[0] - x[1] for x in stats], [x[2] - x[0] for x in stats]])
        ax.bar(np.arange(len(dims)) + (i - (len(feats) - 1) / 2) * w, m, w, yerr=np.nan_to_num(err), capsize=2,
               color=color(f), label=f"{label(f)} (n={len(s)})")
        rows += [{"feature": f, "dimension": d, "mean": x[0], "lo": x[1], "hi": x[2], "n_seeds": len(s)}
                 for d, x in zip(dims, stats)]
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(dims)), [d[3:] for d in dims], rotation=20, fontsize=8)
    ax.set_ylabel("held-out R² (group CV over parameter sets)")
    ax.set_title("Linear decodability of the dynamics parameters e (t ≥ 50)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    finish(fig, out / "fig_probe", "Ridge probes, 5-fold CV over parameter sets; bars = mean over seeds, error bars = "
           "t 95% interval over seeds. Negative R² = worse than predicting the mean. Random encoder and raw history "
           "(History-MLP rollouts) are taken from the main History-MLP runs.", y=-0.06)
    pd.DataFrame(rows).to_csv(out / "probe_r2.csv", index=False)
    note(out / "fig_probe.png", "probe R² per parameter dimension and feature (+ .pdf)", ", ".join(map(str, probe_files)))
    note(out / "probe_r2.csv", "values plotted in fig_probe", "as above")


def fig_ablation(ablation_files: dict, out: Path):
    rows = []
    for m, f in ablation_files.items():
        if given(f):
            d = pd.read_csv(f)
            d = d[d.metric == "return"]
            rows += [{"method": m, **r} for r in d.to_dict("records")]
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "history_ablation.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    comps = list(dict.fromkeys(df.comparison))
    for j, c in enumerate(comps):
        for i, m in enumerate(ablation_files):
            r = df[(df.method == m) & (df.comparison == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = j + (i - 0.5) * 0.25
            ax.errorbar(r.mean_diff, y, xerr=[[r.mean_diff - r.paired_t_lo], [r.paired_t_hi - r.mean_diff]], fmt="o",
                        color=color(m), capsize=3, label=label(m) if j == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(comps)), comps)
    ax.set_xlabel("return difference (paired t 95% interval over seeds)")
    ax.set_title("History ablation (evaluation only)", fontsize=10)
    ax.legend(fontsize=7)
    finish(fig, out / "fig_ablation", "Points: mean over seeds of the paired return difference, with a paired t 95% "
           "interval over seeds. normal − zero: history and mask set to zero; normal − shuffled: history from a "
           "shadow episode on a different parameter set. Same 50 parameter sets and episode seeds as the main "
           "evaluation.", y=-0.1)
    note(out / "fig_ablation.png", "history ablation, paired t intervals (+ .pdf)", ", ".join(map(str, ablation_files.values())))
    note(out / "history_ablation.csv", "values plotted in fig_ablation", "as above")


def fig_phase3(phase3_dir: Path, out: Path) -> bool:
    """Phase 3 figure from the analyze_phase3.py outputs; returns False (nothing written) if they do not exist."""
    ex_f = phase3_dir / "extrap_per_seed.csv"
    if not given(phase3_dir) or not ex_f.exists():
        return False
    ex = pd.read_csv(ex_f)
    summary = (phase3_dir / "phase3_summary.md")
    n_int = None
    if summary.exists():
        mt = re.search(r"number of pairwise intervals in this report: (\d+)", summary.read_text(encoding="utf-8"))
        n_int = int(mt.group(1)) if mt else None
    ch = {t: pd.read_csv(phase3_dir / f"change_per_seed_t{t}.csv") for t in (300, 150)
          if (phase3_dir / f"change_per_seed_t{t}.csv").exists()}
    methods = [m for m in ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma", "rma_true_z"]
               if m in set(ex.method)]
    fig, axes = plt.subplots(1, 1 + len(ch), figsize=(5.5 + 4.2 * len(ch), 4.2), squeeze=False)
    conds = list(dict.fromkeys(ex.condition))
    rows = []
    ax = axes[0, 0]
    for i, m in enumerate(methods):
        stats = [t_ci(ex[(ex.method == m) & (ex.condition == c)]["return"].to_numpy()) for c in conds]
        y = np.arange(len(conds)) + (i - (len(methods) - 1) / 2) * 0.12
        mm = np.array([s[0] for s in stats])
        ax.errorbar(mm, y, xerr=np.nan_to_num([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]),
                    fmt="o", ms=3, color=color(m), capsize=1.5, lw=0.8, label=label(m))
        rows += [{"panel": "extrapolation", "condition": c, "method": m, "mean": s[0], "lo": s[1], "hi": s[2],
                  "n_seeds_with_data": int(ex[(ex.method == m) & (ex.condition == c)]["return"].notna().sum())}
                 for c, s in zip(conds, stats)]
    ax.set_yticks(range(len(conds)), conds, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("return (mean over seeds, t 95% CI)")
    ax.set_title("(a) Extrapolation beyond the training range", fontsize=9)
    ax.legend(fontsize=6)
    for k, (t0, d) in enumerate(sorted(ch.items(), reverse=True), start=1):
        ax = axes[0, k]
        cs = sorted(d.condition.unique())
        for i, m in enumerate(methods):
            stats = [t_ci(d[(d.method == m) & (d.condition == c)]["d_survival_after"].dropna().to_numpy()) for c in cs]
            y = np.arange(len(cs)) + (i - (len(methods) - 1) / 2) * 0.12
            mm = np.array([s[0] for s in stats])
            ax.errorbar(mm, y, xerr=np.nan_to_num([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]),
                        fmt="o", ms=3, color=color(m), capsize=1.5, lw=0.8)
            for c, s_ in zip(cs, stats):
                sub = d[(d.method == m) & (d.condition == c)]
                rows.append({"panel": f"change T0={t0}", "condition": c, "method": m, "mean": s_[0], "lo": s_[1],
                             "hi": s_[2], "n_seeds_with_data": int(sub["d_survival_after"].notna().sum()),
                             "n_eps_reached_T0": int(round((sub["reached_frac"] * sub["n_eps"]).sum()))})
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(cs)), cs, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("steps survived after T0: change − no-change control")
        ax.set_title(f"(b) Mid-episode gain drop at T0 = {t0}", fontsize=9)
    plotted = pd.DataFrame(rows)
    few = plotted[(plotted.panel != "extrapolation") & (plotted.n_eps_reached_T0 < 30)] if "n_eps_reached_T0" in plotted else []
    few_txt = ("; ".join(sorted({f"{label(m)} at T0={p.split('=')[1]}" for m, p in zip(few.method, few.panel)}))
               if len(few) else "")
    cap = ("Values from the Phase 3 per-seed tables (mean over seeds, t 95% interval over seeds). Mid-episode panels "
           "use only episodes alive at T0 and compare each episode with its no-change control; methods that often "
           "fall before T0 contribute few episodes (see n_eps_reached_T0 / n_seeds_with_data in phase3_plotted.csv"
           + (f"; fewer than 30 episodes reached T0 in some condition for: {few_txt}" if few_txt else "") + "). "
           f"Multiple comparisons: the Phase 3 summary reports {n_int if n_int else 'many'} unadjusted pairwise "
           "intervals; individual differences should be treated as exploratory.")
    finish(fig, out / "fig_phase3", cap, y=-0.03, tight=True)
    plotted.to_csv(out / "phase3_plotted.csv", index=False)
    note(out / "fig_phase3.png", "Phase 3: extrapolation returns and mid-episode survival change (+ .pdf)", str(phase3_dir))
    note(out / "phase3_plotted.csv", "values plotted in fig_phase3", "as above")
    return True


# ============================================================================== Mac vs Windows
def _sig(lo: float, hi: float) -> str:
    """'+' / '−' if the 95% interval excludes 0 on that side, 'n.s.' if it contains 0, 'n/a' without an interval."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    return "+" if lo > 0 else ("−" if hi < 0 else "n.s.")


def _num(v: float) -> str:
    return "" if not np.isfinite(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")


def compare_runs(pw_a: pd.DataFrame, pw_b: pd.DataFrame, metrics=COMPARE_METRICS,
                 names: tuple[str, str] = ("mac", "win")) -> pd.DataFrame:
    """Side-by-side pairwise results of two builds (a = Mac, b = Windows by default; `names` sets the column
    prefixes) for the pairs present in both, in the order of pw_b.

    direction_same: the two differences have the same sign. significance_same: the Welch 95% intervals give the
    same verdict ('+', '−' or 'n.s.'); for the same-model pairs the paired-t verdicts are compared as well."""
    na, nb = names
    rows = []
    for pair in dict.fromkeys(pw_b.pair):
        for met in metrics:
            a = pw_a[(pw_a.pair == pair) & (pw_a.metric == met)]
            b = pw_b[(pw_b.pair == pair) & (pw_b.metric == met)]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            row = {"pair": pair, "metric": met,
                   f"{na}_diff": a["diff"], f"{na}_welch_lo": a.welch_lo, f"{na}_welch_hi": a.welch_hi,
                   f"{na}_n": int(a.n_a),
                   f"{nb}_diff": b["diff"], f"{nb}_welch_lo": b.welch_lo, f"{nb}_welch_hi": b.welch_hi,
                   f"{nb}_n": int(b.n_a),
                   f"{na}_sig": _sig(a.welch_lo, a.welch_hi), f"{nb}_sig": _sig(b.welch_lo, b.welch_hi)}
            row["direction_same"] = bool(np.sign(a["diff"]) == np.sign(b["diff"]))
            row["significance_same"] = row[f"{na}_sig"] == row[f"{nb}_sig"]
            pa = _sig(a.get("paired_lo", np.nan), a.get("paired_hi", np.nan))
            pb = _sig(b.get("paired_lo", np.nan), b.get("paired_hi", np.nan))
            row.update({f"{na}_paired_sig": pa, f"{nb}_paired_sig": pb,
                        "paired_significance_same": (pa == pb) if "n/a" not in (pa, pb) else np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def _ci_text(d, lo, hi) -> str:
    return f"{_num(d)} [{_num(lo)}, {_num(hi)}]"


def side_by_side_md(cmp_: pd.DataFrame, names: tuple[str, str], titles: tuple[str, str]) -> list[str]:
    """Markdown table + one-line summary of a compare_runs() result."""
    na, nb = names
    show = pd.DataFrame({
        "Pair": [pair_label(p) for p in cmp_.pair], "Metric": cmp_.metric,
        f"{titles[0]} diff [Welch 95%]": [_ci_text(*r) for r in zip(cmp_[f"{na}_diff"], cmp_[f"{na}_welch_lo"],
                                                                      cmp_[f"{na}_welch_hi"])],
        f"{titles[0]} n": cmp_[f"{na}_n"],
        f"{titles[1]} diff [Welch 95%]": [_ci_text(*r) for r in zip(cmp_[f"{nb}_diff"], cmp_[f"{nb}_welch_lo"],
                                                                      cmp_[f"{nb}_welch_hi"])],
        f"{titles[1]} n": cmp_[f"{nb}_n"],
        "Direction same": ["yes" if v else "**no**" for v in cmp_.direction_same],
        "Significance same": ["yes" if s else f"**no** ({a} vs {b})"
                              for s, a, b in zip(cmp_.significance_same, cmp_[f"{na}_sig"], cmp_[f"{nb}_sig"])]})
    dd, ds = cmp_[~cmp_.direction_same], cmp_[~cmp_.significance_same]
    lines = [md_table(show), "",
             f"Summary: {len(cmp_)} comparisons; direction differs in {len(dd)}"
             + (" (" + ", ".join(f"{p} / {m}" for p, m in zip(dd.pair, dd.metric)) + ")" if len(dd) else "")
             + f"; Welch significance verdict differs in {len(ds)}"
             + (" (" + ", ".join(f"{p} / {m}" for p, m in zip(ds.pair, ds.metric)) + ")" if len(ds) else "") + ".", ""]
    paired = cmp_[(cmp_[f"{na}_paired_sig"] != "n/a") | (cmp_[f"{nb}_paired_sig"] != "n/a")]
    if len(paired):
        lines += ["Same-model pairs (RMA evaluation variants) also have a paired t interval (`+` / `−` / `n.s.`; "
                  "n/a = no paired interval in that build):", "",
                  md_table(pd.DataFrame({"Pair": [pair_label(p) for p in paired.pair], "Metric": paired.metric,
                                         f"{titles[0]} paired": paired[f"{na}_paired_sig"],
                                         f"{titles[1]} paired": paired[f"{nb}_paired_sig"],
                                         "Same": ["n/a" if pd.isna(v) else ("yes" if v else "**no**")
                                                  for v in paired.paired_significance_same]})), ""]
    return lines


def kl_mac_vs_windows(mac_kl: Path, kl_dir: Path) -> list[str]:
    """Markdown lines: KL proxy (and, where the Mac runs logged it, the actual early stop) per method, both builds."""
    if not (given(mac_kl) and (Path(kl_dir) / "kl_early_stop_per_seed.csv").exists()):
        return []
    mac = pd.read_csv(mac_kl)
    win = pd.read_csv(Path(kl_dir) / "kl_early_stop_per_seed.csv")
    win = win[win.window == "all"]
    rows = []
    for m in [x for x in dict.fromkeys(mac["set"]) if x in set(win.method)]:
        a, b = mac[mac["set"] == m], win[win.method == m]
        for q_mac, q_win, name in [("kl_trigger_proxy", "kl_proxy_frac", "proxy: approx_kl > target_kl"),
                                   ("early_stop_exact", "early_stop_frac", "actual early-stop fraction"),
                                   ("mean_epochs_done", "mean_epochs_done", "mean epochs done")]:
            va = a[q_mac].dropna().to_numpy()
            rows.append({"Method": label(m), "Quantity": name,
                         "Mac": fmt_ci(*t_ci(va), "{:.3f}") + f" (n={len(va)})" if len(va) else "not logged",
                         "Windows": fmt_ci(*t_ci(b[q_win].to_numpy()), "{:.3f}") + f" (n={len(b)})"})
    lines = ["## KL early stopping, whole run", "",
             f"Mac: `{mac_kl}` (per-seed values; DR and History-MLP did not log epochs_done there). Windows: "
             f"`{Path(kl_dir) / 'kl_early_stop_per_seed.csv'}`. Mean over seeds with t 95% interval.", "",
             md_table(pd.DataFrame(rows)), ""]
    pr = []
    for a_, b_ in [("history_mlp", "dr"), ("hmlp_frozen", "dr"), ("history_mlp", "hmlp_frozen")]:
        va, vb = mac[mac["set"] == a_]["kl_trigger_proxy"].dropna(), mac[mac["set"] == b_]["kl_trigger_proxy"].dropna()
        wa, wb = win[win.method == a_]["kl_proxy_frac"], win[win.method == b_]["kl_proxy_frac"]
        if min(len(va), len(vb), len(wa), len(wb)) == 0:
            continue
        rm, rw = seed_level_diff(va.to_numpy(), vb.to_numpy(), reps=2000), seed_level_diff(wa.to_numpy(), wb.to_numpy(),
                                                                                           reps=2000)
        sm, sw = _sig(rm["t_lo"], rm["t_hi"]), _sig(rw["t_lo"], rw["t_hi"])
        pr.append({"Pair": f"{label(a_)} − {label(b_)}", "Mac (proxy)": fmt_ci(rm["diff"], rm["t_lo"], rm["t_hi"], "{:.3f}"),
                   "Windows (proxy)": fmt_ci(rw["diff"], rw["t_lo"], rw["t_hi"], "{:.3f}"),
                   "Direction same": "yes" if np.sign(rm["diff"]) == np.sign(rw["diff"]) else "**no**",
                   "Significance same": "yes" if sm == sw else f"**no** ({sm} vs {sw})"})
    if pr:
        lines += ["Proxy differences (Welch t 95% interval over seeds; the proxy is the only quantity available for "
                  "every method on both machines):", "", md_table(pd.DataFrame(pr)), ""]
    return lines


def comparison_mac_vs_windows(pw: pd.DataFrame, mac_pairwise: Path, out: Path, mac_kl: Path, kl_dir: Path):
    if not given(mac_pairwise):
        return None
    mac = pd.read_csv(mac_pairwise)
    cmp_ = compare_runs(mac, pw)
    cmp_.to_csv(out / "comparison_mac_vs_windows.csv", index=False)

    def ci(d, lo, hi):
        return f"{_num(d)} [{_num(lo)}, {_num(hi)}]"

    show = pd.DataFrame({
        "Pair": [" − ".join(label(x) for x in p.split("-")) for p in cmp_.pair], "Metric": cmp_.metric,
        "Mac diff [Welch 95%]": [ci(*r) for r in zip(cmp_.mac_diff, cmp_.mac_welch_lo, cmp_.mac_welch_hi)],
        "Mac n": cmp_.mac_n,
        "Windows diff [Welch 95%]": [ci(*r) for r in zip(cmp_.win_diff, cmp_.win_welch_lo, cmp_.win_welch_hi)],
        "Windows n": cmp_.win_n,
        "Direction same": ["yes" if v else "**no**" for v in cmp_.direction_same],
        "Significance same": ["yes" if s else f"**no** ({a} vs {b})"
                              for s, a, b in zip(cmp_.significance_same, cmp_.mac_sig, cmp_.win_sig)]})
    paired = cmp_[cmp_.mac_paired_sig != "n/a"]
    diff_dir = cmp_[~cmp_.direction_same]
    diff_sig = cmp_[~cmp_.significance_same]
    lines = ["# Mac (original runs) vs Windows (replication): pairwise comparisons", "",
             f"Mac: `{mac_pairwise}` (seeds per method as in column `Mac n`). Windows: `{out / 'pairwise.csv'}` (this "
             "build). Both are seed-level differences of means on the 50 training-range parameter sets with Welch t "
             "95% intervals, computed by the same script. Significance column: `+` / `−` = the interval excludes 0 "
             "on that side, `n.s.` = it contains 0. The two builds use different seed counts and different machines; "
             "this table only reports agreement and does not draw conclusions.", "",
             md_table(show), "",
             f"Summary: {len(cmp_)} comparisons; direction differs in {len(diff_dir)}"
             + (" (" + ", ".join(f"{p} / {m}" for p, m in zip(diff_dir.pair, diff_dir.metric)) + ")" if len(diff_dir) else "")
             + f"; Welch significance verdict differs in {len(diff_sig)}"
             + (" (" + ", ".join(f"{p} / {m}" for p, m in zip(diff_sig.pair, diff_sig.metric)) + ")" if len(diff_sig) else "")
             + ".", ""]
    if len(paired):
        lines += ["Same-model pairs (RMA evaluation variants) also have a paired t interval:", "",
                  md_table(pd.DataFrame({"Pair": paired.pair, "Metric": paired.metric, "Mac paired": paired.mac_paired_sig,
                                         "Windows paired": paired.win_paired_sig,
                                         "Same": ["yes" if v else "**no**" for v in paired.paired_significance_same]})),
                  ""]
    lines += kl_mac_vs_windows(mac_kl, kl_dir)
    (out / "comparison_mac_vs_windows.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(out / "comparison_mac_vs_windows.md", "Mac vs Windows: main pairwise comparisons (return, return per step) "
         "and KL early stopping side by side, with direction / significance agreement", f"{mac_pairwise}, {mac_kl}, "
         "pairwise.csv, kl_early_stop_per_seed.csv")
    note(out / "comparison_mac_vs_windows.csv", "same (pairwise part), machine readable", "as above")
    return cmp_


# ============================================================================== feasible-only sensitivity
TRAINED = ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma"]  # rows that are separately trained models


def infeasible_from_mats(mats: dict, methods, threshold: float) -> np.ndarray:
    """analyze_gap.py rule: a parameter set is infeasible if the best return of ANY (method, seed) is < threshold."""
    return np.max(np.concatenate([mats[m] for m in methods if m in mats], axis=0), axis=0) < threshold


def feasible_only(roots, max_steps: int, mats: dict, feasibility_csv: Path, pairs, pw_all: pd.DataFrame, out: Path,
                  threshold: float) -> pd.DataFrame:
    """Pairwise comparisons (return, return per step) without the infeasible parameter sets of feasibility_csv
    (written by analyze_gap.py over all methods); the set list is re-derived here from the eval CSVs and must agree."""
    feas = pd.read_csv(feasibility_csv).sort_values("param_idx").reset_index(drop=True)
    feas["infeasible"] = feas["infeasible"].astype(bool)
    allm = [m for m in mats if m in MAIN_ROWS]
    re_all = infeasible_from_mats(mats, allm, threshold)
    if len(re_all) != len(feas) or not (re_all == feas["infeasible"].to_numpy()).all():
        raise SystemExit(f"infeasible sets recomputed from the eval CSVs ({np.where(re_all)[0].tolist()}) differ from "
                         f"{feasibility_csv} ({feas.loc[feas.infeasible, 'param_idx'].tolist()})")
    re_trained = infeasible_from_mats(mats, TRAINED, threshold)
    bad = feas[feas.infeasible]
    keep = feas.loc[~feas.infeasible, "param_idx"].tolist()
    per_seed_f, _ = load_all(roots, max_steps, keep=keep)
    df = pairwise_rows(per_seed_f, pairs, COMPARE_METRICS)
    df.to_csv(out / "pairwise_feasible_only.csv", index=False)
    cols = ["param_idx", "best_return", "best_run", "min_gain", "weakest_actuator_name", "mean_gain", "mass_scale",
            "friction_scale"]
    bad[cols].to_csv(out / "infeasible_sets.csv", index=False)
    near = feas[(feas.best_return >= 0.9 * threshold) & (feas.best_return < 1.1 * threshold)]
    cmp_ = compare_runs(pw_all, df, names=("all", "feasible"))
    lines = ["# Sensitivity: pairwise comparisons without the infeasible parameter sets", "",
             f"Rule (scripts/analyze_gap.py, `--feasible-threshold {threshold:g}`): a parameter set is infeasible if the "
             "best seed-level return (mean of its 2 deterministic episodes) of ANY method and seed is below "
             f"{threshold:g}. Determined with all methods ({', '.join(label(m) for m in allm)}) from `{feasibility_csv}`, "
             "and re-derived here from the eval CSVs (identical). Counting only the separately trained models (without "
             "the evaluation variants RMA (true z) / RMA (nominal z)) gives "
             + ("the same sets." if (re_trained == re_all).all() else
                f"a different list: {np.where(re_trained)[0].tolist()}."), "",
             f"**Infeasible: {len(bad)} / {len(feas)} sets** -- param_idx {bad.param_idx.tolist()}. They are removed for "
             f"every method; the remaining {len(keep)} sets are used below (seed-level means over these sets).", "",
             md_table(bad[cols].assign(best_return=bad.best_return.round(1), min_gain=bad.min_gain.round(3),
                                       mean_gain=bad.mean_gain.round(3), mass_scale=bad.mass_scale.round(3),
                                       friction_scale=bad.friction_scale.round(3))), "",
             f"Sets whose best return lies within ±10% of {threshold:g} (the verdict depends on single runs):", "",
             md_table(near[["param_idx", "best_return", "best_run", "infeasible"]].assign(
                 best_return=near.best_return.round(1))) if len(near) else "(none)", "",
             "## Feasible sets only", "",
             "`welch_*`: Welch t 95% interval over seeds; `paired_*`: paired t interval for the same-model RMA pairs.",
             "", md_table(show_pairs(df)), "",
             f"{len(df)} intervals; **no multiple-comparison correction**.", "",
             "## All 50 sets vs feasible sets only", "",
             "Same pairs, side by side (`+` / `−` = interval excludes 0 on that side, `n.s.` = contains 0). Reported "
             "only; no conclusions are drawn here.", "",
             *side_by_side_md(cmp_, ("all", "feasible"), ("All sets", "Feasible only"))]
    (out / "pairwise_feasible_only.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmp_.to_csv(out / "pairwise_feasible_only_vs_all.csv", index=False)
    inp = f"{feasibility_csv} + eval CSVs"
    note(out / "pairwise_feasible_only.md", "pairwise comparisons (return, return per step) without the infeasible "
         "parameter sets, and side by side with all sets", inp)
    note(out / "pairwise_feasible_only.csv", "same (feasible sets only), machine readable", inp)
    note(out / "pairwise_feasible_only_vs_all.csv", "all sets vs feasible only, with direction / significance "
         "agreement", inp)
    note(out / "infeasible_sets.csv", "the removed (infeasible) parameter sets", str(feasibility_csv))
    STATS_NOTES.append(f"Feasible-only sensitivity: parameter sets with best return over all methods and seeds < "
                       f"{threshold:g} (analyze_gap.py rule) are removed before averaging each seed over parameter "
                       "sets; the intervals are then computed exactly as in pairwise.md.")
    return df


# ============================================================================== default range vs wide range
def narrow_pairs(narrow_pairwise: Path, narrow_roots: dict | None, pairs, max_steps: int,
                 tol: float = 0.01) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Pairwise results of the default-range build: from narrow_pairwise; pairs missing there are recomputed from the
    default-range runs (same functions) after checking that the recomputation reproduces the file."""
    ref = pd.read_csv(narrow_pairwise)
    ref = ref[ref.metric.isin(COMPARE_METRICS)].assign(source=str(narrow_pairwise))
    wanted = [f"{a}-{b}" for a, b in pairs]
    missing = [p for p in wanted if p not in set(ref.pair)]
    notes = []
    if missing and narrow_roots and given(narrow_roots["screen"]):
        per_seed_n, _ = load_all(narrow_roots, max_steps)
        re_ = pairwise_rows(per_seed_n, pairs, COMPARE_METRICS)
        m = re_.merge(ref, on=["pair", "metric"], suffixes=("", "_ref"))
        dev = float(np.nanmax(np.abs(m[["diff", "welch_lo", "welch_hi"]].to_numpy()
                                     - m[["diff_ref", "welch_lo_ref", "welch_hi_ref"]].to_numpy())))
        if dev > tol:
            raise SystemExit(f"recomputing the default-range pairs does not reproduce {narrow_pairwise} "
                             f"(max abs difference {dev:.3g})")
        add = re_[re_.pair.isin(missing)].assign(source=f"recomputed from {narrow_roots['screen']}")
        notes.append(f"Pairs not in `{narrow_pairwise}` ({', '.join(sorted(set(add.pair)))}) were recomputed from the "
                     f"default-range runs (`{narrow_roots['screen']}`, `{narrow_roots['frozen']}`) with the same code; "
                     f"the recomputation reproduces all {3 * len(m)} overlapping numbers of the file (max abs "
                     f"difference {dev:.1e}).")
        ref = pd.concat([ref, add], ignore_index=True)
    still = [p for p in wanted if p not in set(ref.pair)]
    return ref, still, notes


def _score_cell(r) -> str:
    return (f"{r.score:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
            + (" (denominator unstable)" if bool(r.denominator_unstable) else ""))


def comparison_narrow_vs_wide(pw_wide: pd.DataFrame, narrow_pairwise: Path, narrow_roots: dict | None, pairs,
                              max_steps: int, wide_root, out: Path, ns_wide: dict) -> pd.DataFrame:
    narrow, still_missing, notes = narrow_pairs(narrow_pairwise, narrow_roots, pairs, max_steps)
    cmp_ = compare_runs(narrow, pw_wide, names=("default", "wide"))
    cmp_ = cmp_.merge(narrow[["pair", "metric", "source"]].rename(columns={"source": "default_source"}),
                      on=["pair", "metric"], how="left")
    cmp_.to_csv(out / "comparison_narrow_vs_wide.csv", index=False)
    wide_long, _ = setting_text(wide_root)
    narrow_long = (setting_text(narrow_roots["screen"])[0] if narrow_roots and given(narrow_roots["screen"])
                   else "see results_replication/")
    n_def = sorted(set(cmp_.default_n)) if len(cmp_) else []
    n_wide = sorted(set(cmp_.wide_n)) if len(cmp_) else []
    lines = ["# Default range vs wide range: pairwise comparisons side by side", "",
             f"- Default range: {narrow_long}. Source: `{narrow_pairwise}` (seeds per method: "
             f"{', '.join(map(str, n_def))}).",
             f"- Wide range: {wide_long}. Source: `{out / 'pairwise.csv'}` (seeds per method: "
             f"{', '.join(map(str, n_wide))}).", "",
             "**The two settings use different evaluation parameter sets** (50 sets each, drawn from the respective "
             "training ranges, so neither the parameter sets nor the ranges coincide; the mass range differs as well) "
             "**and different numbers of seeds** (default 20 vs wide 10 per method; with fewer seeds the wide-range "
             "intervals are wider). Both are seed-level differences of means over the 50 training-range sets of the "
             "respective setting, Welch t 95% intervals, computed by the same code. Significance: `+` / `−` = the "
             "interval excludes 0 on that side, `n.s.` = it contains 0. This file only reports agreement; it draws no "
             "conclusions. No multiple-comparison correction.", "",
             *[f"- {n}" for n in notes], *([""] if notes else []),
             *side_by_side_md(cmp_, ("default", "wide"), ("Default range", "Wide range"))]
    if still_missing:
        lines += [f"Not available for the default range (not in `{narrow_pairwise}` and not recomputable): "
                  f"{', '.join(still_missing)}.", ""]
    rows = []
    for stem, metric in [("normalized_score", "return"), ("normalized_score_return_per_step", "return per step")]:
        f = Path(narrow_pairwise).parent / f"{stem}.csv"
        if not f.exists() or stem not in ns_wide:
            continue
        a, b = pd.read_csv(f).set_index("method"), ns_wide[stem].set_index("method")
        for m in [x for x in b.index if x in a.index]:
            rows.append({"Metric": metric, "Method": label(m), "Default range": _score_cell(a.loc[m]),
                         "Wide range": _score_cell(b.loc[m])})
    if rows:
        lines += ["## Normalized score (M − DR) / (Oracle − DR), side by side", "",
                  "Percentile bootstrap 95% intervals (see normalized_score*.md of each build). A ratio whose "
                  "denominator is flagged unstable has an unreliable interval.", "", md_table(pd.DataFrame(rows)), ""]
    (out / "comparison_narrow_vs_wide.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    src = f"{narrow_pairwise}" + (f" (+ {narrow_roots['screen']}, {narrow_roots['frozen']} for missing pairs)"
                                  if notes else "") + ", pairwise.csv, normalized_score*.csv of both builds"
    note(out / "comparison_narrow_vs_wide.md", "default vs wide range: main pairwise comparisons (return, return per "
         "step) and normalized scores side by side, with direction / significance agreement", src)
    note(out / "comparison_narrow_vs_wide.csv", "same (pairwise part), machine readable", "as above")
    STATS_NOTES.append("Default vs wide range: the two builds' seed-level Welch intervals are put side by side; "
                       "'significance same' compares the verdicts (+ / − / n.s.), not the interval widths.")
    return cmp_


VS_DR = ["dr-nominal", "oracle-dr", "rma-dr", "history_mlp-dr", "hmlp_frozen-dr"]


def fig_narrow_vs_wide(main_wide: pd.DataFrame, narrow_main: Path, cmp_: pd.DataFrame, out: Path,
                       titles=("Default range", "Wide range")) -> None:
    if not Path(narrow_main).exists():
        return
    mn, mw = pd.read_csv(narrow_main).set_index("method"), main_wide.set_index("method")
    methods = [m for m in MAIN_ROWS if m in mn.index and m in mw.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    rows = []
    styles = [(mn, titles[0], -0.17, "none"), (mw, titles[1], 0.17, None)]
    ax = axes[0]
    for i, m in enumerate(methods):
        for tab, name, dx, face in styles:
            r = tab.loc[m]
            ax.errorbar(i + dx, r["return"], yerr=[[r["return"] - r.return_lo], [r.return_hi - r["return"]]],
                        fmt="o", color=color(m), mfc=face or color(m), ms=6, capsize=3)
            rows.append({"panel": "return", "item": m, "setting": name, "mean": r["return"], "lo": r.return_lo,
                         "hi": r.return_hi, "n_seeds": int(r.n_seeds)})
    ax.set_xticks(range(len(methods)), [label(m) for m in methods], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("return on the setting's own 50 parameter sets")
    ax.set_title("(a) Return per method (mean over seeds, t 95% CI)", fontsize=9)
    ax = axes[1]
    sub = cmp_[(cmp_.metric == "return") & cmp_.pair.isin(VS_DR)].set_index("pair")
    prs = [p for p in VS_DR if p in sub.index]
    for i, p in enumerate(prs):
        r = sub.loc[p]
        for pre, name, dx, face in [("default", titles[0], -0.17, "none"), ("wide", titles[1], 0.17, None)]:
            d, lo, hi = r[f"{pre}_diff"], r[f"{pre}_welch_lo"], r[f"{pre}_welch_hi"]
            c = color(p.split("-")[0])
            ax.errorbar(i + dx, d, yerr=[[d - lo], [hi - d]], fmt="s", color=c, mfc=face or c, ms=6, capsize=3)
            rows.append({"panel": "difference", "item": p, "setting": name, "mean": d, "lo": lo, "hi": hi,
                         "n_seeds": int(r[f"{pre}_n"])})
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(prs)), [pair_label(p) for p in prs], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("return difference")
    ax.set_title("(b) Difference within each setting (Welch t 95% CI)", fontsize=9)
    from matplotlib.lines import Line2D
    n0 = sorted({r["n_seeds"] for r in rows if r["setting"] == titles[0]})
    n1 = sorted({r["n_seeds"] for r in rows if r["setting"] == titles[1]})
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color="k", mfc="none", label=f"{titles[0]} "
                                   f"(n={'/'.join(map(str, n0))} seeds)"),
                            Line2D([], [], marker="o", ls="", color="k", label=f"{titles[1]} "
                                   f"(n={'/'.join(map(str, n1))} seeds)")], fontsize=7, loc="lower right")
    finish(fig, out / "fig_narrow_vs_wide",
           "Open markers: default range (results_replication/); filled: wide range (this build). (a) seed-level mean "
           "return with t 95% interval over seeds; (b) seed-level difference to DR (DR − Nominal for the first entry) "
           "with Welch t 95% interval. Each setting is evaluated on its own 50 parameter sets drawn from its own "
           "training range, and the seed counts differ, so absolute returns in (a) are on different evaluation sets; "
           "differences in (b) compare methods within one setting. Values: narrow_vs_wide_plotted.csv.",
           y=-0.1, tight=True)
    pd.DataFrame(rows).to_csv(out / "narrow_vs_wide_plotted.csv", index=False)
    note(out / "fig_narrow_vs_wide.png", "default vs wide range: return per method and difference to DR (+ .pdf)",
         f"{narrow_main}, main_table.csv, comparison_narrow_vs_wide.csv")
    note(out / "narrow_vs_wide_plotted.csv", "values plotted in fig_narrow_vs_wide", "as above")


# ============================================================================== captions
def write_captions(out: Path) -> None:
    lines = ["# Figure captions", "",
             f"Captions of every figure in {out.name}/. Each figure exists twice: `<name>.png/.pdf` with the caption "
             "embedded below the axes, and `<name>_nocap.png/.pdf` without it (for LaTeX, where the caption goes "
             "into \\caption{...}). The text below is identical to the embedded caption.", ""]
    for stem, cap in CAPTIONS.items():
        lines += [f"## {stem}", "", f"Files: `{stem}.png`, `{stem}.pdf`, `{stem}_nocap.png`, `{stem}_nocap.pdf`", "",
                  cap, ""]
    (out / "captions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(out / "captions.md", "caption text of every figure (for the _nocap versions)", "generated with the figures")
    for stem in CAPTIONS:
        note(out / f"{stem}_nocap.png", f"{stem} without embedded caption (+ .pdf); caption in captions.md", "as above")


# ============================================================================== README
def write_readme(out: Path, args: dict, missing: list[str], n_boot: int, skipped: list[str],
                 command: str | None = None, upstream: list[str] | None = None):
    rows = pd.DataFrame(GENERATED).drop_duplicates("file")
    command = command or f".venv/Scripts/python.exe scripts/report/make_report_assets.py --out {out.name}"
    txt = [f"# {out.name}/ -- report assets", "",
           f"Generated by `scripts/report/make_report_assets.py` (run: `{command}`; Phase 3 part alone: add "
           "`--only-phase3`). The script only READS "
           "existing files under runs/; it never trains or evaluates. Every figure is saved as PNG (300 dpi) and PDF; "
           "method names and colours are defined once in `dr_adapt/eval/report.py` (Okabe-Ito palette + Paul Tol "
           "colours for the variants). `manifest.json` records this build so that `--only-phase3` can update the "
           "Phase 3 part without redoing the rest.", "",
           *([f"Whole build in one command: `{args['driver']}`.", ""] if args.get("driver") else []),
           *(["Steps run before this script (their outputs are inputs of this build):", "",
              *[f"- `{c}`" for c in upstream], ""] if upstream else []),
           "Inputs used for this build:", "",
           *[f"- `{k}`: `{v}`" for k, v in args.items() if k not in ("out", "only_phase3", "upstream", "driver")], "",
           *(["## Skipped", "", *[f"- {s}" for s in skipped], ""] if skipped else []),
           "## Files", "", md_table(rows.rename(columns={"file": "File", "what": "Content", "inputs": "Inputs"})), "",
           "## Statistics", "",
           "- Unit of analysis = training seed: each seed is first averaged over the 50 evaluation parameter sets "
           "(2 deterministic episodes each).",
           "- Means: t-distribution 95% interval over seeds.",
           "- Two methods: Welch t interval over independent seeds. RMA, RMA (true z) and RMA (nominal z) are "
           "evaluations of the same trained models, so pairs among them also get a paired t interval over seeds.",
           "- IQM: rliable stratified bootstrap (2,000 replicates) over (seed, parameter set) cells. It resamples seeds "
           "within each parameter set and keeps the parameter sets fixed, so it is narrower than the seed-level "
           "intervals; do not use it alone for conclusions.",
           f"- Normalized score: percentile bootstrap, {n_boot} replicates, seeds of the method, DR and Oracle "
           "resampled independently; the denominator (Oracle − DR) is checked (interval including 0, or > 5% of "
           "replicates with |denominator| < 10% of its point value => flagged unreliable).",
           "- No multiple-comparison correction anywhere; the number of intervals is stated with each table.",
           "- Learning curves: training returns of the stochastic policy, binned per seed on a common 20k-step grid.",
           "- KL early stopping: read from the logged epochs_done (scripts/diagnose/kl_early_stop.py), not inferred.",
           *[f"- {s}" for s in STATS_NOTES],
           "", "## Not available from the existing records", "", *[f"- {m}" for m in missing], ""]
    (out / "README.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


PHASE3_FILES = ("fig_phase3.png", "fig_phase3_nocap.png", "phase3_plotted.csv")


def phase3_missing_note(phase3_dir: Path) -> str:
    return (f"Phase 3 (extrapolation, mid-episode change): no analysis outputs at `{phase3_dir}` when this was built, so "
            "fig_phase3 / phase3_plotted.csv are absent. After running the Phase 3 evaluation and analyze_phase3.py, "
            "add them with `make_report_assets.py --only-phase3`.")


def finalize(out: Path, args: dict, missing: list[str], skipped: list[str], command: str | None = None) -> None:
    write_captions(out)
    write_readme(out, args, missing, args["n_boot"], skipped, command, args.get("upstream"))
    manifest = {"args": args, "generated": [g for g in GENERATED], "captions": CAPTIONS, "missing": missing,
                "skipped": skipped, "stats_notes": list(STATS_NOTES), "command": command}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def only_phase3(out: Path, phase3_dir: Path) -> None:
    """Redo only fig_phase3 / phase3_plotted.csv and update captions.md, README.md and manifest.json."""
    mf = out / "manifest.json"
    if not mf.exists():
        raise SystemExit(f"{mf} not found: build the full set first (without --only-phase3)")
    man = json.loads(mf.read_text(encoding="utf-8"))
    GENERATED.clear()
    GENERATED.extend(g for g in man["generated"] if g["file"] not in PHASE3_FILES)
    CAPTIONS.clear()
    CAPTIONS.update({k: v for k, v in man["captions"].items() if k != "fig_phase3"})
    STATS_NOTES.clear()
    STATS_NOTES.extend(man.get("stats_notes", []))
    missing = [m for m in man["missing"] if not m.startswith(("Phase 3 (extrapolation, mid-episode change): no analysis",
                                                               "Phase 3: not built"))]
    args = {**man["args"], "phase3": str(phase3_dir)}
    if not fig_phase3(phase3_dir, out):
        raise SystemExit(f"no Phase 3 analysis outputs in {phase3_dir} (run scripts/analyze_phase3.py first)")
    finalize(out, args, missing, man["skipped"], man.get("command"))
    print(f"updated the Phase 3 assets in {out}/ from {phase3_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_replication")
    ap.add_argument("--screen", default="runs/screen_hopper")
    ap.add_argument("--frozen", default="runs/hmlp_frozen")
    ap.add_argument("--enclr", default="runs/hmlp_enclr")
    ap.add_argument("--kl005", default="runs/hmlp_kl005")
    ap.add_argument("--nokl", default="runs/hmlp_nokl")
    ap.add_argument("--kl-dir", default=None, help="outputs of scripts/diagnose/kl_early_stop.py (default: --out; "
                                                   "generated there if missing)")
    ap.add_argument("--reference-pairs", nargs="*", default=["runs/screen_hopper/analysis/phase2_pairs.csv",
                                                             "runs/hmlp_frozen_analysis/phase2_pairs.csv"])
    ap.add_argument("--reference-summaries", nargs="*", default=["runs/screen_hopper/analysis/gap_summary.md",
                                                                 "runs/hmlp_frozen_analysis/gap_summary.md"])
    ap.add_argument("--probe", nargs="*", default=["runs/screen_hopper/analysis/probe/probe_per_seed.csv",
                                                   "runs/hmlp_frozen/analysis/probe/probe_per_seed.csv"])
    ap.add_argument("--ablation-history", default="runs/screen_hopper/analysis/diagnostics/"
                                                  "history_mlp_history_ablation_paired.csv")
    ap.add_argument("--ablation-frozen", default="runs/hmlp_frozen/analysis/diagnostics/"
                                                 "history_mlp_frozen_history_ablation_paired.csv")
    ap.add_argument("--phase3", default="runs/screen_hopper/analysis/phase3")
    ap.add_argument("--mac-pairwise", default="",
                    help="pairwise.csv of the original (Mac) build, for comparison_mac_vs_windows.md")
    ap.add_argument("--mac-kl", default="")
    ap.add_argument("--pairs", nargs="*", default=None, metavar="A:B",
                    help="pairwise comparisons (treatment A minus control B); default: the 10 pairs of the "
                         "default-range report")
    ap.add_argument("--feasibility", default=None,
                    help="feasibility.csv of analyze_gap.py (run over ALL methods): adds pairwise_feasible_only.*")
    ap.add_argument("--feasible-threshold", type=float, default=500.0,
                    help="same rule as analyze_gap.py --feasible-threshold (checked against --feasibility)")
    ap.add_argument("--narrow-pairwise", default=None,
                    help="pairwise.csv of the default-range build (e.g. results_replication/pairwise.csv): adds "
                         "comparison_narrow_vs_wide.* and fig_narrow_vs_wide (uses main_table.csv / "
                         "normalized_score*.csv next to it)")
    ap.add_argument("--narrow-screen", default=None,
                    help="default-range runs, to recompute pairs missing from --narrow-pairwise (optional)")
    ap.add_argument("--narrow-frozen", default="runs/hmlp_frozen")
    ap.add_argument("--upstream", nargs="*", default=[],
                    help="commands run before this script (listed in the README only)")
    ap.add_argument("--driver", default=None, help="command that runs the whole build (README only)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--bin-size", type=int, default=20_000)
    ap.add_argument("--only-phase3", action="store_true",
                    help="only (re)build fig_phase3 / phase3_plotted.csv from --phase3 and update README/captions")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.only_phase3:
        only_phase3(out, Path(args.phase3))
        return
    GENERATED.clear()
    CAPTIONS.clear()
    STATS_NOTES.clear()
    if (out / "completeness.md").exists():  # written beforehand by scripts/report/check_completeness.py
        note(out / "completeness.md", "completeness / config check of every (method, seed) run",
             f"{args.screen}/<method>/seed_*/ (model.pt, progress*.csv, eval_*.csv, config.yaml), eval_params.json "
             "(scripts/report/check_completeness.py)")
    kl_dir = Path(args.kl_dir) if args.kl_dir else out
    roots = {"screen": args.screen, "frozen": args.frozen, "enclr": args.enclr, "kl005": args.kl005, "nokl": args.nokl}
    env_id = json.loads((Path(args.screen) / "eval_params.json").read_text(encoding="utf-8"))["env_id"]
    max_steps = gym.make(env_id).spec.max_episode_steps
    total = int(yaml.safe_load((seed_dirs(Path(args.screen) / "dr")[0] / "config.yaml").read_text(encoding="utf-8"))
                ["run"]["total_steps"])
    setting_long, setting_short = setting_text(args.screen)
    pairs = parse_pairs(args.pairs) if args.pairs else PAIRS

    per_seed, mats = load_all(roots, max_steps)
    mt = main_table(per_seed, mats, out, roots, setting_long)
    pw = pairwise(per_seed, out, roots, pairs)
    consistency_check(pw, [Path(f) for f in args.reference_pairs], [Path(f) for f in args.reference_summaries], out)
    ns = {"normalized_score": normalized_scores(per_seed, out, "return", "normalized_score", args.n_boot),
          "normalized_score_return_per_step": normalized_scores(per_seed, out, "return_per_step",
                                                                "normalized_score_return_per_step", args.n_boot)}
    if args.feasibility:
        feasible_only(roots, max_steps, mats, Path(args.feasibility), pairs, pw, out, args.feasible_threshold)
    rma_info = learning_curves(roots, out, args.bin_size, total, setting_short)
    kl_figure(roots, kl_dir, out)
    fig_main_returns(per_seed, out)
    fig_probe([Path(f) for f in args.probe], out)
    fig_ablation({"history_mlp": args.ablation_history, "hmlp_frozen": args.ablation_frozen}, out)
    has_phase3 = fig_phase3(Path(args.phase3), out)
    comparison_mac_vs_windows(pw, args.mac_pairwise, out, args.mac_kl, kl_dir)
    if args.narrow_pairwise:
        narrow_roots = ({"screen": args.narrow_screen, "frozen": args.narrow_frozen, "enclr": "", "kl005": "",
                         "nokl": ""} if args.narrow_screen else None)
        cmp_ = comparison_narrow_vs_wide(pw, Path(args.narrow_pairwise), narrow_roots, pairs, max_steps, args.screen,
                                         out, ns)
        fig_narrow_vs_wide(mt, Path(args.narrow_pairwise).parent / "main_table.csv", cmp_, out)

    missing = ["Stochastic-policy training returns of RMA phase 2: not logged in progress.csv (phase 2 logs "
               "deterministic-action returns with z_hat in progress_phase2.csv, a different quantity); RMA's 2M AUC is "
               "therefore not reported."]
    kl_seed = pd.read_csv(kl_dir / "kl_early_stop_per_seed.csv")
    unlogged = sorted(set(kl_seed[~kl_seed.epochs_done_logged.astype(bool)].method))
    if unlogged:
        missing.append(f"epochs_done not logged for: {', '.join(unlogged)}; their actual early-stop fraction is n/a.")
    if not has_phase3:
        missing.append(phase3_missing_note(Path(args.phase3)) if args.phase3 else
                       "Phase 3: not built (no --phase3 input given for this setting).")
    not_given = [name for name, v in [("fig_probe / probe_r2.csv (--probe)", args.probe),
                                      ("fig_ablation / history_ablation.csv (--ablation-history, --ablation-frozen)",
                                       args.ablation_history or args.ablation_frozen),
                                      ("comparison_mac_vs_windows (--mac-pairwise)", args.mac_pairwise)] if not v]
    if not_given:
        missing.append("Not built because no input was given for this setting: " + "; ".join(not_given) + ".")
    skipped = []
    absent = [m for m in VARIANTS if m not in per_seed and not seed_dirs(method_dir(m, roots))]
    if absent:
        skipped.append(f"History-MLP variants {', '.join(label(m) for m in absent)} (run directories "
                       f"{', '.join(str(method_dir(m, roots)) for m in absent)} do not exist): these variants were only "
                       "run on an earlier machine; their training-return summaries are in results_kl_variants/. Their rows in "
                       "normalized_score*, their learning curves (fig_learning_curves_appendix) and their KL values are "
                       "therefore not part of this build.")
    if rma_info and rma_info.get("phase2_action") != {"mean"}:
        missing.append(f"(RMA phase-2 action mode in config: {rma_info.get('phase2_action')})")
    raw = list(sys.argv[1:] if argv is None else argv)
    command = ".venv/Scripts/python.exe scripts/report/make_report_assets.py" + (
        " " + " ".join(shlex.quote(str(a)) for a in raw) if raw else "")
    finalize(out, {k: v for k, v in vars(args).items()}, missing, skipped, command)
    print(f"wrote {len(GENERATED)} assets to {out}/ (see {out}/README.md)")


if __name__ == "__main__":
    main()
