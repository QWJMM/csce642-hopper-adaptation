"""Aggregate a gap test.

    python scripts/analyze_gap.py --root runs/headroom_2m/wide_gain_mass

Reads <root>/<method>/seed_*/{progress.csv, eval_train_range.csv, eval_nominal.csv} and
<root>/eval_params.json; writes <root>/analysis/:

    learning_curves.png, return_boxplot.png (seed x param-set cells), iqm_ci.png,
    seed_means.png (one point per seed),
    iqm.csv, gap.csv, group_comparison.csv, per_seed.csv, failed_seeds.csv, seed_level_diff.csv,
    survival_by_method.csv, survival_per_seed.csv, survival_diff.csv, convergence.csv, feasibility.csv,
    phase2_pairs.csv, zhat_error_by_t.csv/.png, zhat_error_by_t_dim.csv, zhat_error_physical.csv,
    zhat_error_latent.csv, zhat_error_by_t_physical.png (when history_mlp / rma are present), gap_summary.md

rma_true_z / rma_const_z are evaluation-only variants of the rma runs (same models), added
automatically after rma when their CSVs exist.

Every number written is computed from those files.

Decision rule (primary criterion): the paired bootstrap 95% CI of IQM(M5) - IQM(M1) excludes 0,
with at least --min-seeds (default 5) seeds per method. The size of the difference is always reported but
is not part of the rule. Seed-level intervals are reported alongside as a robustness check.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import gymnasium as gym

from dr_adapt.eval.diagnostics import (actuator_names, convergence_stats, feasibility_table, one_sample_t,
                                      per_param_survival)
from dr_adapt.eval.evaluate import load_param_set, min_gain_groups
from dr_adapt.eval.plots import (failed_seeds, iqm_difference_ci, iqm_with_ci, plot_iqm_ci,
                                 plot_learning_curves, plot_return_boxplot, plot_seed_means, seed_level_diff)

CI_NOTE = """\
### How the intervals differ

- **rliable IQM CI (per method)**: stratified bootstrap -- resamples *seeds within each parameter
  set*; parameter sets are fixed. Measures seed variability of the IQM only. Zero width with 1 seed.
- **Paired bootstrap CI of IQM(M5) - IQM(M1)** (decision rule): resamples seeds independently per
  method AND parameter sets jointly for both methods (both were evaluated on the same sets). Its
  width reflects seed variability *and* which parameter sets happened to be drawn. With few seeds
  and 50 sets, the 50 sets can make it look narrow even when seeds disagree strongly.
- **Seed-level CIs** (per_seed / seed_level_diff): each seed is first averaged over parameter sets,
  so the unit of analysis is the training seed (n = number of seeds). Bootstrap resamples seeds
  within each method; the Welch t-interval assumes approximately normal seed means with unequal
  variances. These answer "would a new training seed show the same gap?" and are usually the
  widest; they are the most honest summary when seeds differ a lot.
- **Small-n caveat**: with very few seeds the percentile bootstrap is too narrow (with n = 2 a
  resample can only take 3 distinct means). Below roughly 5-10 seeds per method, prefer the Welch
  t-interval; the two should roughly agree once n is larger.
"""


# Evaluation-only variants of a trained method: name -> (run directory, CSV suffix).
VIRTUAL = {"rma_true_z": ("rma", "true_z"), "rma_const_z": ("rma", "const_z")}

# Phase-2 comparisons reported by default whenever both methods are present: (treatment, control)
PHASE2_PAIRS = [("rma", "history_mlp"), ("history_mlp", "dr"), ("rma", "dr"), ("oracle", "rma"),
                ("rma_true_z", "rma"), ("rma_true_z", "rma_const_z")]
SAME_MODEL_PAIRS = {("rma_true_z", "rma"), ("rma_true_z", "rma_const_z")}  # same trained models


def expand_methods(root: Path, methods: list[str]) -> list[str]:
    """Add rma_true_z / rma_const_z right after rma when their evaluation files exist."""
    out = []
    for m in methods:
        out.append(m)
        if m == "rma":
            for v, (d, suf) in VIRTUAL.items():
                if v not in methods and any((root / d).glob(f"seed_*/eval_train_range_{suf}.csv")):
                    out.append(v)
    return out


IMPORTS: dict[str, Path] = {}  # label -> directory with seed_* of a method trained in ANOTHER root (--import)


def load_runs(root: Path, method: str, max_steps: int) -> list[dict]:
    """One record per evaluated seed: {seed, per_param (returns), surv (per-param survival df),
    nominal (float), nominal_surv (dict), progress (df|None)}."""
    runs = []
    run_dir, suffix = VIRTUAL.get(method, (method, ""))
    suffix = f"_{suffix}" if suffix else ""
    base = IMPORTS[method] if method in IMPORTS else root / run_dir
    for seed_dir in sorted(base.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
        ev = seed_dir / f"eval_train_range{suffix}.csv"
        if not ev.exists():
            print(f"skip {seed_dir}: no eval_train_range.csv")
            continue
        surv = per_param_survival(pd.read_csv(ev), max_steps)
        prog = seed_dir / "progress.csv"
        if suffix:  # evaluation variant of the same model: no separate training curve
            prog = seed_dir / "__none__"
        nom = seed_dir / f"eval_nominal{suffix}.csv"
        nom_surv = per_param_survival(pd.read_csv(nom), max_steps).mean().to_dict() if nom.exists() else {}
        runs.append({
            "seed": int(seed_dir.name.split("_")[1]),
            "per_param": surv["return"].to_numpy(),
            "surv": surv,
            "progress": pd.read_csv(prog) if prog.exists() else None,
            "nominal": nom_surv.get("return", float("nan")),
            "nominal_surv": nom_surv,
        })
    if not runs:
        raise FileNotFoundError(f"no evaluated runs under {root / method}")
    if len({len(r["per_param"]) for r in runs}) != 1:
        raise ValueError(f"{method}: seeds were evaluated on different numbers of parameter sets")
    return runs


def decide(lo: float, hi: float, n_min: int, min_seeds: int) -> tuple[bool, str]:
    """Primary criterion: paired bootstrap CI of (treatment - control) excludes 0."""
    if n_min < min_seeds:
        return False, f"NO DECISION: fewer than {min_seeds} seeds per method"
    if lo > 0:
        return True, "GAP EXISTS (CI of M5 - M1 is entirely above 0)"
    if hi < 0:
        return False, "CI excludes 0 but M5 < M1 -- unexpected; inspect before proceeding"
    return False, "no clear gap (CI includes 0) -> consider widening gain_range (e.g. 0.1 1.3) and re-running"


SMALL_N = 5  # below this many seeds per method, seed-level percentile bootstrap CIs are unreliable


def small_n_note(n_min: int, cols: str = "`t_lo`, `t_hi`") -> list[str]:
    if n_min >= SMALL_N:
        return []
    return [f"> **n = {n_min} < {SMALL_N} seeds per method: use the Welch t-interval ({cols}).** "
            "With so few seeds the percentile bootstrap is far too narrow and can exclude 0 even for "
            "an A/A comparison; do not use `boot_*` for conclusions.", ""]


def fmt_table(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:  # optional dependency 'tabulate'
        return df.to_string(index=False, float_format=lambda x: format(x, floatfmt))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--params", default=None, help="eval parameter JSON (default: <root>/eval_params.json)")
    p.add_argument("--methods", nargs="+", default=["nominal", "dr", "oracle"])
    p.add_argument("--treatment", default="oracle", help="M5")
    p.add_argument("--control", default="dr", help="M1")
    p.add_argument("--min-seeds", type=int, default=5,
                   help="no gap decision with fewer seeds per method")
    p.add_argument("--gain-threshold", type=float, default=0.5, help="split by min(gain) < threshold")
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--fail-fraction", type=float, default=0.5,
                   help="a seed 'fails' if its mean return < this fraction x the control's median seed mean")
    p.add_argument("--feasible-threshold", type=float, default=500.0,
                   help="a parameter set is 'infeasible' if the best return of ANY method/seed is below this")
    p.add_argument("--extra-pairs", nargs="*", default=[], metavar="TREAT:CTRL",
                   help="additional comparisons (pairs.csv and, with survival metrics, phase2_pairs.csv)")
    p.add_argument("--import", dest="imports", nargs="*", default=[], metavar="LABEL=DIR",
                   help="add a method trained in another root: DIR contains its seed_* directories; "
                        "the other root must use identical evaluation parameters. Use LABEL in --methods")
    p.add_argument("--out", default=None, help="output directory (default: <root>/analysis)")
    args = p.parse_args(argv)

    root = Path(args.root)
    IMPORTS.clear()
    ref_params = load_param_set(Path(args.params) if args.params else root / "eval_params.json")["params"]
    for spec in args.imports:
        label, d = spec.split("=", 1)
        d = Path(d)
        other = load_param_set(d.parent / "eval_params.json")["params"]
        if other != ref_params:
            raise SystemExit(f"--import {label}: {d.parent}/eval_params.json differs from this root's evaluation set")
        IMPORTS[label] = d
    args.methods = expand_methods(root, args.methods)
    out = Path(args.out) if args.out else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    params_path = Path(args.params) if args.params else root / "eval_params.json"
    max_steps = int(gym.make(load_param_set(params_path)["env_id"]).spec.max_episode_steps)
    runs = {m: load_runs(root, m, max_steps) for m in args.methods}
    scores = {m: np.stack([r["per_param"] for r in rs]) for m, rs in runs.items()}
    curves = {m: [r["progress"] for r in rs if r["progress"] is not None] for m, rs in runs.items()}
    n_cols = next(iter(scores.values())).shape[1]
    groups = min_gain_groups(load_param_set(params_path), n_cols, args.gain_threshold)
    have_pair = args.treatment in scores and args.control in scores

    # ---- figures ------------------------------------------------------------------------------
    env_id = load_param_set(params_path).get("env_id", "")
    plot_learning_curves(curves, out / "learning_curves.png", title=f"{env_id} ({root})")
    plot_return_boxplot(scores, out / "return_boxplot.png", title="all (seed, parameter set) cells")
    iqm_res = iqm_with_ci(scores, reps=args.reps)
    plot_iqm_ci(iqm_res, out / "iqm_ci.png", title="IQM over (seed, parameter set)")

    # ---- overall IQM table ----------------------------------------------------------------------
    table = pd.DataFrame([{
        "method": m, "n_seeds": scores[m].shape[0], "n_param_sets": n_cols,
        "iqm": iqm_res[m][0], "ci_low": iqm_res[m][1], "ci_high": iqm_res[m][2],
        "mean": float(scores[m].mean()),
        "nominal_eval_mean": float(np.nanmean([r["nominal"] for r in runs[m]])),
    } for m in args.methods])
    table.to_csv(out / "iqm.csv", index=False)
    lines = [f"# Gap test summary: {env_id} (auto-generated from eval CSVs)", "",
             "## All parameter sets (IQM over seed x parameter-set cells)", "", fmt_table(table), ""]

    # ---- decision (paired bootstrap on IQM) ---------------------------------------------------
    if have_pair:
        t, c = scores[args.treatment], scores[args.control]
        n_min = min(t.shape[0], c.shape[0])
        d, lo, hi = iqm_difference_ci(t, c, reps=args.reps)
        ctrl = iqm_res[args.control][0]
        rel = d / abs(ctrl) if ctrl != 0 else float("nan")
        gap, decision = decide(lo, hi, n_min, args.min_seeds)
        pd.DataFrame([{"diff": d, "ci_low": lo, "ci_high": hi, "relative_to_control": rel,
                       "ci_excludes_zero": lo > 0 or hi < 0, "n_seeds_min": n_min,
                       "gap_exists": gap}]).to_csv(out / "gap.csv", index=False)
        lines += [
            f"## Decision: IQM({args.treatment}) - IQM({args.control}), paired bootstrap",
            "",
            f"- difference: {d:.2f}  (paired bootstrap 95% CI [{lo:.2f}, {hi:.2f}])",
            f"- difference relative to |IQM({args.control})|: {rel:.3f}  (reported only; not part of the rule)",
            f"- seeds per method (min): {n_min}",
            f"- decision: {decision}",
            "",
        ]

    # ---- per-seed table -----------------------------------------------------------------------
    conditions = ["all"] + list(groups) + ["nominal"]
    per_seed = pd.DataFrame([{
        "method": m, "seed": r["seed"],
        "all": float(r["per_param"].mean()),
        **{g: float(r["per_param"][mask].mean()) if mask.any() else float("nan") for g, mask in groups.items()},
        "nominal": r["nominal"],
    } for m in args.methods for r in runs[m]])
    per_seed.to_csv(out / "per_seed.csv", index=False)
    plot_seed_means(per_seed, conditions, args.methods, out / "seed_means.png")
    lines += ["## Per-seed mean returns",
              "",
              f"Mean over parameter sets in each condition (group sizes: "
              + ", ".join(f"{g}: {int(mk.sum())}" for g, mk in groups.items())
              + "); `nominal` = mean over nominal-parameter episodes.", "",
              fmt_table(per_seed, ".1f"), ""]

    # ---- failed seeds: below 50% of the DR median (seed-level mean over all parameter sets) -----
    if args.control in runs:
        seed_means = {m: dict(zip(per_seed.loc[per_seed["method"] == m, "seed"],
                                  per_seed.loc[per_seed["method"] == m, "all"])) for m in args.methods}
        thr, failed = failed_seeds(seed_means, reference=args.control, fraction=args.fail_fraction)
        fail_df = pd.DataFrame([{"method": m, "n_seeds": len(seed_means[m]), "n_failed": len(failed[m]),
                                 "failed_seeds": " ".join(map(str, failed[m])) or "-"} for m in args.methods])
        fail_df.to_csv(out / "failed_seeds.csv", index=False)
        lines += [f"## Failed seeds (seed mean over all parameter sets < {args.fail_fraction:g} x median of "
                  f"{args.control} seed means = {thr:.1f})", "",
                  fmt_table(fail_df), ""]
        if thr <= 0:
            lines += [f"> The {args.control} median is <= 0 (e.g. an untrained smoke run), so this threshold "
                      "is not meaningful.", ""]

    # ---- seed-level difference CIs --------------------------------------------------------------
    if have_pair:
        rows = []
        for cond in conditions:
            tv = per_seed.loc[per_seed["method"] == args.treatment, cond].dropna().to_numpy()
            cv = per_seed.loc[per_seed["method"] == args.control, cond].dropna().to_numpy()
            if len(tv) == 0 or len(cv) == 0:
                continue
            rows.append({"condition": cond, **seed_level_diff(tv, cv, reps=max(args.reps, 2000))})
        sld = pd.DataFrame(rows)
        sld["preferred_ci"] = np.where(sld[["n_treatment", "n_control"]].min(axis=1) < SMALL_N, "welch_t", "either")
        sld.to_csv(out / "seed_level_diff.csv", index=False)
        lines += [f"## Seed-level difference: mean({args.treatment}) - mean({args.control})",
                  "",
                  "Unit = one training seed's mean return. `boot_*`: percentile bootstrap over seeds; "
                  "`t_*`: Welch t-interval (NaN with < 2 seeds).",
                  "",
                  *small_n_note(int(sld[["n_treatment", "n_control"]].min(axis=1).min()) if len(sld) else 0),
                  fmt_table(sld), ""]

    # ---- extra pairwise comparisons (no decision; reported only) -------------------------------
    pair_rows = []
    for pair in args.extra_pairs:
        tr, ct = pair.split(":")
        if tr not in scores or ct not in scores:
            lines.append(f"- pair {pair}: method missing, skipped")
            continue
        d_p, lo_p, hi_p = iqm_difference_ci(scores[tr], scores[ct], reps=args.reps)
        tv = per_seed.loc[per_seed["method"] == tr, "all"].to_numpy()
        cv = per_seed.loc[per_seed["method"] == ct, "all"].to_numpy()
        sl = seed_level_diff(tv, cv, reps=max(args.reps, 2000))
        pair_rows.append({"pair": f"{tr}-{ct}", "iqm_diff": d_p, "iqm_ci_low": lo_p, "iqm_ci_high": hi_p,
                          "seed_mean_diff": sl["diff"], "seed_t_lo": sl["t_lo"], "seed_t_hi": sl["t_hi"],
                          "seed_boot_lo": sl["boot_lo"], "seed_boot_hi": sl["boot_hi"],
                          "n_treatment": sl["n_treatment"], "n_control": sl["n_control"]})
    if pair_rows:
        pairs_df = pd.DataFrame(pair_rows)
        pairs_df["preferred_ci"] = np.where(pairs_df[["n_treatment", "n_control"]].min(axis=1) < SMALL_N,
                                            "welch_t", "either")
        pairs_df.to_csv(out / "pairs.csv", index=False)
        lines += ["## Extra pairwise comparisons (all parameter sets; reported only, no decision)", "",
                  "IQM diff: paired bootstrap over (seeds, parameter sets). seed_*: seed-level means "
                  "(Welch t and bootstrap).", "",
                  *small_n_note(int(pairs_df[["n_treatment", "n_control"]].min(axis=1).min())),
                  fmt_table(pairs_df), ""]

    # ---- feasibility: best return any (method, seed) reached on each parameter set -------------
    param_list = load_param_set(params_path)["params"]
    labels = [f"{m}/seed_{r['seed']}" for m in args.methods for r in runs[m]]
    stacked = np.concatenate([scores[m] for m in args.methods], axis=0)  # (all runs, n_params)
    best_idx = stacked.argmax(axis=0)
    act_names = actuator_names(gym.make(env_id).unwrapped.model)
    feas = feasibility_table(stacked.max(axis=0), [labels[k] for k in best_idx], param_list, act_names,
                             args.feasible_threshold)
    feas.to_csv(out / "feasibility.csv", index=False)
    bad, good = feas[feas["infeasible"]], feas[~feas["infeasible"]]
    by_joint = (bad.groupby("weakest_actuator_name").size().reindex(act_names, fill_value=0)
                .rename("n_infeasible").reset_index().rename(columns={"weakest_actuator_name": "weakest_actuator"}))
    by_joint["n_total"] = feas.groupby("weakest_actuator_name").size().reindex(act_names, fill_value=0).to_numpy()
    feat = pd.DataFrame([{"sets": name, "n": len(df_),
                          "min_gain_mean": df_["min_gain"].mean(), "min_gain_max": df_["min_gain"].max(),
                          "mean_gain_mean": df_["mean_gain"].mean(), "mass_mean": df_["mass_scale"].mean(),
                          "friction_mean": df_["friction_scale"].mean()}
                         for name, df_ in [("infeasible", bad), ("feasible", good)]])
    lines += [f"## Feasibility (best return over ALL methods and seeds < {args.feasible_threshold:g})", "",
              f"- infeasible parameter sets: **{len(bad)} / {len(feas)}**", "",
              "Gain features of infeasible vs feasible sets:", "", fmt_table(feat), "",
              "Weakest actuator (argmin gain) among infeasible sets (n_total = all sets with that weakest joint):",
              "", fmt_table(by_joint), "",
              "Infeasible sets:", "",
              fmt_table(bad[["param_idx", "best_return", "best_run", "min_gain", "weakest_actuator_name",
                             "mean_gain", "mass_scale", "friction_scale"]]) if len(bad) else "(none)", ""]

    # ---- survival: episode length / fall rate / return per step ----------------------------------
    metrics_ = ["return", "length", "fall", "return_per_step"]
    surv_rows = []
    for m in args.methods:
        for r in runs[m]:
            row = {"method": m, "seed": r["seed"]}
            for cond, mask in [("all", None)] + list(groups.items()):
                sub = r["surv"] if mask is None else r["surv"][mask]
                for k in metrics_:
                    row[f"{k}|{cond}"] = float(sub[k].mean()) if len(sub) else np.nan
            for k in metrics_:
                row[f"{k}|nominal"] = r["nominal_surv"].get(k, np.nan)
            surv_rows.append(row)
    surv_seed = pd.DataFrame(surv_rows)
    surv_seed.to_csv(out / "survival_per_seed.csv", index=False)
    surv_conds = ["all"] + list(groups) + ["nominal"]
    by_method = pd.DataFrame([{
        "method": m, "condition": cond, "n_seeds": int((surv_seed["method"] == m).sum()),
        **{k: float(surv_seed.loc[surv_seed["method"] == m, f"{k}|{cond}"].mean()) for k in metrics_},
    } for m in args.methods for cond in surv_conds])
    by_method.to_csv(out / "survival_by_method.csv", index=False)
    lines += [f"## Survival (max episode length {max_steps})", "",
              "`length` = steps alive; `fall` = fraction of episodes ending before the time limit; "
              "`return_per_step` = return / length (reward rate while alive). Mean over seeds of seed-level "
              "means.", "", fmt_table(by_method), "",
              "Per seed (all parameter sets):", "",
              fmt_table(surv_seed[["method", "seed"] + [f"{k}|all" for k in metrics_]]), ""]
    if have_pair:
        diff_rows = []
        for cond in surv_conds:
            for k in metrics_:
                tv = surv_seed.loc[surv_seed["method"] == args.treatment, f"{k}|{cond}"].dropna().to_numpy()
                cv = surv_seed.loc[surv_seed["method"] == args.control, f"{k}|{cond}"].dropna().to_numpy()
                if len(tv) and len(cv):
                    r_ = seed_level_diff(tv, cv, reps=max(args.reps, 2000))
                    diff_rows.append({"condition": cond, "metric": k, "diff": r_["diff"], "t_lo": r_["t_lo"],
                                      "t_hi": r_["t_hi"], "n_treatment": r_["n_treatment"],
                                      "n_control": r_["n_control"]})
        sdiff = pd.DataFrame(diff_rows)
        sdiff.to_csv(out / "survival_diff.csv", index=False)
        lines += [f"Seed-level difference {args.treatment} - {args.control} (Welch t):", "",
                  *small_n_note(int(sdiff[["n_treatment", "n_control"]].min(axis=1).min()) if len(sdiff) else 0),
                  fmt_table(sdiff), "",
                  "Reading: a large `length` gain with an unchanged `return_per_step` means the advantage comes "
                  "from falling less; an unchanged `length` with a higher `return_per_step` means running "
                  "faster while alive.", ""]

    # ---- convergence: is the training curve still rising at the end? ----------------------------
    conv_rows = []
    for m in args.methods:
        for r in runs[m]:
            if r["progress"] is not None:
                conv_rows.append({"method": m, "seed": r["seed"], **convergence_stats(r["progress"])})
    conv = pd.DataFrame(conv_rows)
    if not conv.empty:
        conv.to_csv(out / "convergence.csv", index=False)
        conv_sum = []
        for m in args.methods:
            c = conv[conv["method"] == m]
            sm, slo, shi = one_sample_t(c["slope_per_1M"])
            dm, dlo, dhi = one_sample_t(c["tail_diff"])
            fin = float(c["final_return"].mean())
            conv_sum.append({"method": m, "n_seeds": len(c), "final_return(last10%)": fin,
                             "slope_per_1M": sm, "slope_t_lo": slo, "slope_t_hi": shi,
                             "slope_rel_%_per_1M": 100 * sm / abs(fin) if fin else np.nan,
                             "seeds_slope>0": int((c["slope_per_1M"] > 0).sum()),
                             "tail_diff(last10%-prev10%)": dm, "tail_t_lo": dlo, "tail_t_hi": dhi})
        conv_sum_df = pd.DataFrame(conv_sum)
        lines += ["## Convergence (training curves, stochastic policy)", "",
                  "`slope_per_1M`: least-squares slope of the training episodic return over the last 20% of "
                  "steps (return per 1M steps), t-interval over seeds. `tail_diff`: mean of the last 10% minus "
                  "the 10% before it.", "", fmt_table(conv_sum_df), ""]

    # ---- Phase-2 comparisons (seed-level Welch t; paired t for the same-model RMA variants) -----
    p2_rows = []
    extra = [tuple(p_.split(":")) for p_ in args.extra_pairs]
    for tr, ct in PHASE2_PAIRS + [e for e in extra if e not in PHASE2_PAIRS]:
        if tr not in runs or ct not in runs:
            continue
        for k in metrics_:
            ts = surv_seed[surv_seed["method"] == tr].set_index("seed")[f"{k}|all"]
            cs = surv_seed[surv_seed["method"] == ct].set_index("seed")[f"{k}|all"]
            r_ = seed_level_diff(ts.dropna().to_numpy(), cs.dropna().to_numpy(), reps=max(args.reps, 2000))
            row = {"pair": f"{tr}-{ct}", "metric": k, "diff": r_["diff"], "welch_lo": r_["t_lo"],
                   "welch_hi": r_["t_hi"], "n_treatment": r_["n_treatment"], "n_control": r_["n_control"],
                   "paired_lo": np.nan, "paired_hi": np.nan}
            if (tr, ct) in SAME_MODEL_PAIRS:
                common = ts.index.intersection(cs.index)
                _, plo, phi = one_sample_t((ts[common] - cs[common]).to_numpy())
                row.update(paired_lo=plo, paired_hi=phi)
            p2_rows.append(row)
    if p2_rows:
        p2 = pd.DataFrame(p2_rows)
        p2.to_csv(out / "phase2_pairs.csv", index=False)
        lines += ["## Phase-2 comparisons (all parameter sets; seed-level)", "",
                  "`welch_*`: Welch t-interval over independent seeds. `paired_*`: paired t-interval over "
                  "seeds, only for rma_true_z / rma_const_z vs rma, which are evaluations of the SAME trained "
                  "models (same seeds, same parameter sets, same episode seeds).", "",
                  *small_n_note(int(p2[["n_treatment", "n_control"]].min(axis=1).min()), "`welch_lo`, `welch_hi`"),
                  fmt_table(p2), ""]

    # ---- history ablation results of imported / local history methods, if available -----------
    abl_rows = []
    for m in args.methods:
        if m in IMPORTS:
            cand = IMPORTS[m].parent / "analysis" / "diagnostics"
            name = IMPORTS[m].name
        else:
            cand, name = root / "analysis" / "diagnostics", m
        f = cand / f"{name}_history_ablation_paired.csv"
        if f.exists():
            a = pd.read_csv(f)
            a = a[(a["metric"] == "return")]
            abl_rows += [{"method": m, **r} for r in a.to_dict("records")]
    if abl_rows:
        abl = pd.DataFrame(abl_rows)
        abl.to_csv(out / "history_ablation_summary.csv", index=False)
        lines += ["## History ablation (return; paired t over seeds; from scripts/diagnose/history_ablation.py)", "",
                  "`normal - zero` > 0 means the policy benefits from its history; `normal - shuffled` > 0 means "
                  "it reads the history (a mismatched history hurts).", "", fmt_table(abl), ""]

    # ---- RMA: z_hat estimation error over time within an episode -------------------------------
    zfiles = sorted((root / "rma").glob("seed_*/zhat_error_by_t.csv")) if "rma" in runs else []
    if zfiles:
        per_seed_t = pd.concat([pd.read_csv(f)[["t", "mean"]].assign(seed=f.parent.name) for f in zfiles])
        zt = per_seed_t.groupby("t")["mean"].agg(["mean", "min", "max", "count"]).reset_index()
        zt = zt.rename(columns={"mean": "z_mse_mean_over_seeds", "min": "seed_min", "max": "seed_max",
                                "count": "n_seeds"})
        zt.to_csv(out / "zhat_error_by_t.csv", index=False)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(zt["t"], zt["z_mse_mean_over_seeds"], label="mean over seeds")
        ax.fill_between(zt["t"], zt["seed_min"], zt["seed_max"], alpha=0.2, label="seed min-max")
        ax.set_xlabel("step within episode")
        ax.set_ylabel("MSE(z_hat, z)")
        ax.set_yscale("log")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "zhat_error_by_t.png", dpi=130)
        plt.close(fig)
        marks = [t for t in [0, 10, 25, 50, 100, 200, 500, 999] if t in set(zt["t"])]
        lines += ["## RMA: z_hat estimation error vs. step within episode (train-range eval sets)", "",
                  "Per seed: mean over parameter sets and episodes alive at step t; then over seeds. "
                  "Later steps average over fewer episodes (falls end episodes early).", "",
                  fmt_table(zt[zt["t"].isin(marks)]), ""]

        # per-dimension errors (latent z_j and physical parameters via the linear probe, see eval/zdiag.py)
        tables = [pd.read_csv(f).assign(seed=f.parent.name) for f in zfiles]
        dim_cols = [c for c in tables[0].columns if c.endswith("_sq")]
        if dim_cols:
            allz = pd.concat(tables)
            by_t_dim = allz.groupby("t")[dim_cols].mean().reset_index()        # mean over seeds per t
            by_t_dim.to_csv(out / "zhat_error_by_t_dim.csv", index=False)
            # overall per dimension: per seed, weight each step by its episode count; then mean over seeds
            per_seed_dim = allz.groupby("seed").apply(
                lambda d: pd.Series({c: np.average(d[c], weights=d["count"]) for c in dim_cols}),
                include_groups=False)
            probes = [pd.read_csv(f.parent / "zprobe.csv").set_index("param")["probe_r2"]
                      for f in zfiles if (f.parent / "zprobe.csv").exists()]
            phys = [c[:-3] for c in dim_cols if c.endswith("_sq") and not c.startswith("z")
                    and not c.endswith("_probe_floor_sq")]
            phys_df = pd.DataFrame([{
                "param": k,
                "zhat_decoded_sq_err": float(per_seed_dim[f"{k}_sq"].mean()),
                "probe_floor_sq_err": float(per_seed_dim[f"{k}_probe_floor_sq"].mean()),
                "probe_r2_mean_over_seeds": float(np.mean([p_[k] for p_ in probes])) if probes else np.nan,
            } for k in phys])
            latent_df = pd.DataFrame([{"latent_dim": c[:-3], "sq_err": float(per_seed_dim[c].mean())}
                                      for c in dim_cols if c.startswith("z") and c[1:-3].isdigit()])
            phys_df.to_csv(out / "zhat_error_physical.csv", index=False)
            latent_df.to_csv(out / "zhat_error_latent.csv", index=False)
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            for i, k in enumerate(phys):
                ax.plot(by_t_dim["t"], by_t_dim[f"{k}_sq"], color=f"C{i}", label=k)
                ax.plot(by_t_dim["t"], by_t_dim[f"{k}_probe_floor_sq"], color=f"C{i}", ls=":", lw=0.8)
            ax.set_xlabel("step within episode")
            ax.set_ylabel("squared error (normalized e units)")
            ax.set_yscale("log")
            ax.set_title("decoded e_hat error (solid) vs probe floor (dotted)", fontsize=9)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out / "zhat_error_by_t_physical.png", dpi=130)
            plt.close(fig)
            lines += ["### Per dimension", "",
                      "z is an 8-d latent (z = mu(e)); its dimensions are not the physical parameters. Physical "
                      "errors use a linear probe e ~= A z + b fitted on each trained mu (see eval/zdiag.py): "
                      "`zhat_decoded_sq_err` = (A z_hat + b - e)^2, `probe_floor_sq_err` = (A z + b - e)^2 "
                      "(what the probe loses even with the true z). A low probe R^2 means mu does not (linearly) "
                      "encode that parameter. Units: normalized e (training range -> [-1, 1]).", "",
                      fmt_table(phys_df, ".4f"), "", fmt_table(latent_df, ".4f"), "",
                      "By step within episode (mean over seeds): `zhat_error_by_t_dim.csv`, "
                      "`zhat_error_by_t_physical.png`.", ""]

    # ---- split by the weakest actuator gain (IQM + paired bootstrap) ----------------------------
    group_rows = []
    for gname, mask in groups.items():
        n_g = int(mask.sum())
        if n_g == 0:
            lines.append(f"- group {gname}: no parameter sets, skipped")
            continue
        sub = {m: s[:, mask] for m, s in scores.items()}
        g_iqm = iqm_with_ci(sub, reps=args.reps)
        for m in args.methods:
            group_rows.append({"group": gname, "n_param_sets": n_g, "row": m, "value": g_iqm[m][0],
                               "ci_low": g_iqm[m][1], "ci_high": g_iqm[m][2], "mean": float(sub[m].mean())})
        if have_pair:
            d_g, lo_g, hi_g = iqm_difference_ci(sub[args.treatment], sub[args.control], reps=args.reps)
            group_rows.append({"group": gname, "n_param_sets": n_g, "row": f"{args.treatment}-{args.control}",
                               "value": d_g, "ci_low": lo_g, "ci_high": hi_g, "mean": np.nan})
    group_df = pd.DataFrame(group_rows)
    group_df.to_csv(out / "group_comparison.csv", index=False)
    lines += [
        f"## Split by weakest actuator gain (threshold {args.gain_threshold}), IQM",
        "",
        "Method rows: IQM with rliable CI. Difference row: IQM difference with paired bootstrap CI.",
        "",
        fmt_table(group_df) if not group_df.empty else "(no groups)",
        "",
        CI_NOTE,
    ]

    (out / "gap_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nfigures and tables in {out}")


if __name__ == "__main__":
    main()
