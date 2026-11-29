"""PPO target_kl early stopping, read directly from the training logs (no training, no evaluation).

    .venv/Scripts/python.exe scripts/diagnose/kl_early_stop.py          # writes results_replication/

Only <run>/seed_*/progress.csv and config.yaml are read. Per run (= one training seed):
    early_stop_frac    fraction of PPO iterations with epochs_done < update_epochs (the actual early stops)
    mean_epochs_done   mean number of epochs completed per iteration
    kl_proxy_frac      fraction of iterations with approx_kl > target_kl (the proxy used for the old
                       Mac runs, which did not log epochs_done; kept for comparison)
    proxy_agreement    fraction of iterations where the proxy and the actual early stop agree
Windows: the whole run, four training phases (0-0.5M, 0.5-1.0M, 1.0-1.5M, 1.5-2.0M) and 100k-step bins.
An iteration belongs to the window containing its global_step (the step count at the END of its
rollout), i.e. window (lo, hi] -- the same convention as dr_adapt.eval.report.bin_series.
RMA: only phase 1 (progress.csv, PPO with the true z) is used; phase 2 is supervised regression of the
adaptation module, not a PPO update, and is not logged there.

Method level: mean over seeds with a t 95% interval; pairwise Welch t intervals over seeds.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from dr_adapt.eval.diagnostics import one_sample_t  # noqa: E402
from dr_adapt.eval.plots import seed_level_diff  # noqa: E402
from dr_adapt.eval.report import METHODS, bin_series, color, curve_band, label, savefig, seed_dirs  # noqa: E402

KL_METHODS = ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma"]
PAIRS = [("history_mlp", "dr"), ("hmlp_frozen", "dr"), ("history_mlp", "hmlp_frozen")]
PHASES = [("0-0.5M", 0, 500_000), ("0.5-1.0M", 500_000, 1_000_000), ("1.0-1.5M", 1_000_000, 1_500_000),
          ("1.5-2.0M", 1_500_000, 2_000_000)]
WINDOWS = [("all", 0, np.inf)] + PHASES
QUANTITIES = ["early_stop_frac", "mean_epochs_done", "kl_proxy_frac", "proxy_agreement"]


def iteration_flags(progress: pd.DataFrame, update_epochs: int, target_kl: float) -> pd.DataFrame:
    """Per-iteration flags: early (epochs_done < update_epochs; NaN if not logged) and proxy (approx_kl > target_kl)."""
    d = pd.DataFrame({"global_step": progress["global_step"].to_numpy()})
    if "epochs_done" in progress.columns:
        d["epochs_done"] = progress["epochs_done"].astype(float)
        d["early"] = (d["epochs_done"] < update_epochs).astype(float)
    else:
        d["epochs_done"] = np.nan
        d["early"] = np.nan
    d["proxy"] = (progress["approx_kl"] > target_kl).astype(float)
    d["agree"] = (d["early"] == d["proxy"]).astype(float).where(d["early"].notna())
    return d


def window_stats(flags: pd.DataFrame, lo: float, hi: float) -> dict:
    """Statistics of the iterations with lo < global_step <= hi (NaN if there are none)."""
    w = flags[(flags.global_step > lo) & (flags.global_step <= hi)]
    if w.empty:
        return {"n_iter": 0, **{q: np.nan for q in QUANTITIES}}
    return {"n_iter": len(w), "early_stop_frac": w["early"].mean(), "mean_epochs_done": w["epochs_done"].mean(),
            "kl_proxy_frac": w["proxy"].mean(), "proxy_agreement": w["agree"].mean()}


def load_method(run_dir: Path) -> list[tuple[int, pd.DataFrame, dict]]:
    """(seed, iteration flags, settings) for every seed_* directory with a progress.csv."""
    out = []
    for sd in seed_dirs(run_dir):
        p = sd / "progress.csv"
        if not p.exists():
            continue
        cfg = yaml.safe_load((sd / "config.yaml").read_text(encoding="utf-8"))
        ppo = cfg["ppo"]
        if ppo.get("target_kl") is None:
            raise SystemExit(f"{sd}: target_kl is null; early stopping is not defined for this run")
        settings = {"update_epochs": int(ppo["update_epochs"]), "target_kl": float(ppo["target_kl"]),
                    "total_steps": int(cfg["run"]["total_steps"]), "method": cfg["run"]["method"]}
        if cfg["run"]["method"] == "rma":
            settings["phase1_env_steps"] = int(cfg["rma"]["phase1_env_steps"]) if "phase1_env_steps" in cfg.get(
                "rma", {}) else None
        flags = iteration_flags(pd.read_csv(p), settings["update_epochs"], settings["target_kl"])
        out.append((int(sd.name.split("_")[1]), flags, settings))
    return out


def per_seed_table(runs: dict[str, list]) -> pd.DataFrame:
    rows = []
    for m, seeds in runs.items():
        for seed, flags, st in seeds:
            for name, lo, hi in WINDOWS:
                rows.append({"method": m, "seed": seed, "window": name, "update_epochs": st["update_epochs"],
                             "target_kl": st["target_kl"], "epochs_done_logged": bool(flags["early"].notna().any()),
                             **window_stats(flags, lo, hi)})
    return pd.DataFrame(rows)


def method_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, w), g in per_seed.groupby(["method", "window"], sort=False):
        for q in QUANTITIES:
            v = g[q].to_numpy(dtype=float)
            mean, lo, hi = one_sample_t(v)
            rows.append({"method": m, "window": w, "quantity": q, "n_seeds": int(np.isfinite(v).sum()),
                         "mean": mean, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def pair_table(per_seed: pd.DataFrame, pairs=PAIRS) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        for w, _, _ in WINDOWS:
            for q in QUANTITIES:
                va = per_seed[(per_seed.method == a) & (per_seed.window == w)][q].dropna().to_numpy()
                vb = per_seed[(per_seed.method == b) & (per_seed.window == w)][q].dropna().to_numpy()
                if len(va) == 0 or len(vb) == 0:
                    continue
                r = seed_level_diff(va, vb, reps=2000)
                rows.append({"pair": f"{a}-{b}", "window": w, "quantity": q, "diff": r["diff"],
                             "welch_lo": r["t_lo"], "welch_hi": r["t_hi"], "n_a": len(va), "n_b": len(vb)})
    return pd.DataFrame(rows)


def binned_table(runs: dict[str, list], bin_size: int, max_step: int) -> pd.DataFrame:
    """Per bin of `bin_size` steps: mean over seeds (t 95% interval) of each seed's bin value."""
    frames = []
    for m, seeds in runs.items():
        for col, q in [("early", "early_stop_frac"), ("epochs_done", "mean_epochs_done"), ("proxy", "kl_proxy_frac")]:
            binned = [bin_series(f.global_step, f[col], bin_size, max_step) for _, f, _ in seeds]
            if not binned:
                continue
            band = curve_band(binned)
            frames.append(band.assign(method=m, quantity=q))
    df = pd.concat(frames, ignore_index=True)
    return df[["method", "quantity", "step", "n_seeds", "mean", "lo", "hi"]]


def plot_trigger(binned: pd.DataFrame, ax, bin_size: int) -> None:
    """Actual early-stop fraction per bin, one line (+ t band) per method; legend outside the axes."""
    b = binned[(binned.quantity == "early_stop_frac") & (binned.n_seeds > 0)]
    for m in dict.fromkeys(b.method):
        s = b[b.method == m]
        name = "RMA (phase 1 only)" if m == "rma" else label(m)
        ax.plot(s.step, s["mean"], color=color(m), lw=1.5, label=f"{name} (n={int(s.n_seeds.max())})")
        ax.fill_between(s.step, s.lo, s.hi, color=color(m), alpha=0.18, lw=0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("fraction of PPO iterations stopped early\n(epochs_done < update_epochs)")
    ax.set_title(f"Actual target_kl early stopping over training ({bin_size // 1000}k-step bins)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def _ci(mean, lo, hi, f="{:.3f}") -> str:
    if not np.isfinite(mean):
        return "n/a"
    return f.format(mean) if not (np.isfinite(lo) and np.isfinite(hi)) else f"{f.format(mean)} [{f.format(lo)}, {f.format(hi)}]"


def write_markdown(summary: pd.DataFrame, pairs: pd.DataFrame, per_seed: pd.DataFrame, settings: dict,
                   inputs: dict, path: Path) -> None:
    fmt = {"early_stop_frac": "{:.3f}", "mean_epochs_done": "{:.2f}", "kl_proxy_frac": "{:.3f}",
           "proxy_agreement": "{:.3f}"}
    methods = list(dict.fromkeys(summary.method))

    def cell(m, w, q):
        r = summary[(summary.method == m) & (summary.window == w) & (summary.quantity == q)]
        return _ci(*r[["mean", "ci_lo", "ci_hi"]].iloc[0], fmt[q]) if len(r) else "n/a"

    overall = pd.DataFrame([{"Method": label(m), "Seeds": int(per_seed[(per_seed.method == m)
                                                                         & (per_seed.window == "all")].shape[0]),
                             "Early-stop fraction": cell(m, "all", "early_stop_frac"),
                             "Mean epochs done": cell(m, "all", "mean_epochs_done"),
                             "Proxy: approx_kl > target_kl": cell(m, "all", "kl_proxy_frac"),
                             "Proxy agrees with actual": cell(m, "all", "proxy_agreement")} for m in methods])
    lines = ["# PPO target_kl early stopping (from progress.csv)", "",
             f"Settings read from every run's config.yaml: update_epochs = {settings['update_epochs']}, "
             f"target_kl = {settings['target_kl']}. Inputs: " + ", ".join(f"`{m}`: `{d}`" for m, d in inputs.items())
             + ".", "",
             "Per seed: early-stop fraction = share of PPO iterations with `epochs_done < update_epochs`; mean epochs "
             "done; proxy = share of iterations with `approx_kl > target_kl` (the only quantity available for the "
             "old Mac runs; it also counts a crossing in the final epoch, which is not an early stop). Cells: mean "
             "over seeds with a t 95% interval over seeds. An iteration is assigned to the window containing its "
             "global_step (window (lo, hi]).",
             f"RMA: phase 1 only (PPO with the true z; phase1_env_steps in config: {settings.get('rma_phase1', 'n/a')}); "
             "phase 2 is not a PPO update. RMA's 1.5-2.0M window is therefore empty (n/a).", "",
             "## Whole run", "", md_table(overall), ""]
    for q, name in [("early_stop_frac", "Early-stop fraction"), ("mean_epochs_done", "Mean epochs done"),
                    ("kl_proxy_frac", "Proxy (approx_kl > target_kl)")]:
        t = pd.DataFrame([{"Method": label(m), **{w: cell(m, w, q) for w, _, _ in PHASES}} for m in methods])
        lines += [f"## {name} by training phase", "", md_table(t), ""]
    if len(pairs):
        show = pairs.copy()
        show["pair"] = [" − ".join(label(x) for x in p.split("-")) for p in show["pair"]]
        for c in ["diff", "welch_lo", "welch_hi"]:
            show[c] = show[c].map(lambda v: "" if not np.isfinite(v) else f"{v:.3f}")
        show["excludes 0"] = ["yes" if (lo > 0 or hi < 0) else "no" for lo, hi in zip(pairs.welch_lo, pairs.welch_hi)]
        lines += ["## Pairwise comparisons (Welch t 95% interval over seeds)", "", md_table(show), "",
                  f"{len(pairs)} unadjusted intervals; no multiple-comparison correction."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect(roots: dict, methods=KL_METHODS) -> tuple[dict, dict]:
    runs, inputs = {}, {}
    for m in methods:
        st = METHODS[m]
        d = Path(roots[st.root]) / st.run_dir
        seeds = load_method(d)
        if seeds:
            runs[m], inputs[m] = seeds, str(d)
    return runs, inputs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_replication")
    ap.add_argument("--screen", default="runs/screen_hopper")
    ap.add_argument("--frozen", default="runs/hmlp_frozen")
    ap.add_argument("--bin-size", type=int, default=100_000)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, inputs = collect({"screen": args.screen, "frozen": args.frozen})
    if not runs:
        raise SystemExit("no progress.csv found")
    all_settings = [st for seeds in runs.values() for _, _, st in seeds]
    ue = {s["update_epochs"] for s in all_settings}
    tk = {s["target_kl"] for s in all_settings}
    if len(ue) != 1 or len(tk) != 1:
        raise SystemExit(f"runs differ in update_epochs {ue} or target_kl {tk}; summarise them separately")
    settings = {"update_epochs": ue.pop(), "target_kl": tk.pop(),
                "rma_phase1": sorted({s["phase1_env_steps"] for s in all_settings if s.get("phase1_env_steps")})}
    max_step = max(s["total_steps"] for s in all_settings)

    per_seed = per_seed_table(runs)
    summary = method_summary(per_seed)
    pairs = pair_table(per_seed)
    binned = binned_table(runs, args.bin_size, max_step)
    per_seed.to_csv(out / "kl_early_stop_per_seed.csv", index=False)
    summary.to_csv(out / "kl_early_stop.csv", index=False)
    pairs.to_csv(out / "kl_early_stop_pairs.csv", index=False)
    binned.to_csv(out / "kl_early_stop_binned.csv", index=False)
    write_markdown(summary, pairs, per_seed, settings, inputs, out / "kl_early_stop.md")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    plot_trigger(binned, ax, args.bin_size)
    savefig(fig, out / "fig_kl_trigger")
    plt.close(fig)
    print(f"wrote kl_early_stop.{{csv,md}}, kl_early_stop_{{per_seed,pairs,binned}}.csv, fig_kl_trigger.{{png,pdf}} "
          f"to {out}/")
    return per_seed, summary, pairs, binned


if __name__ == "__main__":
    main()
