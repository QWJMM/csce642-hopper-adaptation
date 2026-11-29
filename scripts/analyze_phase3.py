"""Aggregate Phase 3 evaluations (written by scripts/phase3_eval.py) into tables and figures.

    python scripts/analyze_phase3.py --root runs/screen_hopper
    python scripts/analyze_phase3.py --root runs/screen_hopper \
        --methods nominal dr oracle history_mlp rma rma_true_z hmlp_frozen \
        --import hmlp_frozen=runs/hmlp_frozen/history_mlp_frozen \
        --extra-pairs hmlp_frozen:dr hmlp_frozen:history_mlp rma:hmlp_frozen

Unit of analysis = one training seed (episodes are averaged within a seed first). Comparisons give
the Welch t-interval over seeds; rma_true_z vs rma (same trained models, same episode seeds) also get
a paired t-interval. `--import LABEL=DIR` adds a method whose seed_* directories live in another root
(as in analyze_gap.py); its Phase 3 settings must match the root's. Writes <root>/analysis/phase3/ (or --out) (CSVs, PNGs, phase3_summary.md). Every number is
computed from the per-run CSVs.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dr_adapt.eval.diagnostics import one_sample_t
from dr_adapt.eval.plots import seed_level_diff

VIRTUAL = {"rma_true_z": ("rma", "_true_z")}
PAIRS = [("oracle", "dr"), ("history_mlp", "dr"), ("rma", "dr"), ("rma", "history_mlp"), ("oracle", "rma"),
         ("rma_true_z", "rma")]
SAME_MODEL = {("rma_true_z", "rma")}
IMPORTS: dict[str, Path] = {}  # label -> directory with seed_* of a method evaluated in ANOTHER root (--import)


def fmt(df: pd.DataFrame, f: str = ".2f") -> str:
    try:
        return df.to_markdown(index=False, floatfmt=f)
    except ImportError:
        return df.to_string(index=False)


def load(root: Path, method: str, kind: str) -> pd.DataFrame:
    """Concatenate phase3_<kind>{suffix}.csv over seeds, with method / seed columns."""
    d, sfx = VIRTUAL.get(method, (method, ""))
    base = IMPORTS[method] if method in IMPORTS else root / d
    frames = []
    for sd in sorted(base.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
        f = sd / f"phase3_{kind}{sfx}.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(method=method, seed=int(sd.name.split("_")[1])))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pair_table(per_seed: pd.DataFrame, metrics: list[str], methods: list[str], pairs=None) -> pd.DataFrame:
    rows = []
    for cond in per_seed["condition"].unique():
        c = per_seed[per_seed["condition"] == cond]
        for tr, ct in (PAIRS if pairs is None else pairs):
            if tr not in methods or ct not in methods:
                continue
            for m in metrics:
                a = c[c.method == tr].set_index("seed")[m].dropna()
                b = c[c.method == ct].set_index("seed")[m].dropna()
                if len(a) == 0 or len(b) == 0:
                    continue
                r = seed_level_diff(a.to_numpy(), b.to_numpy(), reps=2000)
                row = {"condition": cond, "pair": f"{tr}-{ct}", "metric": m, "diff": r["diff"],
                       "welch_lo": r["t_lo"], "welch_hi": r["t_hi"], "n_a": len(a), "n_b": len(b),
                       "paired_lo": np.nan, "paired_hi": np.nan}
                if (tr, ct) in SAME_MODEL:
                    common = a.index.intersection(b.index)
                    _, row["paired_lo"], row["paired_hi"] = one_sample_t((a[common] - b[common]).to_numpy())
                rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+", default=["nominal", "dr", "oracle", "history_mlp", "rma", "rma_true_z"])
    ap.add_argument("--import", dest="imports", nargs="*", default=[], metavar="LABEL=DIR",
                    help="add a method evaluated in another root: DIR contains its seed_* directories. Use LABEL in "
                         "--methods")
    ap.add_argument("--extra-pairs", nargs="*", default=[], metavar="TREAT:CTRL", help="additional comparisons")
    ap.add_argument("--out", default=None, help="output directory (default: <root>/analysis/phase3)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    IMPORTS.clear()
    for spec in args.imports:
        lab, d = spec.split("=", 1)
        IMPORTS[lab] = Path(d)
    check_import_settings(root)
    pairs = PAIRS + [e for e in (tuple(x.split(":")) for x in args.extra_pairs) if e not in PAIRS]
    out = Path(args.out) if args.out else root / "analysis" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    methods = [m for m in args.methods if not load(root, m, "extrap").empty]
    lines = ["# Phase 3 evaluation summary (auto-generated from per-run CSVs)", "",
             f"Methods with results: {', '.join(methods)}. Unit = training seed (episodes averaged within a "
             "seed). `welch_*`: Welch t over seeds; `paired_*`: paired t over seeds (same models).", ""]

    # ---------------------------------------------------------------- (a) extrapolation
    ex = pd.concat([load(root, m, "extrap") for m in methods], ignore_index=True)
    ex_seed = ex.groupby(["method", "seed", "condition"])[["return", "length", "fall"]].mean().reset_index()
    ex_seed.to_csv(out / "extrap_per_seed.csv", index=False)
    conds = list(dict.fromkeys(ex["condition"]))
    ex_sum = ex_seed.groupby(["condition", "method"])[["return", "fall", "length"]].mean().reset_index()
    ex_sum["n_seeds"] = ex_seed.groupby(["condition", "method"]).size().to_numpy()
    ex_sum.to_csv(out / "extrap_summary.csv", index=False)
    wide = ex_sum.pivot(index="condition", columns="method", values="return").reindex(conds)[methods]
    wide_fall = ex_sum.pivot(index="condition", columns="method", values="fall").reindex(conds)[methods]
    ex_pairs = pair_table(ex_seed, ["return", "fall"], methods, pairs)
    ex_pairs.to_csv(out / "extrap_pairs.csv", index=False)
    lines += ["## (a) Extrapolation: mean return over seeds", "", fmt(wide.reset_index(), ".0f"), "",
              "Fall rate:", "", fmt(wide_fall.reset_index(), ".2f"), "",
              "Pairwise (return), Welch over seeds:", "",
              fmt(ex_pairs[ex_pairs.metric == "return"], ".1f"), ""]

    ncol = 4
    nrow = int(np.ceil(len(conds) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, cond in zip(axes.ravel(), conds):
        c = ex_seed[ex_seed.condition == cond]
        for i, m in enumerate(methods):
            v = c[c.method == m]["return"].to_numpy()
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=f"C{i}", alpha=0.7)
            if len(v):
                ax.hlines(v.mean(), i - 0.3, i + 0.3, color=f"C{i}", lw=2)
        ax.set_xticks(range(len(methods)), methods, rotation=45, ha="right", fontsize=7)
        ax.set_title(cond, fontsize=9)
    for ax in axes.ravel()[len(conds):]:
        ax.axis("off")
    fig.suptitle("Extrapolation: return per seed (points) and mean over seeds (bars)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "extrap_return.png", dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------- (b) mid-episode change, per T0
    import json
    metas = [json.loads(f.read_text()) for f in meta_files(root)]
    change_settings = {}
    for mt in metas:
        for t0_key, v in mt.get("change", {}).items():
            change_settings.setdefault(int(t0_key), v["settings"])
    n_change_pairs = 0
    for t0 in sorted(change_settings):
        pairs_t0, section = change_section(root, out, methods, t0, change_settings[t0], pairs)
        n_change_pairs += len(pairs_t0)
        lines += section

    # ---------------------------------------------------------------- header: design + multiplicity
    extrap_eps = sorted({mt["extrap"]["settings"]["episodes"] for mt in metas if "extrap" in mt})
    n_seeds = ex_seed.groupby("method")["seed"].nunique().to_dict()
    n_total = len(ex_pairs) + n_change_pairs
    header = [
        "### Design and multiple comparisons", "",
        f"- episodes per condition per seed: extrapolation {extrap_eps}; mid-episode change "
        + ", ".join(f"T0={t}: {st['episodes']}" for t, st in sorted(change_settings.items())),
        f"- seeds per method: {n_seeds}",
        f"- extrapolation conditions: {len(conds)}; change conditions per T0: "
        + ", ".join(str(t) for t in sorted(change_settings)),
        f"- **number of pairwise intervals in this report: {n_total}** (extrapolation {len(ex_pairs)}, "
        f"mid-episode change {n_change_pairs}). Each is an unadjusted 95% interval, so about "
        f"{0.05 * n_total:.0f} of them are expected to exclude 0 by chance even if no method differs. Treat "
        "individual 'significant' cells as exploratory; confirm key claims with a pre-specified comparison "
        "(or a multiplicity correction such as Holm) and more seeds.",
        "",
    ]
    lines[3:3] = header
    _finish(out, lines)


def meta_files(root: Path) -> list[Path]:
    """phase3_meta.json of every run in the root and in the imported directories."""
    return sorted(root.glob("*/seed_*/phase3_meta.json")) + [f for d in IMPORTS.values()
                                                            for f in sorted(d.glob("seed_*/phase3_meta.json"))]


def check_import_settings(root: Path) -> None:
    """Imported runs must have been evaluated with the same Phase 3 settings as the root (per T0 present in both)."""
    import json

    def settings(files):
        ex, ch = set(), {}
        for f in files:
            mt = json.loads(f.read_text())
            if "extrap" in mt:
                ex.add(json.dumps(mt["extrap"]["settings"], sort_keys=True))
            for t0, v in mt.get("change", {}).items():
                ch.setdefault(t0, set()).add(json.dumps(v["settings"], sort_keys=True))
        return ex, ch

    ref_ex, ref_ch = settings(sorted(root.glob("*/seed_*/phase3_meta.json")))
    for lab, d in IMPORTS.items():
        ex, ch = settings(sorted(d.glob("seed_*/phase3_meta.json")))
        if ref_ex and ex and ex != ref_ex:
            raise SystemExit(f"--import {lab}: extrapolation settings differ from {root}: {ex} vs {ref_ex}")
        for t0 in set(ch) & set(ref_ch):
            if ch[t0] != ref_ch[t0]:
                raise SystemExit(f"--import {lab}: T0={t0} settings differ from {root}: {ch[t0]} vs {ref_ch[t0]}")


def change_section(root: Path, out: Path, methods: list[str], t0: int, settings: dict, pairs=None):
    """Tables, figures and markdown lines for the mid-episode change evaluated at `t0`."""
    tag = f"t{t0}"
    ch = pd.concat([load(root, m, f"change_{tag}") for m in methods], ignore_index=True)
    if ch.empty:
        return pd.DataFrame(), []
    reached = ch[ch["reached_change"].astype(bool)]
    ch_seed = ch.groupby(["method", "seed", "condition"]).agg(
        reached_frac=("reached_change", "mean"), n_eps=("episode", "size")).reset_index()
    rs = reached.groupby(["method", "seed", "condition"]).agg(
        return_=("return", "mean"), d_survival_after=("d_survival_after", "mean"),
        d_return_after=("d_return_after", "mean"), fell_within=("fell_within", "mean"),
        control_fell_within=("control_fell_within", "mean"), drop=("drop", "mean"),
        fall_after=("fall_after", "mean"), recovered=("recovered", "mean"),
        recovery_time_median=("recovery_time", "median")).reset_index()
    ch_seed = ch_seed.merge(rs, on=["method", "seed", "condition"], how="left").rename(columns={"return_": "return"})
    ch_seed.to_csv(out / f"change_per_seed_{tag}.csv", index=False)
    main_cols = ["reached_frac", "d_survival_after", "d_return_after", "fell_within", "control_fell_within"]
    rate_cols = ["drop", "fall_after", "recovered", "recovery_time_median"]
    ch_sum = ch_seed.groupby(["condition", "method"])[main_cols + rate_cols].mean().reset_index()
    ch_sum["n_eps_reached"] = (ch_seed.assign(k=ch_seed.reached_frac * ch_seed.n_eps)
                               .groupby(["condition", "method"])["k"].sum().round().astype(int).to_numpy())
    ch_sum.to_csv(out / f"change_summary_{tag}.csv", index=False)
    ch_pairs = pair_table(ch_seed, ["d_survival_after", "d_return_after", "fell_within", "drop", "recovered"],
                          methods, pairs)
    ch_pairs.to_csv(out / f"change_pairs_{tag}.csv", index=False)
    within = settings.get("within", 200)
    lines = [f"## (b) Mid-episode change: T0 = {t0}, gain -> {settings.get('change_value')} "
             f"({settings.get('episodes')} episodes per condition per seed)", "",
             "Only episodes that were still alive at T0 count (`reached_frac`, `n_eps_reached`: fraction / "
             "total number over seeds). Each change episode is paired with a no-change CONTROL episode "
             "(same seed, identical up to T0 -- checked): `d_survival_after` / `d_return_after` = steps "
             "survived / return collected after T0, change minus control (negative = the change hurt). "
             f"`fell_within`: fell within {within} steps after T0 with the change; `control_fell_within`: "
             "the same without the change.", "",
             "Reward-rate metrics as originally specified (`drop` = mean reward over [T0-50, T0) minus over "
             "[T0, T0+100); `recovered` / `recovery_time_median` = a 25-step rolling mean after T0 reaching "
             "90% of the pre-change rate) are reported too, but on Hopper they are close to uninformative: "
             "the per-step reward often does not decrease after the change (the robot falls rather than "
             "slows down), so nearly every episode 'recovers' in the minimum 25 steps.", "",
             fmt(ch_sum, ".2f"), "", "Pairwise, Welch over seeds:", "", fmt(ch_pairs, ".2f"), ""]

    rw = pd.concat([load(root, m, f"change_rewards_{tag}") for m in methods], ignore_index=True)
    change_names = sorted(ch.condition.unique())
    fig, axes = plt.subplots(2, len(change_names), figsize=(5 * len(change_names), 6), squeeze=False)
    for k, cond in enumerate(change_names):
        n_eps = ch[ch.condition == cond].groupby(["method", "seed"]).size()
        for style, cname in [("-", cond), (":", f"{cond} [control]")]:
            c = rw[rw.condition == cname]
            for i, m in enumerate(methods):
                cm = c[c.method == m]
                if cm.empty:
                    continue
                alive = cm.groupby(["seed", "t"]).size().div(n_eps.loc[m], level="seed").groupby("t").mean()
                axes[1, k].plot(alive.index, alive, color=f"C{i}", ls=style, lw=1,
                                label=m if style == "-" else None)
                if style == "-":
                    rate = cm.groupby(["seed", "t"])["reward"].mean().groupby("t").mean()  # alive episodes
                    axes[0, k].plot(rate.index, rate.rolling(10, min_periods=1).mean(), color=f"C{i}", label=m, lw=1)
        for r in range(2):
            axes[r, k].axvline(t0, color="k", ls="--", lw=0.8)
            axes[r, k].set_xlim(max(0, t0 - 200), t0 + 400)
        axes[0, k].set_title(cond, fontsize=9)
        axes[0, k].set_ylabel("reward (10-step mean, alive eps)")
        axes[1, k].set_ylabel("fraction alive (dotted: no-change control)")
        axes[1, k].set_xlabel("step")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"change_curves_{tag}.png", dpi=130)
    plt.close(fig)

    if "rma" in methods:
        zf = [(sd, sd / f"phase3_change_zerr_{tag}.csv") for sd in (root / "rma").glob("seed_*")]
        zf = [(sd, f) for sd, f in zf if f.exists()]
        if zf:
            z = pd.concat([pd.read_csv(f).assign(seed=sd.name) for sd, f in zf], ignore_index=True)
            cols = ["z_mse"] + [c for c in z.columns if c.endswith("_sq") and c.startswith(("gain_", "mass", "friction"))
                                and not c.endswith("_probe_floor_sq")]
            zt = z.groupby(["condition", "seed", "t"])[cols].mean().groupby(["condition", "t"]).mean().reset_index()
            zt.to_csv(out / f"rma_change_zerr_by_t_{tag}.csv", index=False)
            win = {"before [T0-50,T0)": (t0 - 50, t0), "after [T0,T0+50)": (t0, t0 + 50),
                   "after [T0+50,T0+150)": (t0 + 50, t0 + 150), "after [T0+150,T0+300)": (t0 + 150, t0 + 300)}
            wrows = []
            for cond in zt.condition.unique():
                for wname, (a, b) in win.items():
                    sub = zt[(zt.condition == cond) & (zt.t >= a) & (zt.t < b)]
                    wrows.append({"condition": cond, "window": wname, "n_steps": len(sub),
                                  **{c: sub[c].mean() for c in cols}})
            wdf = pd.DataFrame(wrows)
            wdf.to_csv(out / f"rma_change_zerr_windows_{tag}.csv", index=False)
            fig, axes = plt.subplots(1, zt.condition.nunique(), figsize=(5 * zt.condition.nunique(), 3.5),
                                     squeeze=False)
            for k, cond in enumerate(sorted(zt.condition.unique())):
                sub = zt[zt.condition == cond]
                for i, c in enumerate(cols[1:]):
                    axes[0, k].plot(sub.t, sub[c].rolling(5, min_periods=1).mean(), color=f"C{i}", label=c[:-3], lw=1)
                axes[0, k].axvline(t0, color="k", ls="--", lw=0.8)
                axes[0, k].set_xlim(max(0, t0 - 200), t0 + 400)
                axes[0, k].set_yscale("log")
                axes[0, k].set_title(f"RMA decoded e_hat error: {cond}", fontsize=9)
                axes[0, k].set_xlabel("step")
            axes[0, 0].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out / f"rma_change_zerr_{tag}.png", dpi=130)
            plt.close(fig)
            lines += [f"### RMA: z_hat error before / after the change (T0 = {t0}; mean over seeds of per-step means)",
                      "", "Physical columns are squared errors of e_hat decoded by the linear probe on mu "
                      "(normalized units; see eval/zdiag.py).", "", fmt(wdf, ".4f"), ""]
    return ch_pairs, lines


def _finish(out: Path, lines: list[str]) -> None:
    (out / "phase3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))
    print(f"\nwritten to {out}")




if __name__ == "__main__":
    main()
