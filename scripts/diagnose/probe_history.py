"""Linear probes for dynamics parameters on history representations (see dr_adapt/eval/probe.py).

    # full run on the default-range experiment (collect features, fit probes, summarize)
    .venv/Scripts/python.exe scripts/diagnose/probe_history.py --root runs/screen_hopper --workers 8

Stages: --stage collect | fit | all (default all). Collected features are cached in
<out>/features/<method>_seed<k>.npz, so `--stage fit` can be re-run without re-simulating.
Writes <out> (default <root>/analysis/probe/): probe_summary.md, probe_per_seed.csv,
probe_bins_per_seed.csv, probe_r2.png, collect_checks.csv.
Only trained models are READ; nothing is trained or modified.
"""

import os

# one BLAS / torch thread per worker process (set before numpy / torch are imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dr_adapt.algos.ppo import load_checkpoint  # noqa: E402
from dr_adapt.envs.randomization import DynParams, RandomizationConfig  # noqa: E402
from dr_adapt.eval.diagnostics import actuator_names, one_sample_t  # noqa: E402
from dr_adapt.eval.evaluate import load_param_set  # noqa: E402
from dr_adapt.eval.plots import seed_level_diff  # noqa: E402
from dr_adapt.eval.probe import collect_run, probe_feature  # noqa: E402

DEFAULT_LABELS = {"history_mlp": "hmlp", "rma": "rma"}


def seeds_of(root: Path, method: str, only=None) -> list[int]:
    s = sorted(int(d.name.split("_")[1]) for d in (root / method).glob("seed_*") if (d / "model.pt").exists())
    return [x for x in s if not only or x in only]


def collect_job(args):
    root, method, seed, label, params_n, episodes, eval_seed, controls, feat_dir = args
    torch.set_num_threads(1)
    run = Path(root) / method / f"seed_{seed}"
    agent, norm, meta = load_checkpoint(run / "model.pt")
    params = [DynParams.from_dict(d) for d in load_param_set(Path(root) / "eval_params.json")["params"]][:params_n]
    arrays, returns, hashes = collect_run(agent, norm, meta, params, episodes, eval_seed,
                                          RandomizationConfig.from_dict(meta["randomization"]), label, controls)
    np.savez_compressed(Path(feat_dir) / f"{method}_seed{seed}.npz", **arrays)
    # sanity: the probing rollouts must be the official evaluation episodes
    ret = pd.DataFrame(returns)
    diff = len_diff = np.nan
    off_f = run / "eval_train_range.csv"
    if off_f.exists():
        off = pd.read_csv(off_f).merge(ret, on=["param_idx", "episode"], suffixes=("_official", "_probe"))
        if len(off):
            # returns go through a CSV round trip (~1e-14 rounding); lengths must match exactly
            diff = float(np.max(np.abs(off["return_official"] - off["return_probe"])))
            len_diff = int(np.max(np.abs(off["length_official"] - off["length_probe"])))
    return {"method": method, "seed": seed, "n_steps": int(len(arrays["t"])), "n_episodes": len(ret),
            "max_abs_return_diff_vs_official_eval": diff, "max_abs_length_diff_vs_official_eval": len_diff,
            "random_enc_unchanged": (hashes[0] == hashes[1]) if hashes else None}


def fit_job(args):
    npz, method, seed, t_min = args
    d = np.load(npz)
    feats = [k for k in d.files if k not in ("param_idx", "episode", "t", "e")]
    rows = []
    for f in feats:
        r = probe_feature(d[f], d["e"], d["param_idx"], d["t"], t_min=t_min)
        rows.append({"feature": f, "method": method, "seed": seed, **r})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs/screen_hopper")
    ap.add_argument("--methods", nargs="+", default=["history_mlp", "rma"])
    ap.add_argument("--label", default=None, help="feature prefix for the history_mlp-type method (default hmlp)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--max-params", type=int, default=None, help="use only the first K parameter sets (smoke)")
    ap.add_argument("--episodes", type=int, default=2, help="episodes per parameter set (as in evaluate.py)")
    ap.add_argument("--eval-seed", type=int, default=20260923)
    ap.add_argument("--t-min", type=int, default=50)
    ap.add_argument("--no-controls", action="store_true", help="skip random_enc / raw_history")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stage", choices=["collect", "fit", "all"], default="all")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "analysis" / "probe"
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pset = load_param_set(root / "eval_params.json")
    n_params = min(args.max_params or len(pset["params"]), len(pset["params"]))
    env_id = pset["env_id"]
    e_names = [f"gain_{n}" for n in actuator_names(gym.make(env_id).unwrapped.model)] + ["mass", "friction"]
    labels = {m: (args.label if (args.label and m != "rma") else DEFAULT_LABELS.get(m, m)) for m in args.methods}
    jobs = [(m, s) for m in args.methods for s in seeds_of(root, m, args.seeds)]

    if args.stage in ("collect", "all"):
        cjobs = [(str(root), m, s, labels[m], n_params, args.episodes, args.eval_seed, not args.no_controls,
                  str(feat_dir)) for m, s in jobs]
        with Pool(args.workers) as pool:
            checks = pool.map(collect_job, cjobs, chunksize=1)
        pd.DataFrame(checks).to_csv(out / "collect_checks.csv", index=False)
        (out / "collect_settings.json").write_text(json.dumps(
            {"root": str(root), "n_params": n_params, "episodes": args.episodes, "eval_seed": args.eval_seed,
             "methods": args.methods, "labels": labels, "controls": not args.no_controls}, indent=2))
        print(pd.DataFrame(checks).to_string(index=False))
    if args.stage == "collect":
        return

    fjobs = [(str(feat_dir / f"{m}_seed{s}.npz"), m, s, args.t_min) for m, s in jobs
             if (feat_dir / f"{m}_seed{s}.npz").exists()]
    with Pool(args.workers) as pool:
        results = [r for rows in pool.map(fit_job, fjobs, chunksize=1) for r in rows]
    summarize(results, e_names, out, args, n_params, labels)


def summarize(results, e_names, out: Path, args, n_params: int, labels: dict):
    d = len(e_names)
    per_seed = pd.DataFrame([{
        "feature": r["feature"], "method": r["method"], "seed": r["seed"],
        **{f"r2_{n}": float(r["r2"][k]) for k, n in enumerate(e_names[:d])},
        "r2_mean": r["r2_mean"], "mse_mean": r["mse_mean"], "n_samples": r["n_samples"],
        "n_param_sets": r["n_param_sets"], "alphas": " ".join(f"{a:g}" for a in r["alphas"]),
    } for r in results])
    per_seed.to_csv(out / "probe_per_seed.csv", index=False)
    bins = pd.DataFrame([{"feature": r["feature"], "seed": r["seed"], "bin": b, "r2_mean": v["r2_mean"],
                          "mse_mean": v["mse_mean"], "n_samples": v["n_samples"],
                          **{f"r2_{n}": float(v["r2"][k]) for k, n in enumerate(e_names)}}
                         for r in results for b, v in r["bins"].items()])
    bins.to_csv(out / "probe_bins_per_seed.csv", index=False)

    feats = list(dict.fromkeys(per_seed["feature"]))
    cols = [f"r2_{n}" for n in e_names] + ["r2_mean", "mse_mean"]
    agg_rows = []
    for f in feats:
        s = per_seed[per_seed.feature == f]
        row = {"feature": f, "n_seeds": len(s), "samples_total": int(s.n_samples.sum()),
               "samples_per_seed_min": int(s.n_samples.min()), "param_sets_min": int(s.n_param_sets.min())}
        for c in cols:
            m, lo, hi = one_sample_t(s[c].to_numpy())
            row[c] = m
            row[f"{c}_lo"], row[f"{c}_hi"] = lo, hi
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(out / "probe_summary.csv", index=False)

    hist_label = next((lab for m, lab in labels.items() if m != "rma"), "hmlp")
    ha = f"{hist_label}_actor"
    comps = []

    def paired(a, b):
        A = per_seed[per_seed.feature == a].set_index("seed")["r2_mean"]
        B = per_seed[per_seed.feature == b].set_index("seed")["r2_mean"]
        common = A.index.intersection(B.index)
        if len(common) == 0:
            return None
        m, lo, hi = one_sample_t((A[common] - B[common]).to_numpy())
        return {"comparison": f"{a} - {b}", "test": "paired t (same seeds)", "diff": m, "lo": lo, "hi": hi,
                "n": len(common)}

    def welch(a, b):
        A = per_seed[per_seed.feature == a]["r2_mean"].to_numpy()
        B = per_seed[per_seed.feature == b]["r2_mean"].to_numpy()
        if len(A) == 0 or len(B) == 0:
            return None
        r = seed_level_diff(A, B, reps=2000)
        return {"comparison": f"{a} - {b}", "test": "Welch t (different models)", "diff": r["diff"],
                "lo": r["t_lo"], "hi": r["t_hi"], "n": f"{len(A)} vs {len(B)}"}

    for c in [paired(ha, "random_enc"), welch("rma_zhat", ha), paired("raw_history", ha),
              welch("rma_raw_history", "raw_history")]:
        if c:
            comps.append(c)
    comp = pd.DataFrame(comps)
    comp.to_csv(out / "probe_comparisons.csv", index=False)

    bin_agg = (bins.groupby(["feature", "bin"])
               .agg(n_seeds=("seed", "size"), r2_mean=("r2_mean", "mean"), mse_mean=("mse_mean", "mean"),
                    samples_total=("n_samples", "sum")).reset_index()) if len(bins) else pd.DataFrame()

    def fmt(df, f=".3f"):
        try:
            return df.to_markdown(index=False, floatfmt=f)
        except ImportError:
            return df.to_string(index=False)

    show = agg[["feature", "n_seeds", "samples_total", "samples_per_seed_min", "param_sets_min"]
               + [c for c in cols]].copy()
    ci = agg[["feature"] + [c for x in ("r2_mean", "mse_mean") for c in (x, f"{x}_lo", f"{x}_hi")]]
    lines = [
        "# Linear probes for dynamics parameters (auto-generated)", "",
        f"- root: `{args.root}`; parameter sets: {n_params}; episodes per set: {args.episodes} (same episode seeds as "
        f"the official evaluation); samples with t >= {args.t_min}; e has {len(e_names)} dims: {', '.join(e_names)}.",
        "- probe: ridge on standardized features (training-set statistics); penalty chosen by an inner group-CV "
        "over training parameter sets; outer 5-fold CV over parameter sets "
        f"({n_params // 5}-{-(-n_params // 5)} of {n_params} sets held out per fold), out-of-fold "
        "R^2 per dimension (normalized e units). One probe per seed; seeds are then aggregated. "
        "`r2_mean` averages the " + str(len(e_names)) + " parameter dimensions.",
        "- R^2 is across parameter sets (e is constant within an episode); longer episodes contribute more samples.",
        "",
        "## R^2 by feature and parameter (mean over seeds)", "", fmt(show), "",
        "## Mean R^2 and MSE with t 95% intervals over seeds", "", fmt(ci), "",
        "## Comparisons (mean R^2 over dimensions)", "",
        "- `hmlp_actor - random_enc` (paired): did training make the encoder extract more parameter information "
        "than a random encoder of the same architecture?",
        "- `rma_zhat - hmlp_actor` (Welch): RMA's supervised z_hat vs the RL-trained encoder (different models "
        "and different visited states).",
        "- `raw_history - hmlp_actor` (paired): how much linearly readable information is in the history window "
        "itself, relative to what the encoder kept.",
        "- `rma_raw_history - raw_history` (Welch): the same raw window, but on RMA's own rollouts vs "
        "History-MLP's rollouts -- are the states RMA visits easier to decode e from?", "",
        fmt(comp) if len(comp) else "(features missing)", "",
        "## By time within episode (same probes; scored per bin)", "",
        fmt(bin_agg) if len(bin_agg) else "(no bins)", "",
        "Sample counts: see `samples_total` / `samples_per_seed_min` above and per seed in `probe_per_seed.csv`. "
        "Hopper episodes often end early, so later bins contain fewer samples and fewer parameter sets.",
    ]
    (out / "probe_summary.md").write_text("\n".join(lines) + "\n")

    # figure: R^2 per parameter dimension (+ mean), one bar group per feature, error bars = t 95% CI
    dims = e_names + ["mean"]
    fig, ax = plt.subplots(figsize=(1.6 * len(dims) + 2, 4))
    w = 0.8 / max(1, len(feats))
    for i, f in enumerate(feats):
        r = agg[agg.feature == f].iloc[0]
        vals = [r[f"r2_{n}"] for n in e_names] + [r["r2_mean"]]
        lo = [r[f"r2_{n}_lo"] for n in e_names] + [r["r2_mean_lo"]]
        hi = [r[f"r2_{n}_hi"] for n in e_names] + [r["r2_mean_hi"]]
        err = np.array([np.subtract(vals, lo), np.subtract(hi, vals)])
        err = np.where(np.isfinite(err), err, 0.0)
        ax.bar(np.arange(len(dims)) + (i - (len(feats) - 1) / 2) * w, vals, w, yerr=err, capsize=2,
               label=f, color=f"C{i}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(dims)), dims, rotation=20, fontsize=8)
    ax.set_ylabel("held-out R^2 (group CV)")
    ax.set_title("Linear decodability of e (t >= %d); error bars: t 95%% CI over seeds" % args.t_min, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "probe_r2.png", dpi=130)
    plt.close(fig)
    print("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
