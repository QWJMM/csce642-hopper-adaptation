"""Headroom screen: does widening the training ranges open a gap between Oracle and DR? (evaluation only)

    .venv/Scripts/python.exe scripts/headroom_summary.py --root runs/headroom

Reads <root>/<setting>/eval_params.json and <root>/<setting>/{dr,oracle}/seed_*/eval_train_range.csv for
every setting (default: narrow, wide_gain, wide_gain_mass) and writes <root>/headroom_summary.{md,csv}.

Per setting, on that setting's OWN 50 evaluation parameter sets (drawn from its training ranges):
    DR and Oracle mean return, fall rate and return per step (seed-level mean, t 95% interval over seeds);
    Oracle - DR (Welch t 95% interval over seeds) and the relative difference (Oracle - DR) / DR
    (point value only, ratio of the two seed-level means).
Regions (only for settings whose ranges differ from the defaults): parameter sets whose every entry lies inside
the DEFAULT training ranges vs. the others; each seed is averaged over the sets of the region first.
Reports numbers only; no decision rule is applied.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml

from dr_adapt.config import default_config
from dr_adapt.eval.diagnostics import one_sample_t, per_param_survival
from dr_adapt.eval.plots import seed_level_diff

SETTINGS = ["narrow", "wide_gain", "wide_gain_mass"]
METHODS = ["dr", "oracle"]
METRICS = ["return", "fall", "return_per_step"]


def inside_ranges(p: dict, ranges: dict) -> bool:
    """True if every dynamics parameter of the parameter set `p` lies inside `ranges` (bounds inclusive)."""
    g_lo, g_hi = ranges["gain_range"]
    m_lo, m_hi = ranges["mass_range"]
    f_lo, f_hi = ranges["friction_range"]
    return (all(g_lo <= g <= g_hi for g in p["gains"]) and m_lo <= p["mass_scale"] <= m_hi
            and f_lo <= p["friction_scale"] <= f_hi)


def region_masks(params: list[dict], default_ranges: dict) -> dict[str, np.ndarray]:
    inside = np.array([inside_ranges(p, default_ranges) for p in params])
    return {"inside_default": inside, "outside_default": ~inside}


def seed_table(setting_dir: Path, method: str, max_steps: int, n_params: int) -> tuple[dict, list[dict]]:
    """{seed: per-parameter-set DataFrame (index param_idx)} and the training ranges of every seed's config."""
    per_seed, ranges = {}, []
    for sd in sorted((setting_dir / method).glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
        f = sd / "eval_train_range.csv"
        if not f.exists():
            continue
        s = per_param_survival(pd.read_csv(f), max_steps)
        if len(s) != n_params:
            raise SystemExit(f"{f}: {len(s)} parameter sets evaluated, eval_params.json has {n_params}")
        per_seed[int(sd.name.split("_")[1])] = s
        cfg = yaml.safe_load((sd / "config.yaml").read_text(encoding="utf-8"))
        ranges.append({**cfg["randomization"], "_total_steps": cfg.get("run", {}).get("total_steps")})
    return per_seed, ranges


def compare(dr: dict, oracle: dict, mask: np.ndarray | None = None) -> list[dict]:
    """One row per metric: DR / Oracle seed-level means with t CIs, Welch Oracle - DR, relative difference."""
    rows = []
    for met in METRICS:
        def seed_values(d):
            return np.array([(s[met].to_numpy()[mask] if mask is not None else s[met].to_numpy()).mean()
                             for s in d.values()])
        vd, vo = seed_values(dr), seed_values(oracle)
        dm, dlo, dhi = one_sample_t(vd)
        om, olo, ohi = one_sample_t(vo)
        w = seed_level_diff(vo, vd, reps=2000)
        rows.append({"metric": met, "dr_mean": dm, "dr_lo": dlo, "dr_hi": dhi, "n_dr": len(vd),
                     "oracle_mean": om, "oracle_lo": olo, "oracle_hi": ohi, "n_oracle": len(vo),
                     "diff": w["diff"], "welch_lo": w["t_lo"], "welch_hi": w["t_hi"],
                     "rel_diff": w["diff"] / dm if dm != 0 else np.nan})
    return rows


def summarize(root: Path, settings=SETTINGS, default_ranges: dict | None = None) -> tuple[pd.DataFrame, dict]:
    default_ranges = default_ranges or default_config()["randomization"]
    rows, info = [], {}
    for name in settings:
        sdir = root / name
        pf = sdir / "eval_params.json"
        if not pf.exists():
            info[name] = {"missing": f"{pf} not found"}
            continue
        ps = json.loads(pf.read_text(encoding="utf-8"))
        params, ranges = ps["params"], ps["ranges"]
        max_steps = int(gym.make(ps["env_id"]).spec.max_episode_steps)
        data, steps = {}, set()
        for m in METHODS:
            data[m], cfg_ranges = seed_table(sdir, m, max_steps, len(params))
            bad = [r for r in cfg_ranges if {k: list(r[k]) for k in ranges} != ranges]
            steps.update(r["_total_steps"] for r in cfg_ranges)
            if bad:
                raise SystemExit(f"{sdir / m}: training ranges {bad[0]} differ from eval_params.json {ranges}")
        if not all(data[m] for m in METHODS):
            info[name] = {"missing": "no evaluated dr and/or oracle runs", "ranges": ranges}
            continue
        info[name] = {"ranges": ranges, "n_params": len(params), "total_steps": sorted(steps, key=str),
                      "seeds": {m: sorted(data[m]) for m in METHODS}}
        rows += [{"setting": name, "region": "all", "n_param_sets": len(params), **r}
                 for r in compare(data["dr"], data["oracle"])]
        if any(ranges[k] != list(default_ranges[k]) for k in ranges):
            for region, mask in region_masks(params, default_ranges).items():
                n = int(mask.sum())
                if n == 0:
                    rows.append({"setting": name, "region": region, "n_param_sets": 0})
                    continue
                rows += [{"setting": name, "region": region, "n_param_sets": n, **r}
                         for r in compare(data["dr"], data["oracle"], mask)]
    return pd.DataFrame(rows), info


def _ci(m, lo, hi, f) -> str:
    if not np.isfinite(m):
        return "n/a"
    return f.format(m) if not (np.isfinite(lo) and np.isfinite(hi)) else f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def md_table(df: pd.DataFrame) -> str:
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def write_markdown(df: pd.DataFrame, info: dict, default_ranges: dict, path: Path) -> None:
    fmt = {"return": "{:.1f}", "fall": "{:.3f}", "return_per_step": "{:.3f}"}
    lines = ["# Headroom screen: Oracle vs DR under wider training ranges", "",
             "Hopper-v5, DR and Oracle only. Each setting is evaluated on its OWN 50 parameter sets, drawn from its "
             "own training ranges (so the numbers of different settings are on different parameter sets). Cells: "
             "mean over seeds with a t 95% interval over seeds (each seed = mean over the parameter sets). Oracle − "
             "DR: Welch t 95% interval over seeds. Relative difference = (Oracle − DR) / DR, ratio of the seed-level "
             "means (point value only).", "",
             "Default training ranges (regions are defined against these): "
             + ", ".join(f"{k} = {list(v)}" for k, v in default_ranges.items()) + ".", ""]
    for name, inf in info.items():
        lines += [f"## {name}", ""]
        if "missing" in inf:
            lines += [f"Not available: {inf['missing']}.", ""]
            continue
        lines += ["Training / evaluation ranges: " + ", ".join(f"{k} = {v}" for k, v in inf["ranges"].items())
                  + f". Seeds: DR {inf['seeds']['dr']}, Oracle {inf['seeds']['oracle']}.", ""]
        d = df[df.setting == name]
        for region in dict.fromkeys(d.region):
            r = d[d.region == region]
            n = int(r.n_param_sets.iloc[0])
            title = {"all": "All parameter sets", "inside_default": "Parameter sets inside the default ranges",
                     "outside_default": "Parameter sets outside the default ranges"}[region]
            lines += [f"**{title}** ({n} of {inf['n_params']} parameter sets)", ""]
            if n == 0:
                lines += ["(no parameter sets in this region)", ""]
                continue
            t = pd.DataFrame({
                "Metric": r.metric,
                "DR": [_ci(a, b, c, fmt[m]) for m, a, b, c in zip(r.metric, r.dr_mean, r.dr_lo, r.dr_hi)],
                "Oracle": [_ci(a, b, c, fmt[m]) for m, a, b, c in zip(r.metric, r.oracle_mean, r.oracle_lo,
                                                                         r.oracle_hi)],
                "Oracle − DR [Welch 95%]": [_ci(a, b, c, fmt[m]) for m, a, b, c in
                                            zip(r.metric, r["diff"], r.welch_lo, r.welch_hi)],
                "(Oracle − DR) / DR": [f"{v:+.3f}" if np.isfinite(v) else "n/a" for v in r.rel_diff],
                "Seeds (DR / Oracle)": [f"{a} / {b}" for a, b in zip(r.n_dr, r.n_oracle)]})
            lines += [md_table(t), ""]
    ok = [v for v in info.values() if "missing" not in v]
    n_seeds = sorted({len(s) for v in ok for s in v["seeds"].values()})
    n_steps = sorted({t for v in ok for t in v["total_steps"]}, key=str)
    lines += ["---", "",
              f"Screening only: {'/'.join(map(str, n_seeds)) or 'n/a'} seeds per method and "
              f"{'/'.join(map(str, n_steps)) or 'n/a'} training steps (total_steps in config.yaml; the main "
              "experiment used 2M), so the intervals are wide (with 3 seeds a t interval has 2 degrees of freedom). "
              "No multiple-comparison correction. The relative difference has no interval and is unstable when DR's mean is small (for the "
              "fall rate it is a ratio of rates)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs/headroom")
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    args = ap.parse_args(argv)
    root = Path(args.root)
    default_ranges = default_config()["randomization"]
    df, info = summarize(root, args.settings, default_ranges)
    df.to_csv(root / "headroom_summary.csv", index=False)
    write_markdown(df, info, default_ranges, root / "headroom_summary.md")
    print(f"wrote {root / 'headroom_summary.md'} and {root / 'headroom_summary.csv'}")  # (console may not be UTF-8)
    return df, info


if __name__ == "__main__":
    main()
