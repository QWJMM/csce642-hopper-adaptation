"""Confirmatory actuator-drop test of static-trained vs drop-trained DR and Oracle (evaluation only).

Drops fixed in advance from the headroom screen (screen_motor_drop_headroom.py): foot gain 1.0 -> 0.3
and thigh gain 1.0 -> 0.0, at action index 150, nominal initial dynamics. Reset seeds are new
(CONFIRM_RESET_SEED), disjoint from the screen. Policies, 10 training seeds each:
- `static`: the wide-range DR / Oracle (runs/headroom_2m/wide_gain_mass/<method>);
- `drop`: trained with random single-actuator drops (train_hopper_actuator_drop.py).
Each drop rollout has a matched no-drop control; the Oracle additionally runs a `frozen` branch whose
e stays at its pre-drop value. Window: 200 actions from the drop, all resets, reward 0 after a fall.

Training seeds k of the two recipes share the configuration and seed; as in the earlier motor-drop
comparison, recipe differences are paired over training seeds.

    .venv/Scripts/python.exe scripts/report/evaluate_actuator_drop.py --repo . --out results_motor_drop/actuator_drop
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_oracle_motor_drop import paired
from screen_motor_drop_headroom import run_job

DROPS = [("foot_joint", 0.3), ("thigh_joint", 0.0)]
CONFIRM_RESET_SEED = 1_690_000
RESETS = 10
SEEDS = range(1, 11)


def summarize(raw):
    raw = raw.assign(drop_effect=raw.drop_return - raw.control_return,
                     info_gain=raw.drop_return - raw.frozen_return,
                     info_survival=raw.drop_survival - raw.frozen_survival)
    seed_means = raw.groupby(["actuator", "multiplier", "method", "recipe", "seed"]).mean(numeric_only=True)
    rows = []

    def add(actuator, multiplier, label, values):
        n, mean, lo, hi = paired(values)
        rows.append(dict(actuator=actuator, multiplier=multiplier, quantity=label, n=n, mean=mean, ci_low=lo, ci_high=hi))

    for (actuator, multiplier), data in seed_means.groupby(level=["actuator", "multiplier"]):
        for method in ("dr", "oracle"):
            for recipe in ("static", "drop"):
                m = data.xs((method, recipe), level=["method", "recipe"])
                for metric in ("control_return", "drop_return", "drop_effect", "drop_survival", "control_survival"):
                    add(actuator, multiplier, f"{method} {recipe}: {metric}", m[metric])
                if method == "oracle":
                    add(actuator, multiplier, f"oracle {recipe}: true minus frozen return", m.info_gain)
                    add(actuator, multiplier, f"oracle {recipe}: true minus frozen survival", m.info_survival)
            s = data.xs((method, "static"), level=["method", "recipe"])
            d = data.xs((method, "drop"), level=["method", "recipe"])
            for metric in ("drop_return", "drop_effect", "drop_survival", "control_return"):
                add(actuator, multiplier, f"{method} drop-trained minus static: {metric}", d[metric] - s[metric])
            if method == "oracle":
                add(actuator, multiplier, "oracle (true minus frozen) drop-trained minus static", d.info_gain - s.info_gain)
    return seed_means, pd.DataFrame(rows)


def static_summary(static_root, trained_root):
    """Static wide-range return (50 parameter sets x 2 episodes) of drop-trained vs static policies."""
    rows = []
    for method in ("dr", "oracle"):
        static = np.array([pd.read_csv(static_root / method / f"seed_{s}" / "eval_train_range.csv")["return"].mean()
                           for s in SEEDS])
        trained = np.array([pd.read_csv(trained_root / method / f"seed_{s}" / "static.csv")["return"].mean()
                            for s in SEEDS])
        n, mean, lo, hi = paired(trained - static)
        rows.append(dict(method=method, n=n, static=static.mean(), drop_trained=trained.mean(),
                         difference=mean, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trained", type=Path, default=Path("runs/actuator_drop_training"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--static-only", action="store_true", help="only write static_summary.csv")
    args = parser.parse_args()
    roots = {"static": args.repo / "runs/headroom_2m/wide_gain_mass", "drop": args.repo / args.trained}
    args.out.mkdir(parents=True, exist_ok=True)
    static = static_summary(roots["static"], roots["drop"])
    static.to_csv(args.out / "static_summary.csv", index=False)
    print(static.round(2).to_string(index=False))
    if args.static_only:
        return
    resets = [CONFIRM_RESET_SEED + i for i in range(RESETS)]
    jobs, labels = [], []
    for recipe, root in roots.items():
        for method in ("dr", "oracle"):
            for seed in SEEDS:
                jobs.append((method, seed, root / method / f"seed_{seed}" / "model.pt", DROPS, resets))
                labels.append(recipe)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for job, recipe, result in zip(jobs, labels, pool.map(run_job, jobs)):
            rows += [dict(r, recipe=recipe) for r in result]
            print(f"done {recipe} {job[0]} seed {job[1]}", flush=True)
    raw = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "episodes.csv", index=False)
    seed_means, summary = summarize(raw)
    seed_means.to_csv(args.out / "seed_means.csv")
    summary.to_csv(args.out / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
