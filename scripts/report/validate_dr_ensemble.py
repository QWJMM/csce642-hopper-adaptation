"""Evaluate a fixed DR action ensemble on fresh motor-drop conditions."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from evaluate_dr_ensemble import Ensemble, identity_norm
from evaluate_motor_drop_grid import evaluate


# Mass, friction, initial leg gain, change step, remaining gain fraction.
CASES = [
    (0.75, 0.80, 0.85, 165, 0.35),
    (0.75, 1.20, 1.10, 180, 0.25),
    (1.25, 0.80, 1.10, 165, 0.25),
    (1.25, 1.20, 0.85, 180, 0.35),
]
RESET_SEEDS = range(1_489_000, 1_489_004)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["baseline", "motor_drop"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = (args.repo / "runs/headroom_2m/wide_gain_mass/dr"
            if args.method == "baseline" else args.trained)
    rows = []
    with torch.inference_mode():
        members = [load_checkpoint(root / f"seed_{seed}" / "model.pt") for seed in range(1, 11)]
        policies = [(str(seed), member) for seed, member in enumerate(members, 1)]
        policies.append(("ensemble", (Ensemble(members), identity_norm, members[0][2])))
        for seed, policy in policies:
            for case, (mass, friction, gain, step, multiplier) in enumerate(CASES, 1):
                episodes = evaluate(None, seed, args.method, policy=policy,
                                    grid=[(mass, friction, gain)], reset_seeds=RESET_SEEDS,
                                    change_step=step, multiplier=multiplier)
                rows.extend(dict(row, case=case, change_step=step, multiplier=multiplier)
                            for row in episodes)
            print(f"{args.method}: finished {seed}", flush=True)
    raw = pd.DataFrame(rows)
    if len(raw) != len(policies) * len(CASES) * len(RESET_SEEDS):
        raise ValueError("Incomplete validation")
    raw["policy"] = raw.seed.where(raw.seed.eq("ensemble"), "individual")
    metrics = ["reached", "drop_return", "control_return", "drop_survival", "return_effect"]
    grouped = raw.groupby("policy")
    summary = grouped[metrics].mean()
    summary["drop_return_p10"] = grouped.drop_return.quantile(0.1)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / f"{args.method}_episodes.csv", index=False)
    summary.to_csv(args.out / f"{args.method}_summary.csv")
    raw.groupby(["case", "policy"])[metrics].mean().to_csv(args.out / f"{args.method}_by_case.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
