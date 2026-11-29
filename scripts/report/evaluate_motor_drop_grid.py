"""Evaluate matched DR checkpoints on a fixed motor-drop stress grid."""

import argparse
from itertools import product
from pathlib import Path

from gymnasium.wrappers import TimeLimit
import numpy as np
import pandas as pd
from scipy.stats import t
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from dr_adapt.eval.phase3 import paired_change_effect, run_episode_steps


T0 = 150
WINDOW = 200
RESET_SEEDS = range(1_378_000, 1_378_005)
GRID = tuple(product((0.65, 1.35), (0.65, 1.35), (0.65, 1.20)))
MULTIPLIER = 0.30
METRICS = ["reached", "drop_return", "control_return", "drop_survival",
           "control_survival", "return_effect", "survival_effect"]


def evaluate(checkpoint, seed, method, *, policy=None, grid=GRID,
             reset_seeds=RESET_SEEDS, change_step=T0, multiplier=MULTIPLIER):
    agent, norm, meta = load_checkpoint(checkpoint) if policy is None else policy
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    env_args = (meta["env_id"], "dr", cfg)
    with make_env(*env_args, mode="nominal") as probe:
        joints = actuator_names(probe.unwrapped.model)
    leg = joints.index("leg_joint")
    for mass, friction, gain in grid:
        gains = np.ones(len(joints))
        gains[leg] = gain
        params = DynParams(gains, mass, friction)
        opts = dict(mode="fixed", fixed_params=params)
        with (
            TimeLimit(make_env(*env_args, **opts), change_step + WINDOW) as control,
            TimeLimit(make_env(*env_args, **opts, change_at_step=change_step,
                               change_actuator=leg, change_value=gain * multiplier),
                      change_step + WINDOW) as changed,
        ):
            for reset_seed in reset_seeds:
                r, term, _ = run_episode_steps(changed, agent, norm, reset_seed)
                c, term_c, _ = run_episode_steps(control, agent, norm, reset_seed)
                assert min(len(r), change_step) == min(len(c), change_step)
                paired_change_effect(r, term, c, term_c, change_step, WINDOW)
                reached = int(len(r) > change_step)
                assert reached == int(len(c) > change_step)
                drop_return, control_return = r[change_step:].sum(), c[change_step:].sum()
                drop_survival = int(len(r) == change_step + WINDOW and not term)
                control_survival = int(len(c) == change_step + WINDOW and not term_c)
                yield dict(seed=seed, method=method, mass=mass, friction=friction, gain=gain,
                           reset_seed=reset_seed, reached=reached, drop_return=drop_return,
                           control_return=control_return, drop_survival=drop_survival,
                           control_survival=control_survival, return_effect=drop_return-control_return,
                           survival_effect=drop_survival-control_survival)


def summarize(raw, groups):
    seed_means = raw.groupby([*groups, "seed", "method"])[METRICS].mean()
    pairs = seed_means.xs("motor_drop", level="method") - seed_means.xs("baseline", level="method")
    if groups:
        return pairs.groupby(level=groups).mean()
    rows = []
    for metric in METRICS:
        diff = pairs[metric]
        n = len(diff)
        mean = diff.mean()
        half = t.ppf(0.975, n - 1) * diff.std() / np.sqrt(n)
        rows.append(dict(metric=metric, n_seeds=n, baseline=seed_means.xs(
            "baseline", level="method")[metric].mean(), motor_drop=seed_means.xs(
            "motor_drop", level="method")[metric].mean(), difference=mean,
            ci95_low=mean-half, ci95_high=mean+half))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least two distinct training seeds")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    baseline = args.repo / "runs/headroom_2m/wide_gain_mass/dr"
    rows = []
    with torch.inference_mode():
        for index, seed in enumerate(args.seeds, start=1):
            for method, root in (("baseline", baseline), ("motor_drop", args.trained)):
                rows.extend(evaluate(root / f"seed_{seed}" / "model.pt", seed, method))
            print(f"Completed seed pair {index}/{len(args.seeds)} (seed {seed})", flush=True)
    raw = pd.DataFrame(rows)
    assert len(raw) == 2 * len(args.seeds) * len(GRID) * len(RESET_SEEDS)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "episodes.csv", index=False)
    raw.groupby(["seed", "method"])[METRICS].mean().to_csv(args.out / "seed_means.csv")
    conditions = summarize(raw, ["mass", "friction", "gain"])
    conditions.to_csv(args.out / "condition_differences.csv")
    summary = summarize(raw, [])
    summary.to_csv(args.out / "paired_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(conditions[["drop_return", "return_effect", "drop_survival"]].round(3))


if __name__ == "__main__":
    main()
