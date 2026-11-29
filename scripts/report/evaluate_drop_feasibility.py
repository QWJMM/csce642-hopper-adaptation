"""Can the policies hop at the post-drop dynamics at all? (evaluation only)

For every drop of the headroom screen (actuator x multiplier, nominal initial dynamics), the gain of
that actuator is set to the post-drop value from the first step of the episode (no mid-episode
change). Episodes last T0 + WINDOW = 350 actions, the length of a drop rollout. Policies: static and
drop-trained DR and Oracle, 10 training seeds each, 5 resets per seed on reset seeds of their own.
A drop whose post-drop dynamics no policy can hop in from the start cannot be recovered from either.

    .venv/Scripts/python.exe scripts/report/evaluate_drop_feasibility.py --repo . --out results_motor_drop/drop_feasibility
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from gymnasium.wrappers import TimeLimit
import numpy as np
import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from evaluate_hopper_motor_drop import T0, WINDOW
from evaluate_oracle_motor_drop import paired, rollout
from screen_motor_drop_headroom import ACTUATORS, MULTIPLIERS

FEASIBILITY_RESET_SEED = 1_790_000
RESETS = 5
SEEDS = range(1, 11)
CONDITIONS = [("none", 1.0)] + list(product(ACTUATORS, MULTIPLIERS))


def run_job(job):
    method, recipe, seed, checkpoint = job
    torch.set_num_threads(1)
    agent, norm, meta = load_checkpoint(checkpoint)
    assert meta["method"] == method
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    with make_env(meta["env_id"], method, cfg, mode="nominal") as probe:
        joints = actuator_names(probe.unwrapped.model)
        n_e = probe.get_wrapper_attr("param_dim")
    rows = []
    for actuator, multiplier in CONDITIONS:
        gains = np.ones(len(joints))
        if actuator != "none":
            gains[joints.index(actuator)] = multiplier
        with torch.inference_mode(), TimeLimit(make_env(meta["env_id"], method, cfg, mode="fixed",
                                                        fixed_params=DynParams(gains)), T0 + WINDOW) as env:
            for i in range(RESETS):
                rewards, terminated, _ = rollout(env, agent, norm, FEASIBILITY_RESET_SEED + i, n_e)
                rows.append(dict(method=method, recipe=recipe, seed=seed, actuator=actuator, multiplier=multiplier,
                                 reset_seed=FEASIBILITY_RESET_SEED + i, episode_return=rewards.sum(),
                                 window_return=rewards[T0:].sum(), length=len(rewards),
                                 survived=int(len(rewards) == T0 + WINDOW and not terminated)))
    return rows


def summarize(raw):
    seed_means = raw.groupby(["actuator", "multiplier", "method", "recipe", "seed"])[
        ["episode_return", "window_return", "length", "survived"]].mean()
    rows = []
    for (actuator, multiplier, method, recipe), data in seed_means.groupby(level=["actuator", "multiplier", "method",
                                                                                   "recipe"]):
        row = dict(actuator=actuator, multiplier=multiplier, method=method, recipe=recipe)
        for metric in ("episode_return", "window_return", "survived"):
            _, row[metric], row[f"{metric}_lo"], row[f"{metric}_hi"] = paired(data[metric])
        row["length"] = data["length"].mean()
        row["any_survived"] = int(raw[(raw.actuator == actuator) & (raw.multiplier == multiplier)
                                      & (raw.method == method) & (raw.recipe == recipe)].survived.max())
        rows.append(row)
    return seed_means, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trained", type=Path, default=Path("runs/actuator_drop_training"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    roots = {"static": args.repo / "runs/headroom_2m/wide_gain_mass", "drop": args.repo / args.trained}
    jobs = [(m, r, s, roots[r] / m / f"seed_{s}" / "model.pt") for r in roots for m in ("dr", "oracle") for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run_job, jobs):
            rows += result
    raw = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "episodes.csv", index=False)
    seed_means, summary = summarize(raw)
    seed_means.to_csv(args.out / "seed_means.csv")
    summary.to_csv(args.out / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(summary[["actuator", "multiplier", "method", "recipe", "episode_return", "window_return", "survived",
                       "length", "any_survived"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
