"""Evaluate existing wide-range Hopper policies under a leg-motor gain drop."""

import argparse
from pathlib import Path

from gymnasium.wrappers import TimeLimit
import numpy as np
import pandas as pd
from scipy.stats import sem, t
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from dr_adapt.eval.phase3 import change_conditions, paired_change_effect, run_episode_steps


T0 = 150
WINDOW = 200
EPISODES = 10
RESET_SEED = 1_277_000


def evaluate(root):
    for training_seed in range(1, 11):
        for method in ("dr", "rma"):
            path = root / method / f"seed_{training_seed}" / "model.pt"
            agent, norm, meta = load_checkpoint(path)
            cfg = RandomizationConfig.from_dict(meta["randomization"])
            common = dict(mode="fixed", history_len=int(meta.get("history_len", 50)))
            probe = make_env(meta["env_id"], method, cfg, **{k: v for k, v in common.items() if k != "mode"})
            try:
                joints = actuator_names(probe.unwrapped.model)
            finally:
                probe.close()
            _, nominal, change = next(row for row in change_conditions(joints, T0, 0.3)
                                      if row[0].startswith("leg_joint->"))
            for variant, source in (("DR", None),) if method == "dr" else (("RMA online", "hat"), ("RMA fixed", "const")):
                if source is not None:
                    agent.z_source = source
                env = TimeLimit(make_env(meta["env_id"], method, cfg, fixed_params=nominal, **common, **change), T0 + WINDOW)
                control = TimeLimit(make_env(meta["env_id"], method, cfg, fixed_params=nominal, **common), T0 + WINDOW)
                try:
                    for ep in range(EPISODES):
                        seed = RESET_SEED + ep
                        r, term, _ = run_episode_steps(env, agent, norm, seed)
                        c, term_c, _ = run_episode_steps(control, agent, norm, seed)
                        if min(len(r), T0) != min(len(c), T0):
                            raise ValueError("Change and control disagree on pre-change episode length")
                        paired_change_effect(r, term, c, term_c, T0, WINDOW)
                        # An episode that ends before the window accrues zero post-change reward.
                        yield dict(method=variant, training_seed=training_seed, reset_seed=seed,
                                   reached=int(len(r) > T0), control_reached=int(len(c) > T0),
                                   changed_return=r[T0:].sum(), control_return=c[T0:].sum(),
                                   changed_survival=int(len(r) == T0 + WINDOW and not term),
                                   control_survival=int(len(c) == T0 + WINDOW and not term_c))
                finally:
                    env.close()
                    control.close()
        print(f"Completed training seed {training_seed}/10", flush=True)


def interval(values):
    mean = values.mean()
    half = t.ppf(0.975, len(values) - 1) * sem(values)
    return mean, mean - half, mean + half


def summarize(raw):
    by_seed = raw.groupby(["method", "training_seed"])[[
        "reached", "control_reached", "changed_return", "control_return", "changed_survival", "control_survival"
    ]].mean()
    by_seed["return_effect"] = by_seed.changed_return - by_seed.control_return
    by_seed["survival_effect"] = by_seed.changed_survival - by_seed.control_survival
    summary = []
    for method, data in by_seed.groupby(level="method"):
        for metric in data:
            summary.append((method, metric, *interval(data[metric])))
    online, fixed = by_seed.loc["RMA online"], by_seed.loc["RMA fixed"]
    for metric in ("changed_return", "changed_survival", "return_effect", "survival_effect"):
        summary.append(("RMA online minus fixed", metric, *interval(online[metric] - fixed[metric])))
    return by_seed, pd.DataFrame(summary, columns=["method", "metric", "mean", "ci_low", "ci_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.repo / "runs" / "headroom_2m" / "wide_gain_mass"
    with torch.inference_mode():
        raw = pd.DataFrame(evaluate(root))
    if len(raw) != 3 * 10 * EPISODES:
        raise ValueError("Incomplete evaluation")
    by_seed, summary = summarize(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "abrupt_change_episodes.csv", index=False)
    by_seed.to_csv(args.out / "abrupt_change_seeds.csv")
    summary.to_csv(args.out / "abrupt_change_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
