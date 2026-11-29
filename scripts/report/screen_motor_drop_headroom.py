"""Screen mid-episode actuator drops for headroom (evaluation only, no training).

For each drop (actuator x multiplier, at action index 150, nominal initial dynamics) and each
training seed, run the wide-range DR and Oracle checkpoints on matched resets:
- DR: drop and matched no-drop control -> how much the drop costs a memoryless policy;
- Oracle: drop with the true e after the drop (`true`), drop with e frozen at its pre-drop value
  (`frozen`), and the no-drop control -> whether immediate, exact information about the drop helps.
Window: the 200 actions from the drop; all resets included, reward after termination counts as 0.

The screen uses its own reset seeds (SCREEN_RESET_SEED). A drop selected here must be confirmed on
fresh reset seeds (--reset-seed / --resets) before it is reported as a result.

    .venv/Scripts/python.exe scripts/report/screen_motor_drop_headroom.py --repo . --out results_motor_drop/drop_screen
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
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from evaluate_oracle_motor_drop import paired, rollout, window
from evaluate_hopper_motor_drop import T0, WINDOW

ACTUATORS = ("thigh_joint", "leg_joint", "foot_joint")
MULTIPLIERS = (0.3, 0.1, 0.0)
SCREEN_RESET_SEED = 1_590_000
SEEDS = range(1, 11)


def run_job(job):
    method, seed, checkpoint, drops, reset_seeds = job
    torch.set_num_threads(1)
    agent, norm, meta = load_checkpoint(checkpoint)
    assert meta["method"] == method
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    with make_env(meta["env_id"], method, cfg, mode="nominal") as probe:
        joints = actuator_names(probe.unwrapped.model)
        n_e = probe.get_wrapper_attr("param_dim")
    rows = []
    with torch.inference_mode(), TimeLimit(make_env(meta["env_id"], method, cfg, mode="nominal"),
                                           T0 + WINDOW) as control:
        controls = {r: rollout(control, agent, norm, r, n_e) for r in reset_seeds}
        for actuator, multiplier in drops:
            with TimeLimit(make_env(meta["env_id"], method, cfg, mode="nominal", change_at_step=T0,
                                    change_actuator=joints.index(actuator), change_value=multiplier),
                           T0 + WINDOW) as changed:
                for r in reset_seeds:
                    r_c, term_c, _ = controls[r]
                    branches = {"drop": rollout(changed, agent, norm, r, n_e)}
                    if method == "oracle":
                        branches["frozen"] = rollout(changed, agent, norm, r, n_e, freeze_at=T0)
                    n = min(T0, len(r_c), *(len(b[0]) for b in branches.values()))
                    if not all(np.array_equal(b[0][:n], r_c[:n]) for b in branches.values()):
                        raise AssertionError("branches differ before the drop")
                    row = dict(method=method, seed=seed, actuator=actuator, multiplier=multiplier, reset_seed=r,
                               reached=int(len(r_c) > T0))
                    row["control_return"], row["control_survival"] = window(r_c, term_c)
                    for name, (rew, term, _) in branches.items():
                        row[f"{name}_return"], row[f"{name}_survival"] = window(rew, term)
                    rows.append(row)
    return rows


def summarize(raw):
    raw = raw.assign(drop_effect=raw.drop_return - raw.control_return,
                     survival_effect=raw.drop_survival - raw.control_survival,
                     info_gain=raw.drop_return - raw.frozen_return,
                     info_survival=raw.drop_survival - raw.frozen_survival)
    seed_means = raw.groupby(["actuator", "multiplier", "method", "seed"]).mean(numeric_only=True)
    rows = []
    for (actuator, multiplier), data in seed_means.groupby(level=["actuator", "multiplier"]):
        row = dict(actuator=actuator, multiplier=multiplier)
        for method in ("dr", "oracle"):
            m = data.xs(method, level="method")
            row[f"{method}_reached"] = m.reached.mean()
            row[f"{method}_control_return"] = m.control_return.mean()
            row[f"{method}_drop_return"] = m.drop_return.mean()
            for metric in ("drop_effect", "survival_effect") + (("info_gain", "info_survival") if method == "oracle" else ()):
                _, mean, lo, hi = paired(m[metric])
                row[f"{method}_{metric}"], row[f"{method}_{metric}_lo"], row[f"{method}_{metric}_hi"] = mean, lo, hi
        rows.append(row)
    return seed_means, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reset-seed", type=int, default=SCREEN_RESET_SEED)
    parser.add_argument("--resets", type=int, default=5)
    parser.add_argument("--actuators", nargs="+", default=list(ACTUATORS))
    parser.add_argument("--multipliers", type=float, nargs="+", default=list(MULTIPLIERS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.repo / "runs/headroom_2m/wide_gain_mass"
    drops = list(product(args.actuators, args.multipliers))
    resets = [args.reset_seed + i for i in range(args.resets)]
    jobs = [(m, s, root / m / f"seed_{s}" / "model.pt", drops, resets) for m in ("dr", "oracle") for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for job, result in zip(jobs, pool.map(run_job, jobs)):
            rows += result
            print(f"done {job[0]} seed {job[1]}", flush=True)
    raw = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "episodes.csv", index=False)
    seed_means, summary = summarize(raw)
    seed_means.to_csv(args.out / "seed_means.csv")
    summary.to_csv(args.out / "summary.csv", index=False)
    cols = ["actuator", "multiplier", "dr_control_return", "dr_drop_effect", "dr_drop_effect_lo", "dr_drop_effect_hi",
            "dr_survival_effect", "oracle_drop_effect", "oracle_info_gain", "oracle_info_gain_lo",
            "oracle_info_gain_hi", "oracle_info_survival"]
    with pd.option_context("display.width", 250):
        print(summary[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
