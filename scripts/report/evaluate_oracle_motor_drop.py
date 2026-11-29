"""Oracle under a mid-episode leg-motor drop: true parameters after the drop vs parameters frozen at
their pre-drop value, within the same Oracle checkpoints.

The Oracle reads the true normalized dynamics vector e at every step, so after the drop it receives
the new leg gain with no estimation delay (from the first observation after the drop). The `frozen`
branch replaces the e part of every observation from the drop onward with the pre-drop value; the
policy, physics and reset seed are identical, so both branches share the same pre-drop trajectory.
This is the Oracle counterpart of the RMA latent interventions (evaluate_hopper_latent_switch.py).

Tests (same conditions and reset seeds as the existing DR / RMA evaluations):
- nominal: nominal initial dynamics, leg gain 1.0 -> 0.3 at action index 150, 10 resets per seed
  (evaluate_hopper_motor_drop.py);
- grid: the eight-condition stress grid, leg gain x 0.30 at index 150, 5 resets per condition
  (evaluate_motor_drop_grid.py).
Every drop rollout has a matched no-drop control. Window: the 200 actions from the drop; all resets
are included, reward after termination counts as zero.

    .venv/Scripts/python.exe scripts/report/evaluate_oracle_motor_drop.py --repo . --out results_motor_drop/oracle_motor_drop
"""

import argparse
from pathlib import Path

from gymnasium.wrappers import TimeLimit
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_ind
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from evaluate_hopper_motor_drop import EPISODES, RESET_SEED, T0, WINDOW
from evaluate_motor_drop_grid import GRID, MULTIPLIER, RESET_SEEDS

SEEDS = range(1, 11)
NOMINAL_GAIN = 0.3
METRICS = ["reached", "true_return", "frozen_return", "control_return",
           "true_survival", "frozen_survival", "control_survival"]


def rollout(env, agent, norm, reset_seed, n_e, freeze_at=None):
    """Deterministic episode. With freeze_at, the last n_e observation entries (the Oracle's e) are
    held at their value at step `freeze_at` (the observation the drop-step action is chosen from,
    which still carries the pre-drop e). Returns rewards, terminated flag and the e seen per step."""
    obs, _ = env.reset(seed=reset_seed)
    rewards, seen, frozen, step = [], [], None, 0
    while True:
        if freeze_at is not None and step == freeze_at:
            frozen = obs[-n_e:].copy()
        if frozen is not None:
            obs = obs.copy()
            obs[-n_e:] = frozen
        seen.append(obs[-n_e:].copy())
        x = torch.as_tensor(norm(obs[None], update=False))
        action = agent.act_deterministic(x)[0].numpy()
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        step += 1
        if terminated or truncated:
            return np.asarray(rewards), bool(terminated), np.asarray(seen)


def window(rewards, terminated):
    return rewards[T0:].sum(), int(len(rewards) == T0 + WINDOW and not terminated)


def evaluate_seed(checkpoint, seed, conditions):
    """conditions: list of (test, mass, friction, initial leg gain, value after the drop, reset seeds)."""
    agent, norm, meta = load_checkpoint(checkpoint)
    assert meta["method"] == "oracle"
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    with make_env(meta["env_id"], "oracle", cfg, mode="nominal") as probe:
        joints = actuator_names(probe.unwrapped.model)
        n_e = probe.get_wrapper_attr("param_dim")
    leg = joints.index("leg_joint")
    for test, mass, friction, gain, after, reset_seeds in conditions:
        gains = np.ones(len(joints))
        gains[leg] = gain
        opts = dict(mode="fixed", fixed_params=DynParams(gains, mass, friction))
        with (TimeLimit(make_env(meta["env_id"], "oracle", cfg, **opts), T0 + WINDOW) as control,
              TimeLimit(make_env(meta["env_id"], "oracle", cfg, **opts, change_at_step=T0, change_actuator=leg,
                                 change_value=after), T0 + WINDOW) as changed):
            for reset_seed in reset_seeds:
                r_true, term_true, e_true = rollout(changed, agent, norm, reset_seed, n_e)
                r_frozen, term_frozen, e_frozen = rollout(changed, agent, norm, reset_seed, n_e, freeze_at=T0)
                r_control, term_control, _ = rollout(control, agent, norm, reset_seed, n_e)
                n = min(T0, len(r_true), len(r_frozen), len(r_control))
                if not (np.array_equal(r_true[:n], r_control[:n]) and np.array_equal(r_frozen[:n], r_control[:n])):
                    raise AssertionError("branches differ before the drop")
                reached = int(len(r_control) > T0)
                if reached and len(e_true) > T0 + 1:
                    # the true branch sees the new gain from the first observation after the drop ...
                    assert not np.array_equal(e_true[T0 + 1], e_true[T0])
                    # ... the frozen branch keeps the pre-drop e
                    assert np.array_equal(e_frozen[-1], e_true[T0])
                (true_ret, true_surv), (frozen_ret, frozen_surv), (control_ret, control_surv) = (
                    window(r_true, term_true), window(r_frozen, term_frozen), window(r_control, term_control))
                yield dict(test=test, seed=seed, mass=mass, friction=friction, gain=gain, reset_seed=reset_seed,
                           reached=reached, true_return=true_ret, frozen_return=frozen_ret,
                           control_return=control_ret, true_survival=true_surv, frozen_survival=frozen_surv,
                           control_survival=control_surv)


def conditions():
    out = [("nominal", 1.0, 1.0, 1.0, NOMINAL_GAIN, [RESET_SEED + i for i in range(EPISODES)])]
    out += [("grid", m, f, g, g * MULTIPLIER, list(RESET_SEEDS)) for m, f, g in GRID]
    return out


def paired(values):
    values = np.asarray(values, dtype=float)
    n, mean = len(values), values.mean()
    half = t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return n, mean, mean - half, mean + half


def welch(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff, half = a.mean() - b.mean(), t.ppf(0.975, df) * np.sqrt(va + vb)
    assert np.isclose(ttest_ind(a, b, equal_var=False).df, df)
    return len(a), len(b), diff, diff - half, diff + half


def summarize(raw, reference):
    """raw: Oracle episodes. reference: DR / RMA episodes on the same tests, columns
    test, method, seed, drop_return, control_return, drop_survival, control_survival."""
    seed_means = raw.groupby(["test", "seed"])[METRICS].mean()
    seed_means["true_effect"] = seed_means.true_return - seed_means.control_return
    seed_means["frozen_effect"] = seed_means.frozen_return - seed_means.control_return
    rows = []
    for test, data in seed_means.groupby(level="test"):
        for metric in ["reached", "true_return", "frozen_return", "control_return", "true_survival",
                       "frozen_survival", "control_survival", "true_effect", "frozen_effect"]:
            n, mean, lo, hi = paired(data[metric])
            rows.append(dict(test=test, comparison=f"Oracle {metric}", kind="mean", n=n, mean=mean, ci_low=lo, ci_high=hi))
        for metric, a, b in [("return", "true_return", "frozen_return"),
                             ("survival", "true_survival", "frozen_survival"),
                             ("drop minus control", "true_effect", "frozen_effect")]:
            n, mean, lo, hi = paired(data[a] - data[b])
            rows.append(dict(test=test, comparison=f"Oracle true minus frozen: {metric}", kind="paired",
                             n=n, mean=mean, ci_low=lo, ci_high=hi))
        ref = reference[reference.test == test].groupby(["method", "seed"])[
            ["drop_return", "control_return", "drop_survival"]].mean()
        ref["effect"] = ref.drop_return - ref.control_return
        for method, other in ref.groupby(level="method"):
            for metric, mine, theirs in [("post-drop return", "true_return", "drop_return"),
                                         ("drop minus control", "true_effect", "effect"),
                                         ("post-drop survival", "true_survival", "drop_survival")]:
                na, nb, diff, lo, hi = welch(data[mine], other[theirs])
                rows.append(dict(test=test, comparison=f"Oracle minus {method}: {metric}", kind="welch",
                                 n=f"{na} vs {nb}", mean=diff, ci_low=lo, ci_high=hi))
    return seed_means, pd.DataFrame(rows)


def reference_episodes(results):
    """DR and RMA (online) episodes of the earlier evaluations, renamed to a common schema."""
    nominal = pd.read_csv(results / "abrupt_change_episodes.csv")
    nominal = nominal[nominal.method.isin(["DR", "RMA online"])].rename(columns={
        "training_seed": "seed", "changed_return": "drop_return", "changed_survival": "drop_survival"})
    nominal["test"] = "nominal"
    grid = pd.read_csv(results / "motor_drop_grid_10seed" / "episodes.csv")
    grid = grid[grid.method == "baseline"].assign(method="DR", test="grid")
    cols = ["test", "method", "seed", "drop_return", "control_return", "drop_survival", "control_survival"]
    return pd.concat([nominal[cols], grid[cols]], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    root = args.repo / "runs/headroom_2m/wide_gain_mass/oracle"
    rows = []
    with torch.inference_mode():
        for seed in args.seeds:
            rows += list(evaluate_seed(root / f"seed_{seed}" / "model.pt", seed, conditions()))
            print(f"Completed Oracle seed {seed}", flush=True)
    raw = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "episodes.csv", index=False)
    seed_means, summary = summarize(raw, reference_episodes(args.repo / "results_motor_drop"))
    seed_means.to_csv(args.out / "seed_means.csv")
    summary.to_csv(args.out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
