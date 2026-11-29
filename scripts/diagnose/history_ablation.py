"""Does a trained history-based policy actually use its history? Evaluation-only ablation.

Same 50 evaluation parameter sets and the same episode seeds as scripts/evaluate.py. Physics always
uses the TRUE parameter set i; only the history part of the observation (history + mask) changes:

  normal    : unchanged (must reproduce eval_train_range.csv exactly -- checked and reported)
  zero      : history and mask set to 0 at every step (as at the start of an episode: "no history")
  shuffled  : history + mask taken from a SHADOW episode run in lock-step by the same policy on a
              DIFFERENT parameter set perm(i) (a derangement shared by all seeds). The shadow starts
              with the same episode seed; if it ends first it is reset and continues.

    python scripts/diagnose/history_ablation.py --root runs/screen_hopper --method history_mlp --workers 8
Writes <root>/analysis/diagnostics/<method>_history_ablation_{episodes,per_seed,paired}.csv
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.eval.diagnostics import one_sample_t
from dr_adapt.eval.evaluate import load_param_set
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig

CONDITIONS = ["normal", "zero", "shuffled"]


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def run_episode(agent, norm, layout, env, seed, condition, shadow=None, shadow_seed=None):
    obs, _ = env.reset(seed=seed)
    if condition == "shuffled":
        s_obs, _ = shadow.reset(seed=shadow_seed)
        n_shadow_resets = 0
    total, length, done = 0.0, 0, False
    hist = np.r_[layout.hist.start:layout.mask.stop]  # history + mask entries
    while not done:
        o = np.array(obs, dtype=np.float64)
        if condition == "zero":
            o[hist] = 0.0
        elif condition == "shuffled":
            o[hist] = s_obs[hist]
            with torch.no_grad():  # the shadow is driven by the same policy on its own observation
                s_act = agent.act_deterministic(torch.as_tensor(norm(s_obs[None], update=False)))[0].numpy()
            s_obs, _, s_term, s_trunc, _ = shadow.step(s_act)
            if s_term or s_trunc:
                n_shadow_resets += 1
                s_obs, _ = shadow.reset(seed=shadow_seed + 500_000 * n_shadow_resets)
        x = torch.as_tensor(norm(o[None], update=False))
        action = agent.act_deterministic(x)[0].numpy()
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        length += 1
        done = terminated or truncated
    return total, length


def job(args):
    run_dir, params, perm, condition, episodes, eval_seed = args
    torch.set_num_threads(1)
    agent, norm, meta = load_checkpoint(Path(run_dir) / "model.pt")
    if hasattr(agent, "z_source"):
        agent.z_source = "hat"
    layout, H = norm.layout, int(meta.get("history_len", 50))
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    rows = []
    for i, p in enumerate(params):
        env = make_env(meta["env_id"], meta["method"], cfg, mode="fixed", fixed_params=p, history_len=H)
        shadow = (make_env(meta["env_id"], meta["method"], cfg, mode="fixed", fixed_params=params[perm[i]],
                           history_len=H) if condition == "shuffled" else None)
        for ep in range(episodes):
            seed = eval_seed + 1000 * i + ep  # identical to scripts/evaluate.py
            ret, length = run_episode(agent, norm, layout, env, seed, condition, shadow, shadow_seed=seed)
            rows.append({"seed": meta["seed"], "condition": condition, "param_idx": i, "episode": ep,
                         "return": ret, "length": length})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--method", default="history_mlp")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-seed", type=int, default=20260923)
    ap.add_argument("--max-params", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root)
    params = [DynParams.from_dict(d) for d in load_param_set(root / "eval_params.json")["params"]]
    if args.max_params:
        params = params[: args.max_params]
    perm = derangement(len(params), np.random.default_rng(0))
    runs = sorted((root / args.method).glob("seed_*"), key=lambda d: int(d.name.split("_")[1]))
    if args.seeds:
        runs = [r for r in runs if int(r.name.split("_")[1]) in args.seeds]
    jobs = [(str(r), params, perm, c, args.episodes, args.eval_seed) for r in runs for c in CONDITIONS]
    with Pool(args.workers) as pool:
        df = pd.DataFrame([row for chunk in pool.map(job, jobs) for row in chunk])
    max_steps = gym.make(load_param_set(root / "eval_params.json")["env_id"]).spec.max_episode_steps
    df["fall"] = (df["length"] < max_steps).astype(float)
    out = root / "analysis" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.method}_history_ablation"
    df.to_csv(out / f"{stem}_episodes.csv", index=False)

    # sanity: "normal" must reproduce the official evaluation episode by episode
    checks = []
    for r in runs:
        s = int(r.name.split("_")[1])
        off = pd.read_csv(r / "eval_train_range.csv")
        off = off[off["param_idx"] < len(params)].sort_values(["param_idx", "episode"])
        mine = df[(df.seed == s) & (df.condition == "normal")].sort_values(["param_idx", "episode"])
        checks.append(float(np.max(np.abs(off["return"].to_numpy() - mine["return"].to_numpy()))))
    print(f"'normal' vs official evaluation: max |return diff| over all episodes = {max(checks):.3e}")

    # per seed: mean over parameter sets (each averaged over its episodes)
    per_param = df.groupby(["seed", "condition", "param_idx"])[["return", "length", "fall"]].mean().reset_index()
    per_seed = per_param.groupby(["seed", "condition"])[["return", "length", "fall"]].mean().unstack("condition")
    per_seed.to_csv(out / f"{stem}_per_seed.csv")
    rows = []
    for metric in ["return", "length", "fall"]:
        for c in ["zero", "shuffled"]:
            d = per_seed[(metric, "normal")] - per_seed[(metric, c)]
            m, lo, hi = one_sample_t(d.to_numpy())
            rows.append({"metric": metric, "comparison": f"normal - {c}", "mean_diff": m, "paired_t_lo": lo,
                         "paired_t_hi": hi, "seeds_normal_better": int((d > 0).sum()), "n_seeds": len(d)})
    paired = pd.DataFrame(rows)
    paired.to_csv(out / f"{stem}_paired.csv", index=False)
    pd.set_option("display.width", 200)
    print(per_seed.mean().unstack(0).round(3).to_string())
    print()
    print(paired.round(3).to_string(index=False))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
