"""Evaluate one trained run on the shared parameter set and on the nominal parameters.

    python scripts/evaluate.py --run-dir runs/headroom_2m/wide_gain_mass/dr/seed_1 --params runs/headroom_2m/wide_gain_mass/eval_params.json

Writes into the run directory:
    eval_train_range.csv   one row per (param_idx, episode)
    eval_nominal.csv       one row per episode at nominal parameters
    eval_summary.json      means (computed from the CSVs above)
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.config import default_config
from dr_adapt.envs.randomization import DynParams, RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from dr_adapt.eval.evaluate import evaluate_policy, load_param_set
from dr_adapt.eval.zdiag import ZErrorRecorder, fit_linear_probe


def main(argv=None):
    cfg = default_config()
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--params", required=True)
    p.add_argument("--episodes-per-param", type=int, default=cfg["eval"]["episodes_per_param"])
    p.add_argument("--nominal-episodes", type=int, default=cfg["eval"]["nominal_episodes"])
    p.add_argument("--max-params", type=int, default=None, help="evaluate only the first K sets (smoke tests)")
    p.add_argument("--seed", type=int, default=cfg["eval"]["eval_seed"])
    args = p.parse_args(argv)

    torch.set_num_threads(1)
    run_dir = Path(args.run_dir)
    agent, obs_norm, meta = load_checkpoint(run_dir / "model.pt")
    rand_cfg = RandomizationConfig.from_dict(meta["randomization"])
    param_set = load_param_set(args.params)

    if param_set["env_id"] != meta["env_id"]:
        raise ValueError(f"param set is for {param_set['env_id']} but run is {meta['env_id']}")
    if param_set["ranges"] != rand_cfg.to_dict():
        print("WARNING: eval parameter ranges differ from this run's training ranges:",
              param_set["ranges"], "vs", rand_cfg.to_dict())

    params = [DynParams.from_dict(d) for d in param_set["params"]]
    if args.max_params is not None:
        params = params[: args.max_params]
    nu = len(params[0].gains)
    history_len = int(meta.get("history_len", 50))
    max_steps = gym.make(meta["env_id"]).spec.max_episode_steps  # episodes shorter than this ended by falling

    def run_eval(z_error_rows=None, z_recorder=None):
        """Train-range parameter sets + nominal parameters, same episode seeds for every variant."""
        df = evaluate_policy(agent, obs_norm, meta["env_id"], meta["method"], rand_cfg, params,
                             args.episodes_per_param, seed=args.seed, history_len=history_len,
                             z_error_rows=z_error_rows, z_recorder=z_recorder)
        df_nom = evaluate_policy(agent, obs_norm, meta["env_id"], meta["method"], rand_cfg,
                                 [DynParams.nominal(nu)], args.nominal_episodes, seed=args.seed + 7,
                                 history_len=history_len)
        return df, df_nom

    def summarize(df, df_nom) -> dict:
        per_param = df.groupby("param_idx")["return"].mean()
        return {
            "train_range_mean_return": float(per_param.mean()),
            "train_range_median_return": float(np.median(per_param)),
            "nominal_mean_return": float(df_nom["return"].mean()),
            # survival: episode length (steps alive) and fraction of episodes ending before the time limit
            "train_range_mean_length": float(df.groupby("param_idx")["length"].mean().mean()),
            "train_range_fall_rate": float((df["length"] < max_steps).mean()),
            "nominal_mean_length": float(df_nom["length"].mean()),
            "nominal_fall_rate": float((df_nom["length"] < max_steps).mean()),
        }

    summary = {"method": meta["method"], "seed": meta["seed"], "env_id": meta["env_id"],
               "n_params": len(params), "episodes_per_param": args.episodes_per_param,
               "max_episode_steps": int(max_steps)}

    if meta["method"] == "rma":
        # Control evaluations of the SAME trained model (no extra training), written FIRST so that
        # the presence of the main CSVs (written last) marks the whole evaluation as complete.
        for variant, source in [("true_z", "true"), ("const_z", "const")]:
            agent.z_source = source
            df_v, df_v_nom = run_eval()
            df_v.to_csv(run_dir / f"eval_train_range_{variant}.csv", index=False)
            df_v_nom.to_csv(run_dir / f"eval_nominal_{variant}.csv", index=False)
            summary[variant] = summarize(df_v, df_v_nom)
        agent.z_source = "hat"  # deployment: only z_hat = phi(history)
        # per-dimension diagnostics: latent dims + physical params through a linear probe on mu
        e_names = [f"gain_{n}" for n in actuator_names(gym.make(meta["env_id"]).unwrapped.model)] + ["mass", "friction"]
        probe = fit_linear_probe(agent, seed=0)
        pd.DataFrame({"param": e_names, "probe_r2": probe["r2"]}).to_csv(run_dir / "zprobe.csv", index=False)
        z_rows = []
        df, df_nom = run_eval(z_error_rows=z_rows, z_recorder=ZErrorRecorder(agent, e_names, probe))
        zdf = pd.DataFrame(z_rows)
        zdf.to_csv(run_dir / "zhat_error.csv", index=False)
        err_cols = [c for c in zdf.columns if c.endswith("_sq") or c == "z_mse"]
        by_t = zdf.groupby("t")[err_cols].mean()
        by_t.insert(0, "count", zdf.groupby("t").size())
        by_t.insert(1, "median", zdf.groupby("t")["z_mse"].median())
        by_t.rename(columns={"z_mse": "mean"}).reset_index().to_csv(run_dir / "zhat_error_by_t.csv", index=False)
        summary["zhat_mse_mean"] = float(zdf["z_mse"].mean())
        summary["zhat_error_by_dim"] = {c: float(zdf[c].mean()) for c in err_cols if c != "z_mse"}
        summary["probe_r2"] = dict(zip(e_names, map(float, probe["r2"])))
    else:
        df, df_nom = run_eval()

    summary.update(summarize(df, df_nom))
    df.to_csv(run_dir / "eval_train_range.csv", index=False)
    df_nom.to_csv(run_dir / "eval_nominal.csv", index=False)
    with open(run_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
