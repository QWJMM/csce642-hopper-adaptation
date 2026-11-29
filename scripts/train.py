"""Unified training entry point.

Example:
    python scripts/train.py --method dr --env-id Hopper-v5 --seed 1 \
        --total-steps 2000000 --num-envs 1 --out-dir runs/screen_hopper

Writes to <out-dir>/<method>/seed_<seed>/:
    config.yaml   full resolved config (+ git commit, versions)
    progress.csv  one row per PPO iteration
    model.pt      agent weights + frozen observation-normalization stats + metadata
    obs_rms.npz   observation-normalization stats (also inside model.pt)
"""

from __future__ import annotations

import argparse
import csv
import platform
import random
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch

from dr_adapt.algos.models import HistoryAgent, RMAAgent
from dr_adapt.algos.normalization import LayoutObsNormalizer
from dr_adapt.algos.ppo import PPOConfig, save_checkpoint, train
from dr_adapt.algos.rma import RMAConfig, split_budget, train_adaptation
from dr_adapt.config import deep_update, default_config, load_yaml, save_yaml
from dr_adapt.envs.factory import METHODS, make_vec_env, obs_layout
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, normalize_params

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "none"


_DISABLE = "none"


def parse_target_kl(text: str):
    """'none' disables early stopping; anything else must be a positive float."""
    if text.lower() == _DISABLE:
        return _DISABLE
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("target_kl must be > 0 (or 'none')")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=sorted(METHODS), required=True)
    p.add_argument("--env-id", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--config", default=None, help="optional YAML merged over the defaults")
    p.add_argument("--num-steps", type=int, default=None, help="override PPO rollout length (tests/smoke)")
    p.add_argument("--gain-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--mass-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="shared scale of body mass and inertia (default: from config, [0.7, 1.3])")
    p.add_argument("--encoder-lr", type=float, default=None,
                   help="history_mlp: separate learning rate for the history encoders (default: same as PPO)")
    p.add_argument("--rma-phase2-steps", type=int, default=None,
                   help="RMA: requested phase-2 env steps (phase 1 gets the rest of --total-steps)")
    p.add_argument("--target-kl", type=parse_target_kl, default=None,
                   help="PPO early stopping on approx_kl; a number, or 'none' to disable (default: from config, 0.02)")
    return p.parse_args(argv)


def build_config(args) -> dict:
    cfg = default_config()
    if args.config:
        cfg = deep_update(cfg, load_yaml(args.config))
    run = cfg["run"]
    run["method"] = args.method
    for key in ["env_id", "seed", "total_steps", "num_envs"]:
        value = getattr(args, key)
        if value is not None:
            run[key] = value
    if args.num_steps is not None:
        cfg["ppo"]["num_steps"] = args.num_steps
    if args.gain_range is not None:
        cfg["randomization"]["gain_range"] = list(args.gain_range)
    if args.mass_range is not None:
        cfg["randomization"]["mass_range"] = list(args.mass_range)
    if args.target_kl is not None:
        cfg["ppo"]["target_kl"] = None if args.target_kl == _DISABLE else args.target_kl
    if args.encoder_lr is not None:
        cfg["history"]["encoder_lr"] = args.encoder_lr
    if cfg["history"].get("encoder_lr") is not None and run["method"] != "history_mlp":
        raise SystemExit(f"history.encoder_lr only applies to history_mlp (method is {run['method']})")
    if args.rma_phase2_steps is not None:
        cfg["rma"]["phase2_steps"] = args.rma_phase2_steps
    if run["method"] == "rma":
        # exact split (phase 1 + phase 2 == steps used by every other method), recorded in config.yaml
        batch = run["num_envs"] * cfg["ppo"]["num_steps"]
        p1, p2 = split_budget(run["total_steps"], batch, cfg["rma"]["phase2_steps"])
        cfg["rma"]["phase1_env_steps"], cfg["rma"]["phase2_env_steps"] = p1, p2
    return cfg


def main(argv=None) -> Path:
    args = parse_args(argv)
    cfg = build_config(args)
    run = cfg["run"]
    out = Path(args.out_dir) / run["method"] / f"seed_{run['seed']}"
    out.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    random.seed(run["seed"])
    np.random.seed(run["seed"])
    torch.manual_seed(run["seed"])
    torch.set_num_threads(run["torch_threads"])
    if run["torch_deterministic"]:
        torch.use_deterministic_algorithms(True)

    cfg["provenance"] = {
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        # str(): torch.__version__ is a str subclass that yaml.safe_dump cannot represent
        "torch": str(torch.__version__), "gymnasium": str(gym.__version__),
        "mujoco": str(mujoco.__version__), "numpy": str(np.__version__),
    }
    save_yaml(cfg, out / "config.yaml")

    rand_cfg = RandomizationConfig.from_dict(cfg["randomization"])
    method, hcfg = run["method"], cfg["history"]
    history_len = int(hcfg["length"])
    envs = make_vec_env(run["env_id"], method, rand_cfg, run["num_envs"], history_len=history_len)
    ppo_cfg = PPOConfig.from_dict(cfg["ppo"])

    # Phase-2 methods: structured observation (ObsLayout), layout-aware normalizer, custom agent.
    agent_factory = normalizer_factory = None
    layout = obs_layout(run["env_id"], method, history_len)
    if layout is not None:
        act_dim = envs.single_action_space.shape[0]
        enc = dict(latent_dim=hcfg["latent_dim"], embed_dim=hcfg["embed_dim"], channels=hcfg["channels"],
                   conv_impl=hcfg.get("conv_impl", "im2col"))
        normalizer_factory = lambda: LayoutObsNormalizer(layout, clip=ppo_cfg.obs_clip,  # noqa: E731
                                                         enabled=ppo_cfg.normalize_obs)
        if method in ("history_mlp", "history_mlp_frozen"):
            agent_factory = lambda: HistoryAgent(  # noqa: E731
                layout.to_dict(), act_dim, ppo_cfg.hidden_sizes, **enc,
                encoder_lr=hcfg.get("encoder_lr"), freeze_encoder=(method == "history_mlp_frozen"))
        elif method == "rma":
            e_nominal = normalize_params(DynParams.nominal(layout.e_dim - 2).to_vector(), rand_cfg)
            agent_factory = lambda: RMAAgent(layout.to_dict(), act_dim, e_nominal,  # noqa: E731
                                             ppo_cfg.hidden_sizes, mu_hidden=cfg["rma"]["mu_hidden"], **enc)

    def make_logger(path: Path, tag: str):
        state = {}

        def log_fn(row: dict) -> None:
            if "writer" not in state:
                state["file"] = open(path, "w", newline="")
                state["writer"] = csv.DictWriter(state["file"], fieldnames=list(row))
                state["writer"].writeheader()
            state["writer"].writerow(row)
            state["file"].flush()
            extra = f" mse={row['mse_after_update']:.4f}" if "mse_after_update" in row else ""
            print(f"[{method}{tag} s{run['seed']}] step={row['global_step']} "
                  f"return={row['episodic_return_mean']:.1f}{extra} sps={row['sps']}", flush=True)

        return log_fn, state

    log_fn, log_state = make_logger(out / "progress.csv", "")
    log2_fn, log2_state = make_logger(out / "progress_phase2.csv", " phase2")
    phase1_steps = cfg["rma"]["phase1_env_steps"] if method == "rma" else run["total_steps"]
    try:
        agent, obs_norm = train(envs, ppo_cfg, phase1_steps, run["seed"], log_fn=log_fn,
                                agent_factory=agent_factory, normalizer_factory=normalizer_factory)
        if method == "rma":
            train_adaptation(envs, agent, obs_norm, RMAConfig.from_dict(cfg["rma"]),
                             steps=cfg["rma"]["phase2_env_steps"], seed=run["seed"] + 1_000_000,
                             start_step=phase1_steps, log_fn=log2_fn)
    finally:
        envs.close()
        for st in (log_state, log2_state):
            if "file" in st:
                st["file"].close()

    meta = {"method": method, "env_id": run["env_id"], "seed": run["seed"],
            "randomization": rand_cfg.to_dict(), "total_steps": run["total_steps"],
            "history_len": history_len}
    save_checkpoint(out / "model.pt", agent, obs_norm, meta)
    np.savez(out / "obs_rms.npz", mean=obs_norm.rms.mean, var=obs_norm.rms.var, count=obs_norm.rms.count)
    print(f"saved run to {out}")
    return out


if __name__ == "__main__":
    main()
