"""Phase 3 evaluation of ONE trained run (no training). See dr_adapt/eval/phase3.py for the protocol.

    python scripts/phase3_eval.py --run-dir runs/screen_hopper/rma/seed_1 --episodes 10

Writes into the run directory (suffix "" = the method as deployed; for rma also "_true_z"):
    phase3_extrap{sfx}.csv               one row per (condition, episode): return, length, fall
    phase3_change_t{T0}{sfx}.csv         one row per (condition, episode): change metrics (+ control)
    phase3_change_rewards_t{T0}{sfx}.csv per-step rewards of change and control episodes
    phase3_change_zerr_t{T0}.csv         rma only: per-step z_hat error in the change episodes
    phase3_meta.json                     settings of the extrapolation and of every T0 evaluated
Change results for different T0 are kept side by side; the extrapolation is computed once.
Episode seeds are identical for every method and seed, so comparisons are paired by episode.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from dr_adapt.eval.phase3 import (change_conditions, change_metrics, extrap_conditions, paired_change_effect,
                                  run_episode_steps)
from dr_adapt.eval.zdiag import ZErrorRecorder, fit_linear_probe


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--t0", type=int, default=300)
    p.add_argument("--change-value", type=float, default=0.3)
    p.add_argument("--seed-base", type=int, default=777_000)
    p.add_argument("--within", type=int, default=200, help="fell_within window after t0 (steps)")
    p.add_argument("--force", action="store_true", help="recompute even if phase3_meta.json matches")
    args = p.parse_args(argv)
    torch.set_num_threads(1)

    run_dir = Path(args.run_dir)
    extrap_settings = {"episodes": args.episodes, "seed_base": args.seed_base}
    change_settings = {"episodes": args.episodes, "t0": args.t0, "change_value": args.change_value,
                       "seed_base": args.seed_base, "within": args.within, "control": True}
    meta_path = run_dir / "phase3_meta.json"
    state = migrate_legacy(run_dir, meta_path)

    agent, norm, meta = load_checkpoint(run_dir / "model.pt")
    env_id, method = meta["env_id"], meta["method"]
    variants = [("", "hat"), ("_true_z", "true")] if method == "rma" else [("", None)]
    sfxs = [v for v, _ in variants]
    need_extrap = args.force or not (state.get("extrap", {}).get("settings") == extrap_settings and all(
        (run_dir / f"phase3_extrap{v}.csv").exists() for v in sfxs))
    tag = f"t{args.t0}"
    need_change = args.force or not (state.get("change", {}).get(str(args.t0), {}).get("settings") == change_settings
                                     and all((run_dir / f"phase3_change_{tag}{v}.csv").exists() for v in sfxs))
    if not need_extrap and not need_change:
        print(f"skip (complete): {run_dir} (t0={args.t0})")
        return

    cfg = RandomizationConfig.from_dict(meta["randomization"])
    H = int(meta.get("history_len", 50))
    joints = actuator_names(gym.make(env_id).unwrapped.model)
    extrap, changes = extrap_conditions(joints), change_conditions(joints, args.t0, args.change_value)

    for sfx, z_source in variants:
        if z_source is not None:
            agent.z_source = z_source
        recorder = None
        if method == "rma" and z_source == "hat":
            e_names = [f"gain_{n}" for n in joints] + ["mass", "friction"]
            recorder = ZErrorRecorder(agent, e_names, fit_linear_probe(agent, seed=0))
        if need_extrap:
            rows = []
            for c, (name, params) in enumerate(extrap):
                env = make_env(env_id, method, cfg, mode="fixed", fixed_params=params, history_len=H)
                for ep in range(args.episodes):
                    r, term, _ = run_episode_steps(env, agent, norm, seed=args.seed_base + 1000 * c + ep)
                    rows.append({"condition": name, "episode": ep, "return": float(r.sum()), "length": len(r),
                                 "fall": float(term)})
                env.close()
            pd.DataFrame(rows).to_csv(run_dir / f"phase3_extrap{sfx}.csv", index=False)

        if need_change:
            rows, reward_rows, z_rows = [], [], []
            for c, (name, params, kw) in enumerate(changes):
                env = make_env(env_id, method, cfg, mode="fixed", fixed_params=params, history_len=H, **kw)
                control = make_env(env_id, method, cfg, mode="fixed", fixed_params=params, history_len=H)
                for ep in range(args.episodes):
                    seed = args.seed_base + 500_000 + 1000 * c + ep
                    r, term, zr = run_episode_steps(env, agent, norm, seed=seed, z_recorder=recorder)
                    rc, term_c, _ = run_episode_steps(control, agent, norm, seed=seed)
                    rows.append({"condition": name, "episode": ep, "return": float(r.sum()),
                                 **change_metrics(r, args.t0, term),
                                 **paired_change_effect(r, term, rc, term_c, args.t0, args.within)})
                    reward_rows += [{"condition": name, "episode": ep, "t": t, "reward": v} for t, v in enumerate(r)]
                    reward_rows += [{"condition": f"{name} [control]", "episode": ep, "t": t, "reward": v}
                                    for t, v in enumerate(rc)]
                    z_rows += [{"condition": name, "episode": ep, "t": t, **z} for t, z in enumerate(zr)]
                env.close()
                control.close()
            pd.DataFrame(rows).to_csv(run_dir / f"phase3_change_{tag}{sfx}.csv", index=False)
            pd.DataFrame(reward_rows).to_csv(run_dir / f"phase3_change_rewards_{tag}{sfx}.csv", index=False)
            if z_rows:
                pd.DataFrame(z_rows).to_csv(run_dir / f"phase3_change_zerr_{tag}.csv", index=False)

    if need_extrap:
        state["extrap"] = {"settings": extrap_settings, "conditions": [n for n, _ in extrap]}
    if need_change:
        state.setdefault("change", {})[str(args.t0)] = {"settings": change_settings,
                                                        "conditions": [n for n, *_ in changes]}
    state.update(method=method, seed=meta["seed"])
    meta_path.write_text(json.dumps(state, indent=2))
    print(f"done: {run_dir} (t0={args.t0}{', extrapolation' if need_extrap else ''})")


def migrate_legacy(run_dir: Path, meta_path: Path) -> dict:
    """Earlier versions wrote ONE set of change files (no t0 in the name) and a flat meta; re-running
    with another t0 overwrote them. Rename those files to the t0 recorded in the old meta."""
    if not meta_path.exists():
        return {}
    state = json.loads(meta_path.read_text())
    if "settings" not in state:  # already the new format
        return state
    old = state["settings"]
    tag = f"t{old['t0']}"
    for sfx in ["", "_true_z"]:
        for kind in ["change", "change_rewards"]:
            f = run_dir / f"phase3_{kind}{sfx}.csv"
            if f.exists():
                f.rename(run_dir / f"phase3_{kind}_{tag}{sfx}.csv")
    z = run_dir / "phase3_change_zerr.csv"
    if z.exists():
        z.rename(run_dir / f"phase3_change_zerr_{tag}.csv")
    new = {"extrap": {"settings": {"episodes": old["episodes"], "seed_base": old["seed_base"]},
                      "conditions": state.get("extrap_conditions")},
           "change": {str(old["t0"]): {"settings": old, "conditions": state.get("change_conditions")}},
           "method": state.get("method"), "seed": state.get("seed"), "migrated_from_legacy": True}
    meta_path.write_text(json.dumps(new, indent=2))
    return new


if __name__ == "__main__":
    main()
