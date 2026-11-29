"""Compare three RMA latent sources after a shared online-policy prefix."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, normalize_params
from dr_adapt.eval.diagnostics import actuator_names
from evaluate_hopper_motor_drop import T0, WINDOW, EPISODES, RESET_SEED, interval


VARIANTS = ("online", "frozen", "true")
GAIN = 0.3


def rollout(env, agent, norm, reset_seed, variant, true_e):
    obs, _ = env.reset(seed=reset_seed)
    prefix = []
    total = 0.0
    error = []
    for step in range(T0 + WINDOW):
        x = torch.as_tensor(norm(obs[None], update=False))
        online = agent.z_hat(x)
        if step < T0:
            frozen = online
            data = env.unwrapped.data
            prefix.append(np.concatenate([obs, data.qpos, data.qvel]))
            latent = online
        else:
            target = agent.mu(true_e)
            error.append(float((online - target).square().mean()))
            latent = {"online": online, "frozen": frozen, "true": target}[variant]
        action = agent.actor_mean(torch.cat([x[:, agent.layout.base], latent], dim=1))[0].numpy()
        obs, reward, terminated, truncated, info = env.step(action)
        if step == T0:
            np.testing.assert_allclose(info["dyn_params"], true_e.numpy()[0])
        if step >= T0:
            total += float(reward)
        if terminated or truncated:
            break
    return np.asarray(prefix), step >= T0, total, int(step == T0 + WINDOW - 1 and not terminated), error


def evaluate(root):
    for seed in range(1, 11):
        agent, norm, meta = load_checkpoint(root / f"seed_{seed}" / "model.pt")
        cfg = RandomizationConfig.from_dict(meta["randomization"])
        kwargs = dict(history_len=int(meta.get("history_len", 50)), mode="nominal")
        control = make_env(meta["env_id"], "rma", cfg, **kwargs)
        changed = None
        try:
            joints = actuator_names(control.unwrapped.model)
            leg = joints.index("leg_joint")
            nominal = DynParams.nominal(len(joints))
            gains = nominal.gains.copy()
            gains[leg] = GAIN
            changed_params = DynParams(gains)
            changed = make_env(meta["env_id"], "rma", cfg, change_at_step=T0,
                               change_actuator=leg, change_value=GAIN, **kwargs)
            for ep in range(EPISODES):
                reset_seed = RESET_SEED + ep
                reference = None
                for condition, env, params in (("control", control, nominal),
                                               ("drop", changed, changed_params)):
                    e = torch.as_tensor(normalize_params(params.to_vector(), cfg)[None],
                                        dtype=torch.float32)
                    for variant in VARIANTS:
                        prefix, reached, total, survival, errors = rollout(
                            env, agent, norm, reset_seed, variant, e)
                        if reference is None:
                            reference = prefix, reached
                        else:
                            np.testing.assert_array_equal(prefix, reference[0])
                            assert reached == reference[1]
                        yield dict(seed=seed, reset_seed=reset_seed, condition=condition,
                                   variant=variant, reached=reached, window_return=total,
                                   survived=survival, first_latent_mse=errors[0] if errors else np.nan)
                        if not reached:
                            break
                    if not reached:
                        break
        finally:
            control.close()
            if changed is not None:
                changed.close()
        print(f"Completed training seed {seed}/10", flush=True)


def summarize(raw):
    reached = raw[raw.reached]
    counts = reached.groupby(["seed", "reset_seed"]).size()
    if not counts.eq(6).all():
        raise ValueError("Incomplete shared-prefix comparisons")
    means = reached.groupby(["seed", "condition", "variant"])[["window_return", "survived"]].mean()
    rows = []
    for metric in means.columns:
        drop = means[metric].unstack(["condition", "variant"])["drop"]
        control = means[metric].unstack(["condition", "variant"])["control"]
        effect = drop - control
        for label, table in (("drop", drop), ("control", control), ("drop minus control", effect)):
            for variant in VARIANTS:
                rows.append((metric, label, variant, len(table), *interval(table[variant])))
            for variant, baseline in (("online", "frozen"), ("true", "frozen"), ("true", "online")):
                rows.append((metric, label, f"{variant} minus {baseline}", len(table),
                             *interval(table[variant] - table[baseline])))
    return means, pd.DataFrame(rows, columns=["metric", "condition", "contrast", "n_seeds",
                                               "mean", "ci_low", "ci_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.repo / "runs/headroom_2m/wide_gain_mass/rma"
    with torch.inference_mode():
        raw = pd.DataFrame(evaluate(root))
    means, summary = summarize(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "latent_switch_episodes.csv", index=False)
    means.to_csv(args.out / "latent_switch_seeds.csv")
    summary.to_csv(args.out / "latent_switch_summary.csv", index=False)
    prefixes = raw.drop_duplicates(["seed", "reset_seed"])
    print(f"Reached shared prefix: {prefixes.reached.sum()}/{len(prefixes)}")
    print(summary[summary.contrast.str.contains("minus")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
