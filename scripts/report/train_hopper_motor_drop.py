"""Train a DR policy with motor drops and evaluate it against the original DR."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import TimeLimit
import numpy as np
import pandas as pd
import torch
import yaml

from dr_adapt.algos.ppo import PPOConfig, load_checkpoint, save_checkpoint, train
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from dr_adapt.eval.evaluate import evaluate_policy, load_param_set
from dr_adapt.envs.randomization import DynParams
from dr_adapt.eval.phase3 import paired_change_effect, run_episode_steps
from evaluate_hopper_motor_drop import T0, WINDOW, EPISODES, RESET_SEED


DROP_PROBABILITY = 0.5
DROP_STEP_RANGE = (50, 140)
GAIN_MULTIPLIER_RANGE = (0.4, 0.8)


class MotorDropTraining(gym.Wrapper):
    """Schedule one drop on half the resets, using a separate random stream."""

    def __init__(self, env):
        super().__init__(env)
        self.dynamics = env.env  # DR factory: ClipAction -> DynamicsRandomizationWrapper
        self.leg = actuator_names(env.unwrapped.model).index("leg_joint")
        self.rng = np.random.default_rng()
        self.scheduled = 0
        self.applied = 0
        self.step_index = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng([seed, 0xD09])
        obs, info = self.env.reset(seed=seed, options=options)
        self.step_index = 0
        self.dynamics.change_at_step = None
        if self.rng.random() < DROP_PROBABILITY:
            low, high = DROP_STEP_RANGE
            self.dynamics.change_at_step = int(self.rng.integers(low, high + 1))
            self.dynamics.change_actuator = self.leg
            self.dynamics.change_value = self.dynamics.current.gains[self.leg] * self.rng.uniform(
                *GAIN_MULTIPLIER_RANGE)
            self.scheduled += 1
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self.applied += int(self.step_index == self.dynamics.change_at_step)
        self.step_index += 1
        return result


def train_policy(config, output):
    run = config["run"]
    cfg = RandomizationConfig.from_dict(config["randomization"])
    envs = gym.vector.SyncVectorEnv(
        [lambda: MotorDropTraining(make_env(run["env_id"], "dr", cfg))],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    try:
        with (output / "progress.csv").open("w", newline="") as stream:
            writer = None

            def log(row):
                nonlocal writer
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=[*row, "scheduled", "applied"])
                    writer.writeheader()
                env = envs.envs[0]
                writer.writerow(dict(row, scheduled=env.scheduled, applied=env.applied))
                stream.flush()
                if row["iteration"] == 1 or row["iteration"] % 25 == 0:
                    print(f"seed={run['seed']} step={row['global_step']} "
                          f"motor_drops={env.applied} sps={row['sps']}", flush=True)

            agent, norm = train(envs, PPOConfig.from_dict(config["ppo"]), run["total_steps"],
                                run["seed"], log_fn=log)
    finally:
        envs.close()
    meta = dict(run, randomization=config["randomization"], motor_drop=config["motor_drop"])
    save_checkpoint(output / "model.pt", agent, norm, meta)


def evaluate(checkpoint, parameters, eval_config):
    agent, norm, meta = load_checkpoint(checkpoint)
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    params = [DynParams.from_dict(p) for p in parameters["params"]]
    static = evaluate_policy(agent, norm, meta["env_id"], "dr", cfg, params,
                             eval_config["episodes_per_param"], seed=eval_config["eval_seed"])
    env_kwargs = dict(env_id=meta["env_id"], method="dr", rand_cfg=cfg, mode="nominal")
    with TimeLimit(make_env(**env_kwargs), T0 + WINDOW) as control:
        leg = actuator_names(control.unwrapped.model).index("leg_joint")
        with TimeLimit(make_env(**env_kwargs, change_at_step=T0, change_actuator=leg,
                                change_value=0.3), T0 + WINDOW) as changed:
            rows = []
            for ep in range(EPISODES):
                seed = RESET_SEED + ep
                r, term, _ = run_episode_steps(changed, agent, norm, seed)
                c, term_c, _ = run_episode_steps(control, agent, norm, seed)
                paired_change_effect(r, term, c, term_c, T0, WINDOW)
                rows.append(dict(reset_seed=seed, reached=len(r) > T0, changed_return=r[T0:].sum(),
                                 control_return=c[T0:].sum(), changed_survival=len(r) == T0 + WINDOW and not term,
                                 control_survival=len(c) == T0 + WINDOW and not term_c))
    return static, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--smoke", action="store_true", help="Exercise one PPO rollout without full evaluation")
    args = parser.parse_args()
    baseline = args.repo / "runs/headroom_2m/wide_gain_mass"
    reference = baseline / "dr" / f"seed_{args.seed}"
    config = yaml.safe_load((reference / "config.yaml").read_text())
    assert config["run"]["num_envs"] == 1
    assert config["run"]["seed"] == args.seed
    config.pop("provenance", None)
    config["motor_drop"] = dict(probability=DROP_PROBABILITY, step_range=list(DROP_STEP_RANGE),
                                multiplier_range=list(GAIN_MULTIPLIER_RANGE),
                                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    torch.set_num_threads(config["run"]["torch_threads"])
    torch.use_deterministic_algorithms(config["run"]["torch_deterministic"])
    output = args.out / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        config["run"]["total_steps"] = config["ppo"]["num_steps"]
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    train_policy(config, output)
    if args.smoke:
        return
    parameters = load_param_set(baseline / "eval_params.json")
    with torch.inference_mode():
        static, shocks = evaluate(output / "model.pt", parameters, config["eval"])
        original_static, original_shocks = evaluate(reference / "model.pt", parameters, config["eval"])
    recorded = pd.read_csv(reference / "eval_train_range.csv")
    np.testing.assert_array_equal(original_static[["param_idx", "episode"]], recorded[["param_idx", "episode"]])
    np.testing.assert_allclose(original_static["return"], recorded["return"], rtol=1e-7, atol=1e-6)
    static.to_csv(output / "static.csv", index=False)
    shocks.to_csv(output / "motor_drop.csv", index=False)
    original_shocks.to_csv(output / "baseline_motor_drop.csv", index=False)
    metrics = {}
    for name, data, eval_static in (("trained", shocks, static), ("baseline", original_shocks, original_static)):
        metrics[name] = dict(static_return=float(eval_static["return"].mean()),
                             **data.drop(columns="reset_seed").mean().to_dict())
        metrics[name]["return_effect"] = metrics[name]["changed_return"] - metrics[name]["control_return"]
        metrics[name]["survival_effect"] = metrics[name]["changed_survival"] - metrics[name]["control_survival"]
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
