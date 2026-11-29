"""Train DR or Oracle with scheduled single-actuator drops on all three Hopper actuators.

Same PPO settings, randomization and interaction budget as the wide-range DR / Oracle seed it is
paired with (runs/headroom_2m/wide_gain_mass/<method>/seed_<k>/config.yaml). On each reset, with
probability DROP_PROBABILITY one drop is scheduled (separate random stream, seeded from the reset
seed): actuator uniform over thigh / leg / foot, action index uniform on DROP_STEP_RANGE, and the new
gain is the initial gain of that actuator times a factor uniform on GAIN_MULTIPLIER_RANGE. A drop
happens only if the episode reaches its scheduled index. The Oracle observes the true e, i.e. the
new gain from the first observation after the drop.

After training the run is evaluated on the 50 static wide-range parameter sets (static.csv); drop
tests are run separately by evaluate_actuator_drop.py.

    .venv/Scripts/python.exe scripts/report/train_hopper_actuator_drop.py --repo . --method oracle --seed 1 \\
        --out runs/actuator_drop_training
"""

import argparse
import csv
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from dr_adapt.algos.ppo import PPOConfig, load_checkpoint, save_checkpoint, train
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynamicsRandomizationWrapper, DynParams, RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names
from dr_adapt.eval.evaluate import evaluate_policy, load_param_set

DROP_PROBABILITY = 0.5
DROP_STEP_RANGE = (50, 140)
GAIN_MULTIPLIER_RANGE = (0.2, 0.6)
ACTUATORS = ("thigh_joint", "leg_joint", "foot_joint")


def dynamics_wrapper(env):
    while not isinstance(env, DynamicsRandomizationWrapper):
        env = env.env
    return env


class ActuatorDropTraining(gym.Wrapper):
    """Schedule one drop of a random actuator on a fraction of resets, using a separate random stream."""

    def __init__(self, env):
        super().__init__(env)
        self.dynamics = dynamics_wrapper(env)
        names = actuator_names(env.unwrapped.model)
        self.actuators = [names.index(a) for a in ACTUATORS]
        self.rng = np.random.default_rng()
        self.scheduled = 0
        self.applied = 0
        self.applied_by_actuator = dict.fromkeys(ACTUATORS, 0)
        self.step_index = 0
        self.target = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng([seed, 0xAD0])
        obs, info = self.env.reset(seed=seed, options=options)
        self.step_index = 0
        self.dynamics.change_at_step = None
        self.target = None
        if self.rng.random() < DROP_PROBABILITY:
            k = int(self.rng.integers(len(self.actuators)))
            low, high = DROP_STEP_RANGE
            self.target = ACTUATORS[k]
            self.dynamics.change_at_step = int(self.rng.integers(low, high + 1))
            self.dynamics.change_actuator = self.actuators[k]
            self.dynamics.change_value = (self.dynamics.current.gains[self.actuators[k]]
                                          * self.rng.uniform(*GAIN_MULTIPLIER_RANGE))
            self.scheduled += 1
        return obs, info

    def step(self, action):
        if self.target is not None and self.step_index == self.dynamics.change_at_step:
            self.applied += 1
            self.applied_by_actuator[self.target] += 1
        self.step_index += 1
        return self.env.step(action)


def train_policy(config, output):
    run = config["run"]
    cfg = RandomizationConfig.from_dict(config["randomization"])
    envs = gym.vector.SyncVectorEnv(
        [lambda: ActuatorDropTraining(make_env(run["env_id"], run["method"], cfg))],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    try:
        with (output / "progress.csv").open("w", newline="") as stream:
            writer = None

            def log(row):
                nonlocal writer
                env = envs.envs[0]
                extra = dict(scheduled=env.scheduled, applied=env.applied,
                             **{f"applied_{a}": n for a, n in env.applied_by_actuator.items()})
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=[*row, *extra])
                    writer.writeheader()
                writer.writerow(dict(row, **extra))
                stream.flush()
                if row["iteration"] == 1 or row["iteration"] % 25 == 0:
                    print(f"{run['method']} seed={run['seed']} step={row['global_step']} "
                          f"return={row['episodic_return_mean']:.1f} drops={env.applied} sps={row['sps']}", flush=True)

            agent, norm = train(envs, PPOConfig.from_dict(config["ppo"]), run["total_steps"], run["seed"], log_fn=log)
    finally:
        envs.close()
    meta = dict(method=run["method"], env_id=run["env_id"], seed=run["seed"], total_steps=run["total_steps"],
                randomization=config["randomization"], actuator_drop=config["actuator_drop"])
    save_checkpoint(output / "model.pt", agent, norm, meta)
    np.savez(output / "obs_rms.npz", mean=norm.rms.mean, var=norm.rms.var, count=norm.rms.count)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["dr", "oracle"], required=True)
    parser.add_argument("--seed", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--smoke", action="store_true", help="one PPO rollout, no evaluation")
    args = parser.parse_args()
    baseline = args.repo / "runs/headroom_2m/wide_gain_mass"
    reference = baseline / args.method / f"seed_{args.seed}"
    config = yaml.safe_load((reference / "config.yaml").read_text())
    assert config["run"]["num_envs"] == 1 and config["run"]["seed"] == args.seed
    assert config["run"]["method"] == args.method
    config.pop("provenance", None)
    config["actuator_drop"] = dict(probability=DROP_PROBABILITY, step_range=list(DROP_STEP_RANGE),
                                   multiplier_range=list(GAIN_MULTIPLIER_RANGE), actuators=list(ACTUATORS),
                                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    torch.set_num_threads(config["run"]["torch_threads"])
    torch.use_deterministic_algorithms(config["run"]["torch_deterministic"])
    output = args.out / args.method / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        config["run"]["total_steps"] = config["ppo"]["num_steps"]
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    train_policy(config, output)
    if args.smoke:
        return
    agent, norm, meta = load_checkpoint(output / "model.pt")
    params = [DynParams.from_dict(p) for p in load_param_set(baseline / "eval_params.json")["params"]]
    with torch.inference_mode():
        static = evaluate_policy(agent, norm, meta["env_id"], args.method,
                                 RandomizationConfig.from_dict(meta["randomization"]), params,
                                 config["eval"]["episodes_per_param"], seed=config["eval"]["eval_seed"])
    static.to_csv(output / "static.csv", index=False)
    print(f"{args.method} seed {args.seed}: static return {static['return'].mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
