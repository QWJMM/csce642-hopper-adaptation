"""Oracle alignment: the e-part of every observation must match the physics that is ACTUALLY
active in the MuJoCo model, on the real training and evaluation code paths.

The "effective" parameters are recomputed from the model fields (actuator_gear, body_mass,
body_inertia, geom_friction) divided by a freshly constructed nominal model, then normalized with
the training ranges. This is independent of the wrapper's own bookkeeping (self.current / info),
so it would catch ordering mistakes (e.g. gains vs mass vs friction) or stale values.
"""

import gymnasium as gym
import numpy as np
import pytest
import torch

from dr_adapt.algos.normalization import ObsNormalizer, RewardScaler
from dr_adapt.algos.ppo import Agent, RolloutCollector
from dr_adapt.envs.factory import make_env, make_vec_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, normalize_params
from dr_adapt.eval.evaluate import load_param_set, make_eval_param_set, save_param_set

CFG = RandomizationConfig()


def effective_e(model, nominal) -> np.ndarray:
    """Normalized e recomputed from the live MuJoCo model (independent of wrapper bookkeeping)."""
    gains = model.actuator_gear[:, 0] / nominal.actuator_gear[:, 0]
    body = int(np.argmax(nominal.body_mass))  # any body with nonzero mass
    mass = model.body_mass[body] / nominal.body_mass[body]
    # inertia must use the same ratio as mass (sanity: otherwise the physics != e)
    np.testing.assert_allclose(model.body_inertia[body] / nominal.body_inertia[body], mass, rtol=1e-12)
    fric = model.geom_friction[0, 0] / nominal.geom_friction[0, 0]
    np.testing.assert_allclose(model.geom_friction[:, 0] / nominal.geom_friction[:, 0], fric, rtol=1e-12)
    return normalize_params(np.concatenate([gains, [mass, fric]]), CFG)


@pytest.mark.parametrize("env_id,steps", [("HalfCheetah-v5", 2300), ("Hopper-v5", 400)])
def test_vector_env_training_path_alignment(env_id, steps):
    """make_vec_env (same as train.py), SAME_STEP autoreset, random actions.

    At EVERY step and for every sub-env:
      * obs e-part == e of the model that will simulate the NEXT transition
        (after an autoreset, that is the NEW episode's model);
      * at episode ends, final_obs e-part == e of the episode that just ended;
      * e is constant within an episode and changes across episodes.
    """
    nominal = gym.make(env_id).unwrapped.model
    n_envs = 2
    envs = make_vec_env(env_id, "oracle", CFG, n_envs)
    obs, _ = envs.reset(seed=0)
    k = nominal.nu + 2
    models = [envs.envs[i].unwrapped.model for i in range(n_envs)]
    for i in range(n_envs):
        np.testing.assert_allclose(obs[i, -k:], effective_e(models[i], nominal), rtol=1e-6, atol=1e-6)
    prev_e = obs[:, -k:].copy()
    rng = np.random.default_rng(0)
    n_ends = 0
    for _ in range(steps):
        obs, _, term, trunc, info = envs.step(rng.uniform(-1, 1, (n_envs, nominal.nu)).astype(np.float32))
        for i in range(n_envs):
            live = effective_e(models[i], nominal)
            np.testing.assert_allclose(obs[i, -k:], live, rtol=1e-6, atol=1e-6)
            if term[i] or trunc[i]:
                n_ends += 1
                final_e = info["final_obs"][i][-k:]
                np.testing.assert_allclose(final_e, prev_e[i], rtol=1e-6)  # old episode's e
                assert not np.allclose(obs[i, -k:], final_e)                # new episode, new e
            else:
                np.testing.assert_array_equal(obs[i, -k:], prev_e[i])       # constant within episode
        prev_e = obs[:, -k:].copy()
    assert n_ends >= 2, "test must cross at least two episode boundaries"
    envs.close()


def test_rollout_collector_alignment():
    """Same check through RolloutCollector (the object train() uses), normalization disabled so the
    stored observations are raw. Uses Hopper for frequent autoresets."""
    env_id = "Hopper-v5"
    nominal = gym.make(env_id).unwrapped.model
    k = nominal.nu + 2
    envs = make_vec_env(env_id, "oracle", CFG, 2)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    torch.manual_seed(0)
    col = RolloutCollector(envs, Agent(obs_dim, act_dim), ObsNormalizer(obs_dim, enabled=False),
                           RewardScaler(2, 0.99, enabled=False))
    col.reset(seed=3)
    ro = col.collect(300)
    e = ro.obs[:, :, -k:].numpy()
    ended = ro.ended.numpy().astype(bool)
    assert ended.sum() >= 4
    for t in range(1, e.shape[0]):
        for i in range(2):
            if ended[t - 1, i]:
                assert not np.allclose(e[t, i], e[t - 1, i])   # new episode starts with new e
            else:
                np.testing.assert_array_equal(e[t, i], e[t - 1, i])
    # the last stored obs corresponds to the live model state
    for i in range(2):
        live = effective_e(envs.envs[i].unwrapped.model, nominal)
        np.testing.assert_allclose(col._next_obs[i, -k:], live, rtol=1e-6, atol=1e-6)
    envs.close()


def test_eval_fixed_mode_alignment_from_json(tmp_path):
    """Evaluation path: params loaded from eval_params.json -> make_env(mode='fixed') ->
    obs e-part == normalized JSON params == live model, and gains keep their actuator order."""
    env_id = "HalfCheetah-v5"
    nominal = gym.make(env_id).unwrapped.model
    k = nominal.nu + 2
    save_param_set(make_eval_param_set(env_id, CFG, 5, seed=11), tmp_path / "p.json")
    for d in load_param_set(tmp_path / "p.json")["params"]:
        p = DynParams.from_dict(d)
        env = make_env(env_id, "oracle", CFG, mode="fixed", fixed_params=p)
        obs, _ = env.reset(seed=0)
        expected = normalize_params(np.array(d["gains"] + [d["mass_scale"], d["friction_scale"]]), CFG)
        live = effective_e(env.unwrapped.model, nominal)
        np.testing.assert_allclose(obs[-k:], expected, rtol=1e-6)
        np.testing.assert_allclose(live, expected, rtol=1e-6)
        # actuator order: gear row j must be scaled by gains[j]
        np.testing.assert_allclose(env.unwrapped.model.actuator_gear[:, 0],
                                   nominal.actuator_gear[:, 0] * np.array(d["gains"]))
        for _ in range(3):
            obs, *_ = env.step(env.action_space.sample())
            np.testing.assert_allclose(obs[-k:], expected, rtol=1e-6)
        env.close()


def test_train_and_eval_use_same_e_layout():
    """Same physical params give the identical e vector in train mode (sampled) and fixed mode."""
    env_id = "HalfCheetah-v5"
    train_env = make_env(env_id, "oracle", CFG)  # mode='train'
    _, info = train_env.reset(seed=5)
    raw = info["dyn_params_raw"]
    fixed_env = make_env(env_id, "oracle", CFG, mode="fixed", fixed_params=DynParams.from_vector(raw))
    obs_f, info_f = fixed_env.reset(seed=5)
    obs_t, _ = make_env(env_id, "oracle", CFG).reset(seed=5)
    np.testing.assert_array_equal(info_f["dyn_params"], info["dyn_params"])
    np.testing.assert_array_equal(obs_f, obs_t)  # same physics + same seed -> same full observation
