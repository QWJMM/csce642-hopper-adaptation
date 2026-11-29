import gymnasium as gym
import numpy as np

from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynamicsRandomizationWrapper, DynParams, RandomizationConfig
from dr_adapt.envs.wrappers import OracleObsWrapper

CFG = RandomizationConfig()


def test_obs_dim_and_values_match_info():
    base = gym.make("HalfCheetah-v5")
    base_dim = base.observation_space.shape[0]
    env = OracleObsWrapper(DynamicsRandomizationWrapper(gym.make("HalfCheetah-v5"), CFG, mode="train"))
    e_dim = base.unwrapped.model.nu + 2
    assert env.observation_space.shape == (base_dim + e_dim,)

    obs, info = env.reset(seed=0)
    assert obs.shape == (base_dim + e_dim,)
    np.testing.assert_allclose(obs[base_dim:], info["dyn_params"], rtol=1e-6)
    for _ in range(5):
        obs, *_, info = env.step(env.action_space.sample())
        np.testing.assert_allclose(obs[base_dim:], info["dyn_params"], rtol=1e-6)
    # a new episode shows the newly sampled parameters
    obs2, info2 = env.reset()
    np.testing.assert_allclose(obs2[base_dim:], info2["dyn_params"], rtol=1e-6)
    assert not np.allclose(obs[base_dim:], obs2[base_dim:])


def test_oracle_sees_mid_episode_change():
    nu = gym.make("HalfCheetah-v5").unwrapped.model.nu
    env = make_env("HalfCheetah-v5", "oracle", CFG, mode="fixed", fixed_params=DynParams(np.ones(nu)),
                   change_at_step=3, change_actuator=2, change_value=0.3)
    obs, _ = env.reset(seed=0)
    base_dim = obs.shape[0] - (nu + 2)
    for t in range(5):
        obs, *_, info = env.step(np.zeros(nu, np.float32))
    np.testing.assert_allclose(obs[base_dim:], info["dyn_params"], rtol=1e-6)
    assert info["dyn_params_raw"][2] == 0.3


def test_non_oracle_methods_keep_original_obs():
    base_dim = gym.make("HalfCheetah-v5").observation_space.shape[0]
    for method in ["nominal", "dr"]:
        env = make_env("HalfCheetah-v5", method, CFG)
        assert env.observation_space.shape == (base_dim,)
        assert env.reset(seed=0)[0].shape == (base_dim,)


def test_oracle_const_appends_constant_nominal_e():
    """oracle_const: same obs dimension as the Oracle, e-part always the nominal e, while the
    physics is still randomized every episode (including after vector autoreset)."""
    from dr_adapt.envs.factory import make_vec_env
    from dr_adapt.envs.randomization import normalize_params

    nu = gym.make("HalfCheetah-v5").unwrapped.model.nu
    nominal_e = normalize_params(DynParams.nominal(nu).to_vector(), CFG)
    oracle = make_env("HalfCheetah-v5", "oracle", CFG)
    const = make_env("HalfCheetah-v5", "oracle_const", CFG)
    assert const.observation_space.shape == oracle.observation_space.shape

    envs = make_vec_env("Hopper-v5", "oracle_const", CFG, num_envs=2)  # Hopper: frequent resets
    k = gym.make("Hopper-v5").unwrapped.model.nu + 2
    nominal_e_h = normalize_params(DynParams.nominal(k - 2).to_vector(), CFG)
    obs, _ = envs.reset(seed=0)
    raws = set()
    for _ in range(300):
        obs, _, term, trunc, _ = envs.step(np.random.default_rng(0).uniform(-1, 1, (2, k - 2)).astype(np.float32))
        np.testing.assert_allclose(obs[:, -k:], np.tile(nominal_e_h, (2, 1)), rtol=1e-6)
        for i in range(2):
            raws.add(tuple(envs.envs[i].unwrapped.model.actuator_gear[:, 0].round(6)))
    assert len(raws) > 2  # physics really changed across episodes
    envs.close()

    # mid-episode change: physics changes, the appended vector does not
    env = make_env("HalfCheetah-v5", "oracle_const", CFG, mode="fixed", fixed_params=DynParams(np.ones(nu)),
                   change_at_step=2, change_actuator=0, change_value=0.3)
    obs, _ = env.reset(seed=0)
    for _ in range(4):
        obs, *_, info = env.step(np.zeros(nu, np.float32))
    assert info["dyn_params_raw"][0] == 0.3
    np.testing.assert_allclose(obs[-(nu + 2):], nominal_e, rtol=1e-6)
