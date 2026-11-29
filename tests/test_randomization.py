import gymnasium as gym
import numpy as np
import pytest

from dr_adapt.envs.randomization import (DynamicsRandomizationWrapper, DynParams, RandomizationConfig,
                                         normalize_params, param_bounds)

CFG = RandomizationConfig()
ENV_IDS = ["HalfCheetah-v5", "Hopper-v5"]


def make(env_id="HalfCheetah-v5", **kw):
    return DynamicsRandomizationWrapper(gym.make(env_id), CFG, **kw)


def rollout(env, actions, seed):
    obs, _ = env.reset(seed=seed)
    traj = [obs]
    for a in actions:
        obs, _, term, trunc, _ = env.step(a)
        traj.append(obs)
        if term or trunc:
            break
    return np.array(traj)


def fixed_actions(env, n=60, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (n, env.action_space.shape[0])).astype(np.float32)


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_sampling_is_reproducible_per_seed(env_id):
    a, b = make(env_id), make(env_id)
    _, ia = a.reset(seed=3)
    _, ib = b.reset(seed=3)
    np.testing.assert_array_equal(ia["dyn_params_raw"], ib["dyn_params_raw"])
    # the stream continues identically across later (unseeded) resets, as in autoreset
    for _ in range(3):
        np.testing.assert_array_equal(a.reset()[1]["dyn_params_raw"], b.reset()[1]["dyn_params_raw"])
    _, ic = make(env_id).reset(seed=4)
    assert not np.allclose(ia["dyn_params_raw"], ic["dyn_params_raw"])


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_samples_within_configured_ranges(env_id):
    env = make(env_id)
    lo, hi = param_bounds(CFG, env.nu)
    env.reset(seed=0)
    for _ in range(200):
        _, info = env.reset()
        raw = info["dyn_params_raw"]
        assert np.all(raw >= lo) and np.all(raw <= hi)
        assert np.all(info["dyn_params"] >= -1) and np.all(info["dyn_params"] <= 1)


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_no_drift_after_many_resets(env_id):
    """Randomization is computed from nominal copies, so values never accumulate."""
    fresh = gym.make(env_id).unwrapped.model
    env = make(env_id)
    env.reset(seed=0)
    for _ in range(50):
        env.reset()
        env.step(env.action_space.sample())
    # switch to nominal parameters: the model must equal a freshly constructed one exactly
    env.mode = "nominal"
    env.reset()
    m = env.unwrapped.model
    for field in ["actuator_gear", "body_mass", "body_inertia", "geom_friction", "body_subtreemass"]:
        np.testing.assert_array_equal(getattr(m, field), getattr(fresh, field), err_msg=field)


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_mass_and_inertia_scaled_by_same_ratio(env_id):
    fresh = gym.make(env_id).unwrapped.model
    p = DynParams(gains=np.ones(fresh.nu), mass_scale=1.23, friction_scale=1.0)
    env = make(env_id, mode="fixed", fixed_params=p)
    env.reset(seed=0)
    m = env.unwrapped.model
    pos = fresh.body_mass > 0  # the world body has zero mass
    np.testing.assert_allclose(m.body_mass[pos] / fresh.body_mass[pos], 1.23)
    nz = fresh.body_inertia > 0
    np.testing.assert_allclose(m.body_inertia[nz] / fresh.body_inertia[nz], 1.23)
    # derived constant refreshed by mj_setConst
    np.testing.assert_allclose(m.body_subtreemass[0], 1.23 * fresh.body_subtreemass[0])


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_fixed_mode_uses_given_params_exactly(env_id):
    fresh = gym.make(env_id).unwrapped.model
    nu = fresh.nu
    gains = np.linspace(0.4, 1.2, nu)
    p = DynParams(gains=gains, mass_scale=0.8, friction_scale=1.4)
    env = make(env_id, mode="fixed", fixed_params=p)
    _, info = env.reset(seed=5)
    m = env.unwrapped.model
    np.testing.assert_array_equal(info["dyn_params_raw"], p.to_vector())
    np.testing.assert_allclose(m.actuator_gear, fresh.actuator_gear * gains[:, None])
    np.testing.assert_allclose(m.geom_friction[:, 0], fresh.geom_friction[:, 0] * 1.4)
    np.testing.assert_array_equal(m.geom_friction[:, 1:], fresh.geom_friction[:, 1:])  # untouched
    np.testing.assert_allclose(info["dyn_params"], normalize_params(p.to_vector(), CFG))
    # again after another reset (fixed mode must not resample)
    _, info2 = env.reset()
    np.testing.assert_array_equal(info2["dyn_params_raw"], p.to_vector())


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_gain_changes_the_simulated_trajectory(env_id):
    """Parameters really take effect: same init state + same actions, gain 0.3 vs 1.3 differ."""
    nu = gym.make(env_id).unwrapped.model.nu
    lo = make(env_id, mode="fixed", fixed_params=DynParams(gains=np.full(nu, 0.3)))
    hi = make(env_id, mode="fixed", fixed_params=DynParams(gains=np.full(nu, 1.3)))
    actions = fixed_actions(lo, n=30)
    t_lo, t_hi = rollout(lo, actions, seed=0), rollout(hi, actions, seed=0)
    np.testing.assert_array_equal(t_lo[0], t_hi[0])  # identical initial state
    n = min(len(t_lo), len(t_hi))
    assert np.max(np.abs(t_lo[:n] - t_hi[:n])) > 0.5


def test_mass_and_friction_change_the_trajectory():
    nu = gym.make("HalfCheetah-v5").unwrapped.model.nu
    base = make(mode="fixed", fixed_params=DynParams(gains=np.ones(nu)))
    heavy = make(mode="fixed", fixed_params=DynParams(gains=np.ones(nu), mass_scale=1.3))
    slippery = make(mode="fixed", fixed_params=DynParams(gains=np.ones(nu), friction_scale=0.5))
    actions = fixed_actions(base, n=100)
    t0 = rollout(base, actions, 0)
    assert np.max(np.abs(t0 - rollout(heavy, actions, 0))) > 0.1
    assert np.max(np.abs(t0 - rollout(slippery, actions, 0))) > 1e-3


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_change_at_step(env_id):
    nu = gym.make(env_id).unwrapped.model.nu
    p = DynParams(gains=np.ones(nu))
    k = 10
    plain = make(env_id, mode="fixed", fixed_params=p)
    changed = make(env_id, mode="fixed", fixed_params=p, change_at_step=k, change_actuator=0, change_value=0.1)
    actions = fixed_actions(plain, n=40)
    obs_p, _ = plain.reset(seed=1)
    obs_c, info_c = changed.reset(seed=1)
    traj_p, traj_c, infos = [obs_p], [obs_c], [info_c]
    for a in actions:
        traj_p.append(plain.step(a)[0])
        o, _, _, _, info = changed.step(a)
        traj_c.append(o)
        infos.append(info)
    traj_p, traj_c = np.array(traj_p), np.array(traj_c)
    # observations 0..k are produced by the first k actions -> unaffected
    np.testing.assert_array_equal(traj_p[: k + 1], traj_c[: k + 1])
    # action k is executed with the new gain -> later observations differ
    assert np.max(np.abs(traj_p[k + 1:] - traj_c[k + 1:])) > 1e-3
    # info reports the change from step k onward
    assert infos[k]["dyn_params_raw"][0] == 1.0
    assert infos[k + 1]["dyn_params_raw"][0] == 0.1
    fresh = gym.make(env_id).unwrapped.model
    np.testing.assert_allclose(changed.unwrapped.model.actuator_gear[0], fresh.actuator_gear[0] * 0.1)
    # the next episode starts again from the configured (unchanged) parameters
    _, info = changed.reset()
    assert info["dyn_params_raw"][0] == 1.0
    np.testing.assert_allclose(changed.unwrapped.model.actuator_gear, fresh.actuator_gear)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        make(mode="bogus")
    with pytest.raises(ValueError):
        make(mode="fixed")
    with pytest.raises(ValueError):
        make(change_at_step=5)
