import gymnasium as gym
import numpy as np
import pytest
import torch

from dr_adapt.algos.normalization import ObsNormalizer, RewardScaler, RunningMeanStd
from dr_adapt.algos.ppo import Agent, PPOConfig, compute_gae, load_checkpoint, save_checkpoint, train


def t(x):
    return torch.tensor(x, dtype=torch.float32)[:, None]  # (T,) -> (T, 1 env)


# ---------------------------------------------------------------- GAE, worked by hand
# gamma = 0.5, lambda = 0.5 so gamma * lambda = 0.25. Three steps, one env.
G, L = 0.5, 0.5
R = [1.0, 2.0, 3.0]
V = [0.5, 1.0, 1.5]


def test_gae_no_episode_end():
    # next_values: V(s1)=1.0, V(s2)=1.5, bootstrap V(s3)=2.0
    adv, ret = compute_gae(t(R), t(V), t([1.0, 1.5, 2.0]), t([0, 0, 0]), t([0, 0, 0]), G, L)
    # deltas: d2 = 3 + 0.5*2.0 - 1.5 = 2.5
    #         d1 = 2 + 0.5*1.5 - 1.0 = 1.75
    #         d0 = 1 + 0.5*1.0 - 0.5 = 1.0
    # A2 = 2.5 ; A1 = 1.75 + 0.25*2.5 = 2.375 ; A0 = 1.0 + 0.25*2.375 = 1.59375
    np.testing.assert_allclose(adv[:, 0], [1.59375, 2.375, 2.5])
    np.testing.assert_allclose(ret[:, 0], [2.09375, 3.375, 4.0])


def test_gae_terminated_in_middle():
    # Episode TERMINATES after step 1; step 2 belongs to a new episode.
    # next_values[1] is irrelevant (masked by terminated) -> set to a huge number to prove it.
    adv, _ = compute_gae(t(R), t(V), t([1.0, 999.0, 2.0]), t([0, 1, 0]), t([0, 1, 0]), G, L)
    # d2 = 2.5 (as above); d1 = 2 + 0 - 1.0 = 1.0 ; d0 = 1.0
    # A2 = 2.5 ; A1 = 1.0 (recursion cut) ; A0 = 1.0 + 0.25*1.0 = 1.25
    np.testing.assert_allclose(adv[:, 0], [1.25, 1.0, 2.5])


def test_gae_truncated_in_middle():
    # Episode is TRUNCATED after step 1: bootstrap from V(final_obs) = 4.0, but don't chain.
    adv, _ = compute_gae(t(R), t(V), t([1.0, 4.0, 2.0]), t([0, 0, 0]), t([0, 1, 0]), G, L)
    # d1 = 2 + 0.5*4.0 - 1.0 = 3.0 ; A2 = 2.5 ; A1 = 3.0 ; A0 = 1.0 + 0.25*3.0 = 1.75
    np.testing.assert_allclose(adv[:, 0], [1.75, 3.0, 2.5])


def test_gae_truncation_differs_from_termination():
    common = (t(R), t(V), t([1.0, 4.0, 2.0]))
    a_term, _ = compute_gae(*common, t([0, 1, 0]), t([0, 1, 0]), G, L)
    a_trunc, _ = compute_gae(*common, t([0, 0, 0]), t([0, 1, 0]), G, L)
    assert a_trunc[1, 0] - a_term[1, 0] == pytest.approx(G * 4.0)


# ---------------------------------------------------------------- normalization
def test_running_mean_std_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, (1000, 4))
    rms = RunningMeanStd(shape=(4,), epsilon=0.0)
    rms.count = 0.0
    for chunk in np.array_split(data, 7):
        if rms.count == 0:
            rms.mean, rms.var, rms.count = chunk.mean(0), chunk.var(0), len(chunk)
        else:
            rms.update(chunk)
    np.testing.assert_allclose(rms.mean, data.mean(0), rtol=1e-10)
    np.testing.assert_allclose(rms.var, data.var(0), rtol=1e-10)


def test_obs_normalizer_freeze():
    norm = ObsNormalizer(2)
    norm(np.array([[1.0, 2.0], [3.0, 4.0]]), update=True)
    state = norm.rms.state_dict()
    norm(np.array([[100.0, 100.0]]), update=False)
    np.testing.assert_array_equal(norm.rms.mean, state["mean"])
    assert norm.rms.count == state["count"]


def test_reward_scaler_resets_return_on_episode_end():
    rs = RewardScaler(2, gamma=0.9)
    rs(np.array([1.0, 1.0]), ended=np.array([False, True]))
    np.testing.assert_allclose(rs.returns, [1.0, 0.0])


# ---------------------------------------------------------------- agent / checkpoint
def test_agent_logprob_consistency():
    torch.manual_seed(0)
    agent = Agent(5, 3)
    x = torch.randn(8, 5)
    a, lp, ent, v = agent.get_action_and_value(x)
    _, lp2, _, _ = agent.get_action_and_value(x, a)
    torch.testing.assert_close(lp, lp2)
    assert a.shape == (8, 3) and v.shape == (8, 1) and ent.shape == (8,)


def test_checkpoint_roundtrip(tmp_path):
    agent = Agent(4, 2)
    norm = ObsNormalizer(4)
    norm(np.random.default_rng(0).normal(size=(10, 4)), update=True)
    save_checkpoint(tmp_path / "m.pt", agent, norm, {"method": "dr"})
    agent2, norm2, meta = load_checkpoint(tmp_path / "m.pt")
    x = np.ones((1, 4))
    torch.testing.assert_close(agent.act_deterministic(torch.as_tensor(norm(x, False))),
                               agent2.act_deterministic(torch.as_tensor(norm2(x, False))))
    assert meta == {"method": "dr"}


def test_train_runs_and_logs():
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("Pendulum-v1")] * 2,
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    rows = []
    cfg = PPOConfig(num_steps=128, num_minibatches=4, update_epochs=2)
    agent, _ = train(envs, cfg, total_steps=512, seed=0, log_fn=rows.append)
    assert [r["global_step"] for r in rows] == [256, 512]
    assert all(np.isfinite(r["value_loss"]) for r in rows)


def test_target_kl_stops_update_epochs_early():
    """With a tiny target_kl, ppo_update must stop after the first epoch (CleanRL semantics: the
    check uses the last minibatch's approx_kl at the end of each epoch)."""
    from dr_adapt.algos.ppo import Rollout, ppo_update

    torch.manual_seed(0)
    T, N, obs_dim, act_dim = 64, 1, 3, 2
    agent = Agent(obs_dim, act_dim)
    obs = torch.randn(T, N, obs_dim)
    with torch.no_grad():
        act, lp, _, v = agent.get_action_and_value(obs.reshape(-1, obs_dim))
    z = torch.zeros(T, N)
    ro = Rollout(obs, act.reshape(T, N, act_dim), lp.reshape(T, N), v.reshape(T, N), torch.randn(T, N),
                 z, z, torch.zeros(T, N))
    adv, ret = torch.randn(T, N), torch.randn(T, N)

    def count_steps(target_kl):
        a = Agent(obs_dim, act_dim)
        a.load_state_dict(agent.state_dict())
        opt = torch.optim.Adam(a.parameters(), lr=1e-2)
        calls = {"n": 0}
        orig = opt.step
        opt.step = lambda *args, **kw: (calls.__setitem__("n", calls["n"] + 1), orig(*args, **kw))[1]
        cfg = PPOConfig(num_minibatches=4, update_epochs=10, target_kl=target_kl)
        ppo_update(a, opt, cfg, ro, adv, ret, np.random.default_rng(0))
        return calls["n"]

    assert count_steps(None) == 10 * 4
    assert count_steps(1e-12) == 4  # exactly one epoch of 4 minibatches


def test_training_is_reproducible_with_same_seed():
    """Same seed -> identical weights, logs, and normalization stats (HalfCheetah + DR)."""
    from dr_adapt.envs.factory import make_vec_env
    from dr_adapt.envs.randomization import RandomizationConfig

    def run(seed):
        envs = make_vec_env("HalfCheetah-v5", "dr", RandomizationConfig(), num_envs=2)
        rows = []
        agent, norm = train(envs, PPOConfig(num_steps=128, num_minibatches=4, update_epochs=2),
                            total_steps=512, seed=seed, log_fn=rows.append)
        return agent.state_dict(), norm.rms.mean, [r["value_loss"] for r in rows]

    (w1, m1, l1), (w2, m2, l2), (w3, _, _) = run(7), run(7), run(8)
    for k in w1:
        torch.testing.assert_close(w1[k], w2[k], rtol=0, atol=0)
    np.testing.assert_array_equal(m1, m2)
    assert l1 == l2
    assert any(not torch.equal(w1[k], w3[k]) for k in w1)


@pytest.mark.slow
def test_pendulum_learning_improves():
    """Smoke test: PPO should clearly improve on Pendulum within 100k steps."""
    torch.manual_seed(0)
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("Pendulum-v1")] * 4,
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    rows = []
    cfg = PPOConfig(num_steps=1024, gamma=0.9, gae_lambda=0.95, num_minibatches=32, update_epochs=10,
                    learning_rate=1e-3, ent_coef=0.0)
    train(envs, cfg, total_steps=100_000, seed=0, log_fn=rows.append)
    first = np.nanmean([r["episodic_return_mean"] for r in rows[:3]])
    last = np.nanmean([r["episodic_return_mean"] for r in rows[-3:]])
    print(f"pendulum first={first:.1f} last={last:.1f}")
    assert last > first + 300
