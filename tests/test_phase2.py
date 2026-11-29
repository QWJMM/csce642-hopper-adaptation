"""Phase 2: history window, layout normalizer, M2 / M4 agents, RMA phase 2 and evaluation modes."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from dr_adapt.algos.models import HistoryAgent, HistoryEncoder, RMAAgent
from dr_adapt.algos.normalization import LayoutObsNormalizer
from dr_adapt.algos.ppo import load_checkpoint, save_checkpoint
from dr_adapt.algos.rma import RMAConfig, split_budget, train_adaptation
from dr_adapt.envs.factory import make_env, make_vec_env, obs_layout
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, normalize_params
from dr_adapt.envs.wrappers import HistoryObsWrapper, ObsLayout

CFG = RandomizationConfig()


class CountEnv(gym.Env):
    """obs = [t] (step counter); 1-D action; truncates after `horizon` steps."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (1,), np.float64)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, horizon=100):
        self.horizon = horizon

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0]), {}

    def step(self, action):
        self.t += 1
        return np.array([float(self.t)]), 0.0, False, self.t >= self.horizon, {}


def split(obs, H, base=1, act=1):
    L = ObsLayout(base, act, H)
    return obs[L.base], obs[L.hist].reshape(H, base + act), obs[L.mask]


# ---------------------------------------------------------------------------- history wrapper
def test_history_zero_padding_mask_and_sliding():
    H = 4
    env = HistoryObsWrapper(CountEnv(), H)
    obs, _ = env.reset(seed=0)
    base, hist, mask = split(obs, H)
    assert base[0] == 0 and not hist.any() and not mask.any()          # empty window at t = 0
    actions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for k, a in enumerate(actions):
        obs, *_ = env.step(np.array([a], np.float32))
        base, hist, mask = split(obs, H)
        n = min(k + 1, H)
        assert base[0] == k + 1
        np.testing.assert_array_equal(mask, [0] * (H - n) + [1] * n)    # padding on the OLD side
        assert not hist[: H - n].any()                                   # padded rows are zeros
        # valid rows are (obs_i, action_i) for the n most recent completed steps, oldest first
        expected = [[i, actions[i]] for i in range(k + 1 - n, k + 1)]
        np.testing.assert_allclose(hist[H - n:], expected, rtol=1e-6)


def test_history_cleared_on_reset():
    H = 4
    env = HistoryObsWrapper(CountEnv(), H)
    env.reset(seed=0)
    for _ in range(3):
        env.step(np.array([0.5], np.float32))
    obs, _ = env.reset()
    _, hist, mask = split(obs, H)
    assert not hist.any() and not mask.any()


def test_history_cleared_on_vector_autoreset_and_final_obs_keeps_old_history():
    H, horizon = 5, 3
    envs = gym.vector.SyncVectorEnv([lambda: HistoryObsWrapper(CountEnv(horizon), H)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    envs.reset(seed=0)
    for k in range(horizon):
        obs, _, term, trunc, info = envs.step(np.array([[0.1 * (k + 1)]], np.float32))
    assert trunc[0]
    base, hist, mask = split(obs[0], H)
    assert base[0] == 0 and not hist.any() and not mask.any()            # new episode: empty history
    fbase, fhist, fmask = split(info["final_obs"][0], H)
    assert fbase[0] == horizon
    np.testing.assert_array_equal(fmask, [0, 0, 1, 1, 1])                 # old episode's 3 steps
    np.testing.assert_allclose(fhist[-3:], [[0, 0.1], [1, 0.2], [2, 0.3]], rtol=1e-6)
    obs, *_ = envs.step(np.array([[0.9]], np.float32))                     # history restarts
    _, hist, mask = split(obs[0], H)
    np.testing.assert_array_equal(mask, [0, 0, 0, 0, 1])
    np.testing.assert_allclose(hist[-1], [0, 0.9], rtol=1e-6)


@pytest.mark.parametrize("method", ["history_mlp", "rma"])
def test_real_env_layout_and_clipped_actions(method):
    layout = obs_layout("Hopper-v5", method)
    env = make_env("Hopper-v5", method, CFG)
    assert env.observation_space.shape == (layout.total_dim,)
    obs0, info = env.reset(seed=0)
    assert layout.e_dim == (5 if method == "rma" else 0)
    if method == "rma":
        np.testing.assert_allclose(obs0[layout.e], info["dyn_params"], rtol=1e-6)
    obs1, *_ = env.step(np.array([2.0, -3.0, 0.5], np.float32))            # out of range -> clipped
    last = obs1[layout.hist].reshape(layout.history_len, layout.step_dim)[-1]
    np.testing.assert_allclose(last[: layout.base_dim], obs0[layout.base])
    np.testing.assert_allclose(last[layout.base_dim:], [1.0, -1.0, 0.5])   # executed (clipped) action
    # the history never contains e: only base obs + action per step
    assert layout.step_dim == layout.base_dim + layout.act_dim


# ---------------------------------------------------------------------------- normalizer
def test_layout_normalizer_shares_stats_and_keeps_padding_zero():
    L = ObsLayout(base_dim=2, act_dim=1, history_len=3, e_dim=2)
    norm = LayoutObsNormalizer(L)
    rng = np.random.default_rng(0)
    batch = np.zeros((4, L.total_dim))
    batch[:, L.base] = rng.normal(5.0, 2.0, (4, 2))
    norm(batch, update=True)
    x = np.zeros(L.total_dim)
    x[L.base] = [7.0, 3.0]
    hist = np.zeros((3, 3))
    hist[1:] = [[7.0, 3.0, 0.5], [1.0, 2.0, -0.25]]                       # 1 padded + 2 valid steps
    x[L.hist] = hist.ravel()
    x[L.mask] = [0, 1, 1]
    x[L.e] = [0.3, -0.7]
    y = norm(x, update=False)
    yb, yh = y[L.base], y[L.hist].reshape(3, 3)
    np.testing.assert_allclose(yh[1, :2], yb, rtol=1e-6)                   # same stats for history obs
    assert not yh[0].any()                                                 # padding stays exactly 0
    np.testing.assert_allclose(yh[1:, 2], [0.5, -0.25])                    # actions unchanged
    np.testing.assert_array_equal(y[L.mask], [0, 1, 1])
    np.testing.assert_allclose(y[L.e], [0.3, -0.7], rtol=1e-6)            # e unchanged
    assert norm.rms.mean.shape == (2,)                                     # stats over base obs only


# ---------------------------------------------------------------------------- agents
def _agents(env_id="Hopper-v5"):
    lh, lr = obs_layout(env_id, "history_mlp"), obs_layout(env_id, "rma")
    e_nom = normalize_params(DynParams.nominal(lr.e_dim - 2).to_vector(), CFG)
    torch.manual_seed(0)
    return (HistoryAgent(lh.to_dict(), lh.act_dim), RMAAgent(lr.to_dict(), lr.act_dim, e_nom), lh, lr, e_nom)


def test_m2_and_m4_history_encoders_are_identical():
    m2, m4, lh, lr, _ = _agents()
    n = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
    assert n(m2.actor_encoder) == n(m2.critic_encoder) == n(m4.adapt)
    assert str(m2.actor_encoder) == str(m4.adapt)                          # same layer types / sizes
    assert m2.actor_encoder.conv_impl == m2.critic_encoder.conv_impl == m4.adapt.conv_impl
    x2, x4 = torch.randn(3, lh.total_dim), torch.randn(3, lr.total_dim)
    assert m2.actor_encoder.history_input(x2).shape == m4.adapt.history_input(x4).shape == (3, 50, lh.step_dim + 1)
    assert m2.actor_encoder(x2).shape == m4.adapt(x4).shape == (3, 8)


def test_history_encoder_sees_only_history_and_mask():
    _, m4, _, lr, _ = _agents()
    x = torch.randn(2, lr.total_dim)
    x[:, lr.mask] = 1.0
    y = x.clone()
    y[:, lr.base] += 5.0
    y[:, lr.e] += 5.0
    torch.testing.assert_close(m4.adapt(x), m4.adapt(y))


def _capture_policy_z(agent, base_dim):
    """Record the z-part actually fed to the policy MLP (input of actor_mean's first layer)."""
    seen = []
    hook = agent.actor_mean[0].register_forward_hook(lambda m, inp, out: seen.append(inp[0][:, base_dim:].detach()))
    return seen, hook


def test_rma_eval_modes_feed_the_right_z():
    _, m4, _, lr, e_nom = _agents()
    x = torch.randn(4, lr.total_dim)
    seen, hook = _capture_policy_z(m4, lr.base_dim)
    m4.z_source = "true"
    m4.act_deterministic(x)
    torch.testing.assert_close(seen[-1], m4.mu(x[:, lr.e]))                              # rma_true_z
    m4.z_source = "const"
    m4.act_deterministic(x)
    torch.testing.assert_close(seen[-1], m4.mu(torch.as_tensor(e_nom).expand(4, -1)))    # rma_const_z
    m4.z_source = "hat"
    m4.act_deterministic(x)
    torch.testing.assert_close(seen[-1], m4.adapt(x))                                    # deployment
    hook.remove()
    # deployment output must not depend on e at all
    y = x.clone()
    y[:, lr.e] = -x[:, lr.e]
    torch.testing.assert_close(m4.act_deterministic(x), m4.act_deterministic(y))


def test_checkpoint_roundtrip_phase2_agents(tmp_path):
    m2, m4, lh, lr, _ = _agents()
    for agent, layout in [(m2, lh), (m4, lr)]:
        norm = LayoutObsNormalizer(layout)
        norm(np.random.default_rng(0).normal(size=(5, layout.total_dim)), update=True)
        if agent is m4:
            agent.z_source = "hat"
        save_checkpoint(tmp_path / "m.pt", agent, norm, {"method": "x"})
        a2, n2, _ = load_checkpoint(tmp_path / "m.pt")
        assert type(a2) is type(agent) and isinstance(n2, LayoutObsNormalizer) and n2.layout == layout
        x = torch.as_tensor(norm(np.random.default_rng(1).normal(size=(2, layout.total_dim)), False))
        torch.testing.assert_close(agent.act_deterministic(x), a2.act_deterministic(x))
    assert a2.z_source == "hat"  # RMA loads in deployment mode


# ---------------------------------------------------------------------------- RMA phase 2
def _phase2_setup(seed=0, n_envs=1):
    torch.manual_seed(seed)
    lay = obs_layout("Hopper-v5", "rma")
    agent = RMAAgent(lay.to_dict(), lay.act_dim, normalize_params(DynParams.nominal(3).to_vector(), CFG))
    norm = LayoutObsNormalizer(lay)
    envs = make_vec_env("Hopper-v5", "rma", CFG, n_envs)
    raw, _ = envs.reset(seed=seed)
    norm(raw, update=True)
    return agent, norm, envs, lay


def test_phase2_policy_acts_with_z_hat_not_z():
    agent, norm, envs, lay = _phase2_setup()
    records = []
    orig = agent.policy_input

    def spy(x):
        out = orig(x)
        records.append((out[:, lay.base_dim:].detach().clone(), agent.z_hat(x).detach(), agent.z_true(x).detach()))
        return out

    agent.policy_input = spy
    train_adaptation(envs, agent, norm, RMAConfig(phase2_batch_steps=64, phase2_epochs=1, phase2_minibatch=32),
                     steps=128, seed=0)
    assert len(records) == 128
    for fed, zhat, ztrue in records:
        torch.testing.assert_close(fed, zhat)          # the policy received z_hat = phi(history) ...
        assert not torch.allclose(fed, ztrue)          # ... and not the privileged z = mu(e)
    envs.close()


def test_phase2_freezes_policy_and_trains_only_phi_with_decreasing_mse():
    agent, norm, envs, _ = _phase2_setup()
    before = {k: v.clone() for k, v in agent.state_dict().items()}
    rows = []
    train_adaptation(envs, agent, norm, RMAConfig(phase2_batch_steps=256, phase2_epochs=5, phase2_minibatch=64),
                     steps=768, seed=0, log_fn=rows.append)
    after = agent.state_dict()
    for k in before:
        changed = not torch.equal(before[k], after[k])
        assert changed == k.startswith("adapt."), k    # only phi changes; mu / actor / critic / logstd frozen
    assert [r["phase2_steps"] for r in rows] == [256, 512, 768]
    for r in rows:                                     # the regression loss decreases on every round's data
        assert r["mse_after_update"] < r["mse_before_update"]
    assert agent.z_source == "hat"
    envs.close()


def test_split_budget_matches_other_methods():
    for total, batch, p2 in [(2_000_000, 2048, 500_000), (20_000, 2048, 5_000), (1024, 256, 300)]:
        p1_steps, p2_steps = split_budget(total, batch, p2)
        assert p1_steps + p2_steps == (total // batch) * batch   # == env steps of dr / oracle / history_mlp
        assert p1_steps % batch == 0 and p1_steps > 0 and p2_steps > 0
    assert split_budget(2_000_000, 2048, 500_000) == (1_499_136, 499_712)
    with pytest.raises(ValueError):
        split_budget(4096, 2048, 4096)


@pytest.mark.slow
def test_phase2_generalizes_on_identifiable_setting():
    """Slow: with sampled (non-trivial) actions and DAgger aggregation, held-out z-MSE falls below its
    initial value. (With near-zero actions from an untrained policy, z is not identifiable.)"""
    import torch.nn.functional as F

    agent, norm, envs, lay = _phase2_setup(seed=0, n_envs=4)
    rng = np.random.default_rng(0)
    raw, _ = envs.reset(seed=7)
    for _ in range(500):
        norm(raw, update=True)
        raw, *_ = envs.step(rng.uniform(-1, 1, (4, 3)).astype(np.float32))
    xs = []
    for _ in range(1000):
        x = torch.as_tensor(norm(raw, update=False))
        xs.append(x)
        with torch.no_grad():
            a, *_ = agent.get_action_and_value(x)
        raw, *_ = envs.step(a.numpy())
    X = torch.cat(xs)
    held = lambda: F.mse_loss(agent.adapt(X), agent.z_true(X)).item()  # noqa: E731
    with torch.no_grad():
        start = held()
    train_adaptation(envs, agent, norm, RMAConfig(phase2_batch_steps=2048, phase2_epochs=5, phase2_minibatch=128,
                                                  phase2_action="sample", phase2_buffer_rounds=8),
                     steps=2048 * 12, seed=1)
    with torch.no_grad():
        end = held()
    print(f"held-out z-MSE: start {start:.4f} end {end:.4f}")
    assert end < start


# ---------------------------------------------------------------------------- conv implementation
def test_im2col_conv_matches_native_forward_and_gradients():
    """conv_impl='im2col' computes the same function as torch conv1d (up to float32 rounding)."""
    lay = obs_layout("Hopper-v5", "history_mlp")
    torch.manual_seed(0)
    native = HistoryEncoder(lay, conv_impl="native")
    fast = HistoryEncoder(lay, conv_impl="im2col")
    fast.load_state_dict(native.state_dict())                 # same parameters
    x = torch.randn(64, lay.total_dim)
    x[:, lay.mask] = (torch.rand(64, lay.history_len) > 0.3).float()
    yn, yf = native(x), fast(x)
    torch.testing.assert_close(yf, yn, rtol=1e-5, atol=1e-6)
    (yn ** 2).sum().backward()
    (yf ** 2).sum().backward()
    for (name, pn), (_, pf) in zip(native.named_parameters(), fast.named_parameters()):
        torch.testing.assert_close(pf.grad, pn.grad, rtol=1e-4, atol=1e-5, msg=name)
    assert native.state_dict().keys() == fast.state_dict().keys()  # checkpoints interchangeable


# ---------------------------------------------------------------------------- DAgger buffer
def test_buffer_keeps_only_the_most_recent_rounds():
    from dr_adapt.algos.rma import update_buffer

    buf = []
    for r in range(12):
        buf = update_buffer(buf, r, max_rounds=8)
        assert buf == list(range(max(0, r - 7), r + 1))  # FIFO, at most 8 most recent rounds
    assert update_buffer([1, 2, 3], 4, max_rounds=1) == [4]
    assert RMAConfig().phase2_buffer_rounds == 8


def test_phase2_buffer_size_in_training():
    agent, norm, envs, _ = _phase2_setup()
    rows = []
    train_adaptation(envs, agent, norm, RMAConfig(phase2_batch_steps=32, phase2_epochs=1, phase2_minibatch=32,
                                                  phase2_buffer_rounds=8),
                     steps=32 * 11, seed=0, log_fn=rows.append)
    assert [r["buffer_samples"] for r in rows] == [32 * min(k, 8) for k in range(1, 12)]
    envs.close()


# ---------------------------------------------------------------------------- per-dimension z diagnostics
def test_linear_probe_and_recorder():
    from dr_adapt.eval.zdiag import ZErrorRecorder, fit_linear_probe

    _, m4, _, lr, _ = _agents()
    # make mu an invertible linear map: probe must recover e exactly (R^2 = 1, zero floor)
    with torch.no_grad():
        lin = torch.nn.Linear(lr.e_dim, 8)
        W = torch.randn(8, lr.e_dim)
        lin.weight.copy_(W)
        lin.bias.fill_(0.3)
    m4.mu = torch.nn.Sequential(lin)
    probe = fit_linear_probe(m4, n=2000)
    np.testing.assert_allclose(probe["r2"], 1.0, atol=1e-4)
    names = ["gain_a", "gain_b", "gain_c", "mass", "friction"]
    rec = ZErrorRecorder(m4, names, probe)
    x = torch.randn(1, lr.total_dim)
    x[:, lr.e] = torch.tensor([[0.1, -0.5, 0.9, 0.0, -0.2]])
    row = rec(x)
    z_hat, z = m4.z_pair(x)
    assert row["z_mse"] == pytest.approx(float(((z_hat - z) ** 2).mean()), rel=1e-5)
    for j in range(8):
        assert row[f"z{j}_sq"] == pytest.approx(float((z_hat - z)[0, j] ** 2), rel=1e-5)
    e_hat = z_hat @ probe["A"] + probe["b"]
    for k, name in enumerate(names):
        assert row[f"{name}_sq"] == pytest.approx(float((e_hat[0, k] - x[0, lr.e][k]) ** 2), rel=1e-4, abs=1e-6)
        assert row[f"{name}_probe_floor_sq"] < 1e-6
