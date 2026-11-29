"""Linear probes on history representations: probe maths, group splits, and faithful feature capture."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig
from dr_adapt.eval.evaluate import load_param_set
from dr_adapt.eval.probe import collect_run, group_folds, module_hash, probe_feature, select_alpha

ROOT = Path(__file__).resolve().parents[1]


def _synthetic(n_groups=50, per_group=40, d=5, k=8, seed=0):
    rng = np.random.default_rng(seed)
    E_g = rng.uniform(-1, 1, (n_groups, d))
    groups = np.repeat(np.arange(n_groups), per_group)
    t = np.tile(np.arange(50, 50 + per_group), n_groups)
    E = E_g[groups]
    return rng, E, groups, t, k


def test_probe_recovers_linear_features():
    rng, E, groups, t, k = _synthetic()
    A = rng.normal(size=(E.shape[1], k))
    X = E @ A + 0.01 * rng.normal(size=(len(E), k))
    r = probe_feature(X, E, groups, t, t_min=50)
    assert r["r2_mean"] > 0.99 and np.all(r["r2"] > 0.98)
    assert r["n_samples"] == len(E) and r["n_param_sets"] == 50


def test_probe_on_unrelated_features_is_near_zero():
    rng, E, groups, t, k = _synthetic()
    X = rng.normal(size=(len(E), k))                   # independent of e
    r = probe_feature(X, E, groups, t, t_min=50)
    assert r["r2_mean"] < 0.05 and np.all(r["r2"] < 0.1)


def test_group_folds_do_not_leak():
    groups = np.repeat(np.arange(50), 7)
    folds = group_folds(groups, 5, seed=0)
    held = []
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])    # no parameter set in both train and test
        assert len(set(groups[te])) == 10
        held += sorted(set(groups[te]))
    assert sorted(held) == list(range(50))               # every set held out exactly once


def test_alpha_selection_uses_only_training_groups(monkeypatch):
    import dr_adapt.eval.probe as P
    rng, E, groups, t, k = _synthetic()
    X = E @ rng.normal(size=(E.shape[1], k))
    seen = []
    orig = P.group_folds
    monkeypatch.setattr(P, "group_folds", lambda g, n, s=0: (seen.append(set(np.unique(g))), orig(g, n, s))[1])
    P.probe_feature(X, E, groups, t, t_min=50)
    outer_test_sets = [set(np.unique(groups[te])) for _, te in orig(groups, 5, 0)]
    inner = seen[1:]                                      # seen[0] is the outer split
    assert len(inner) == 5
    for inner_groups, test_groups in zip(inner, outer_test_sets):
        assert not inner_groups & test_groups            # alpha is chosen without the held-out sets


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("probe_root")
    _load("make_eval_params").main(["--env-id", "Hopper-v5", "--n", "3", "--out", str(root / "eval_params.json")])
    train, evaluate = _load("train"), _load("evaluate")
    for m in ["history_mlp", "rma"]:
        for s in ["1", "2"]:
            run = train.main(["--method", m, "--env-id", "Hopper-v5", "--seed", s, "--total-steps", "256",
                              "--num-steps", "128", "--rma-phase2-steps", "128", "--out-dir", str(root)])
            evaluate.main(["--run-dir", str(run), "--params", str(root / "eval_params.json"),
                           "--episodes-per-param", "2", "--nominal-episodes", "1"])
    return root


@pytest.mark.parametrize("method,label", [("history_mlp", "hmlp"), ("rma", "rma")])
def test_recorded_features_equal_what_the_policy_used(tiny_root, method, label):
    agent, norm, meta = load_checkpoint(tiny_root / method / "seed_1" / "model.pt")
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    params = [DynParams.from_dict(d) for d in load_param_set(tiny_root / "eval_params.json")["params"]][:2]
    arrays, returns, hashes = collect_run(agent, norm, meta, params, episodes=1, eval_seed=20260923,
                                          rand_cfg=cfg, label=label)
    # independent replay of (param 0, episode 0) with our own hook on the policy MLP input
    seen = []
    base = norm.layout.base_dim
    h = agent.actor_mean[0].register_forward_hook(lambda m, i, o: seen.append(i[0][:, base:].detach().clone()))
    env = make_env(meta["env_id"], method, cfg, mode="fixed", fixed_params=params[0], history_len=50)
    obs, info = env.reset(seed=20260923)
    done = False
    while not done:
        a = agent.act_deterministic(torch.as_tensor(norm(obs[None], update=False)))[0].numpy()
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    h.remove()
    sel = (arrays["param_idx"] == 0) & (arrays["episode"] == 0)
    feat = f"{label}_actor" if method == "history_mlp" else f"{label}_zhat"
    recorded = arrays[feat][sel]
    assert len(recorded) == len(seen) == returns[0]["length"]
    np.testing.assert_array_equal(recorded, torch.cat(seen).numpy())      # bit-identical
    np.testing.assert_allclose(arrays["e"][sel], np.tile(info["dyn_params"], (len(recorded), 1)), rtol=1e-6)
    np.testing.assert_array_equal(arrays["t"][sel], np.arange(len(recorded)))
    if method == "history_mlp":
        assert hashes[0] == hashes[1]                                      # random_enc never modified
        assert arrays["raw_history"].shape[1] == 50 * (norm.layout.step_dim + 1)
        assert arrays["random_enc"].shape[1] == arrays["hmlp_actor"].shape[1] == 8
    else:
        assert hashes is None and set(arrays) == {"param_idx", "episode", "t", "e", "rma_zhat", "rma_raw_history"}
        # rma_raw_history is phi's actual input: identical to history_input(x) on the replayed steps
        env2 = make_env(meta["env_id"], method, cfg, mode="fixed", fixed_params=params[0], history_len=50)
        obs, _ = env2.reset(seed=20260923)
        inputs, done = [], False
        while not done:
            x = torch.as_tensor(norm(obs[None], update=False))
            inputs.append(agent.adapt.history_input(x).flatten(1))
            obs, _, term, trunc, _ = env2.step(agent.act_deterministic(x)[0].numpy())
            done = term or trunc
        np.testing.assert_array_equal(arrays["rma_raw_history"][sel], torch.cat(inputs).numpy())
        assert arrays["rma_raw_history"].shape[1] == 50 * (norm.layout.step_dim + 1)


def test_random_encoder_is_frozen_and_seeded():
    from dr_adapt.eval.probe import make_random_encoder
    from dr_adapt.algos.models import HistoryAgent
    from dr_adapt.envs.factory import obs_layout
    a = HistoryAgent(obs_layout("Hopper-v5", "history_mlp").to_dict(), 3)
    e1, e2, e3 = make_random_encoder(a, 1001), make_random_encoder(a, 1001), make_random_encoder(a, 1002)
    assert module_hash(e1) == module_hash(e2) != module_hash(e3)
    assert all(not p.requires_grad for p in e1.parameters())
    assert str(e1) == str(a.actor_encoder)                                 # same architecture as M2's encoder


def test_probe_script_end_to_end(tiny_root):
    import subprocess
    import sys
    script = str(ROOT / "scripts" / "diagnose" / "probe_history.py")
    out = tiny_root / "analysis" / "probe"
    # run as a real process (multiprocessing workers must be able to import the script)
    r = subprocess.run([sys.executable, script, "--root", str(tiny_root), "--max-params", "3", "--episodes", "2",
                        "--t-min", "0", "--workers", "2", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    checks = pd.read_csv(out / "collect_checks.csv")
    assert (checks["max_abs_length_diff_vs_official_eval"] == 0).all()     # same episodes as the evaluation
    assert (checks["max_abs_return_diff_vs_official_eval"] < 1e-9).all()   # (CSV round-trip rounding only)
    assert checks.loc[checks.method == "history_mlp", "random_enc_unchanged"].astype(bool).all()
    per_seed = pd.read_csv(out / "probe_per_seed.csv")
    assert set(per_seed["feature"]) == {"hmlp_actor", "hmlp_critic", "random_enc", "raw_history", "rma_zhat",
                                        "rma_raw_history"}
    assert {"r2_gain_thigh_joint", "r2_mass", "r2_friction", "r2_mean", "mse_mean", "n_samples"} <= set(per_seed.columns)
    comp = pd.read_csv(out / "probe_comparisons.csv")
    assert list(comp["comparison"]) == ["hmlp_actor - random_enc", "rma_zhat - hmlp_actor",
                                        "raw_history - hmlp_actor", "rma_raw_history - raw_history"]
    for f in ["probe_summary.md", "probe_r2.png", "probe_bins_per_seed.csv", "probe_summary.csv"]:
        assert (out / f).exists(), f
    # fit stage can be re-run from the cached features alone
    r = subprocess.run([sys.executable, script, "--root", str(tiny_root), "--max-params", "3", "--t-min", "0",
                        "--stage", "fit", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]


def _load_diag(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "diagnose" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_labels_for_frozen_variant(tiny_root, tmp_path):
    """A history_mlp_frozen root probed with --label: comparisons use that label's actor feature."""
    import subprocess
    import sys
    train = _load("train")
    root = tmp_path / "frozen_root"
    root.mkdir()
    (root / "eval_params.json").write_text((tiny_root / "eval_params.json").read_text())
    for s in ["1", "2"]:
        train.main(["--method", "history_mlp_frozen", "--env-id", "Hopper-v5", "--seed", s, "--total-steps", "256",
                    "--num-steps", "128", "--out-dir", str(root)])
    out = root / "analysis" / "probe"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "diagnose" / "probe_history.py"), "--root", str(root),
                        "--methods", "history_mlp_frozen", "--label", "hmlp_frozen", "--max-params", "3",
                        "--t-min", "0", "--workers", "2", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    feats = set(pd.read_csv(out / "probe_per_seed.csv")["feature"])
    assert feats == {"hmlp_frozen_actor", "hmlp_frozen_critic", "random_enc", "raw_history"}
    comp = pd.read_csv(out / "probe_comparisons.csv")
    assert list(comp["comparison"]) == ["hmlp_frozen_actor - random_enc", "raw_history - hmlp_frozen_actor"]
