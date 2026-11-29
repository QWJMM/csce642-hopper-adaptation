"""Evaluation, statistics, and end-to-end script tests (tiny budgets)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dr_adapt.config import default_config
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, param_bounds
from dr_adapt.eval.evaluate import load_param_set, make_eval_param_set, min_gain_groups, save_param_set
from dr_adapt.eval.plots import iqm, iqm_difference_ci, iqm_with_ci, seed_level_diff

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_config_loads():
    cfg = default_config()
    assert cfg["ppo"]["num_steps"] == 2048 and cfg["randomization"]["gain_range"] == [0.3, 1.3]
    assert cfg["run"]["env_id"] == "HalfCheetah-v5"
    assert cfg["ppo"]["target_kl"] == 0.02  # project default for ALL methods
    assert cfg["run"]["num_envs"] == 1 and cfg["ppo"]["num_steps"] == 2048


def test_eval_param_set_deterministic_and_in_range(tmp_path):
    cfg = RandomizationConfig()
    a = make_eval_param_set("HalfCheetah-v5", cfg, 20, seed=123)
    b = make_eval_param_set("HalfCheetah-v5", cfg, 20, seed=123)
    assert a == b
    assert make_eval_param_set("HalfCheetah-v5", cfg, 20, seed=124) != a
    lo, hi = param_bounds(cfg, 6)
    for d in a["params"]:
        v = DynParams.from_dict(d).to_vector()
        assert np.all(v >= lo) and np.all(v <= hi)
    save_param_set(a, tmp_path / "p.json")
    assert load_param_set(tmp_path / "p.json") == json.loads(json.dumps(a))
    assert len(make_eval_param_set("Hopper-v5", cfg, 3, seed=1)["params"][0]["gains"]) == 3


def test_min_gain_groups():
    ps = {"params": [{"gains": [0.9, 0.4, 1.0]}, {"gains": [0.5, 0.8, 1.2]}, {"gains": [0.49, 1.0, 1.0]}]}
    g = min_gain_groups(ps, 3, threshold=0.5)
    np.testing.assert_array_equal(g["min_gain<0.5"], [True, False, True])
    np.testing.assert_array_equal(g["min_gain>=0.5"], [False, True, False])  # 0.5 goes to ">="
    np.testing.assert_array_equal(min_gain_groups(ps, 2)["min_gain<0.5"], [True, False])  # --max-params case


def test_gap_decision_rule():
    mod = load_script("analyze_gap")
    assert mod.decide(0.1, 5.0, n_min=3, min_seeds=3)[0] is True        # CI above 0, any size
    assert mod.decide(-0.1, 5.0, n_min=3, min_seeds=3)[0] is False      # CI includes 0
    assert mod.decide(-5.0, -0.1, n_min=3, min_seeds=3)[0] is False     # M5 worse: flagged, not a gap
    ok, msg = mod.decide(1.0, 5.0, n_min=2, min_seeds=3)
    assert ok is False and msg.startswith("NO DECISION")


def test_iqm_and_difference_ci():
    x = np.arange(1, 101, dtype=float)[None]  # IQM of 1..100 = mean of 26..75 = 50.5
    assert iqm(x) == pytest.approx(50.5)
    rng = np.random.default_rng(0)
    a = rng.normal(10, 1, (3, 50))
    b = rng.normal(0, 1, (3, 50))
    d, lo, hi = iqm_difference_ci(a, b, reps=300)
    assert lo < d < hi and lo > 5
    d0, lo0, hi0 = iqm_difference_ci(b, rng.normal(0, 1, (3, 50)), reps=300)
    assert lo0 < 0 < hi0
    res = iqm_with_ci({"a": a, "b": b}, reps=200)
    assert res["a"][1] <= res["a"][0] <= res["a"][2]


def test_seed_level_diff_matches_scipy_welch():
    from scipy import stats

    t = np.array([1200.0, 3400.0, 900.0, 2500.0, 1800.0])
    c = np.array([1000.0, 1100.0, 1500.0, 700.0])
    res = seed_level_diff(t, c, reps=5000)
    assert res["diff"] == pytest.approx(t.mean() - c.mean())
    ci = stats.ttest_ind(t, c, equal_var=False).confidence_interval(0.95)
    assert res["t_lo"] == pytest.approx(ci.low) and res["t_hi"] == pytest.approx(ci.high)
    assert res["boot_lo"] < res["diff"] < res["boot_hi"]
    one = seed_level_diff(t[:1], c, reps=100)  # a single seed: t-interval undefined
    assert np.isnan(one["t_lo"]) and np.isnan(one["t_hi"])


def test_hopper_rollouts_contain_terminations():
    """Hopper-v5 ends early when unhealthy; those steps must be marked terminated (not truncated)."""
    import torch

    from dr_adapt.algos.normalization import ObsNormalizer, RewardScaler
    from dr_adapt.algos.ppo import Agent, RolloutCollector, compute_gae
    from dr_adapt.envs.factory import make_vec_env

    torch.manual_seed(0)
    envs = make_vec_env("Hopper-v5", "dr", RandomizationConfig(), num_envs=2)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    col = RolloutCollector(envs, Agent(obs_dim, act_dim), ObsNormalizer(obs_dim), RewardScaler(2, 0.99))
    col.reset(seed=0)
    ro = col.collect(300)
    assert ro.terminated.sum() > 0                        # random policy falls quickly
    assert torch.all(ro.ended[ro.terminated.bool()] == 1)
    lengths = [l for _, l in col.completed_episodes]
    assert lengths and max(lengths) < 1000                 # early termination, not the time limit
    # at terminated steps GAE must ignore next_values completely
    poisoned = ro.next_values.clone()
    poisoned[ro.terminated.bool()] = 1e6
    a1, _ = compute_gae(ro.rewards, ro.values, ro.next_values, ro.terminated, ro.ended, 0.99, 0.95)
    a2, _ = compute_gae(ro.rewards, ro.values, poisoned, ro.terminated, ro.ended, 0.99, 0.95)
    torch.testing.assert_close(a1, a2)
    envs.close()


@pytest.mark.parametrize("env_id", ["HalfCheetah-v5", "Hopper-v5"])
def test_end_to_end_tiny(tmp_path, env_id):
    """train.py -> evaluate.py -> analyze_gap.py for all Phase-1 methods, 2 seeds, tiny budgets."""
    train, evaluate, make_params, analyze = (load_script(n) for n in
                                             ["train", "evaluate", "make_eval_params", "analyze_gap"])
    params = tmp_path / "eval_params.json"
    make_params.main(["--env-id", env_id, "--n", "6", "--out", str(params)])
    for method in ["nominal", "dr", "oracle"]:
        for seed in ["1", "2"]:
            run_dir = train.main(["--method", method, "--env-id", env_id, "--seed", seed, "--total-steps", "128",
                                  "--num-steps", "64", "--num-envs", "2", "--out-dir", str(tmp_path)])
            for f in ["config.yaml", "progress.csv", "model.pt", "obs_rms.npz"]:
                assert (run_dir / f).exists(), f
            evaluate.main(["--run-dir", str(run_dir), "--params", str(params), "--episodes-per-param", "1",
                           "--nominal-episodes", "1"])
            ev = pd.read_csv(run_dir / "eval_train_range.csv")
            assert len(ev) == 6 and (ev["length"] <= 1000).all()
            if env_id == "HalfCheetah-v5":
                assert (ev["length"] == 1000).all()  # no termination in HalfCheetah
    analyze.main(["--root", str(tmp_path), "--reps", "100", "--extra-pairs", "nominal:dr"])
    out = tmp_path / "analysis"
    pairs = pd.read_csv(out / "pairs.csv")
    assert list(pairs["pair"]) == ["nominal-dr"]
    for f in ["learning_curves.png", "return_boxplot.png", "iqm_ci.png", "seed_means.png", "iqm.csv",
              "gap.csv", "group_comparison.csv", "per_seed.csv", "failed_seeds.csv", "seed_level_diff.csv",
              "survival_by_method.csv", "survival_per_seed.csv", "survival_diff.csv", "convergence.csv", "feasibility.csv",
              "gap_summary.md"]:
        assert (out / f).exists(), f
    surv = pd.read_csv(out / "survival_per_seed.csv")
    assert len(surv) == 6 and {"length|all", "fall|all", "return_per_step|nominal"} <= set(surv.columns)
    if env_id == "HalfCheetah-v5":
        assert (surv["fall|all"] == 0).all() and (surv["length|all"] == 1000).all()
    else:  # untrained Hopper falls
        assert (surv["fall|all"] > 0).all() and (surv["length|all"] < 1000).all()
    feas = pd.read_csv(out / "feasibility.csv")
    assert len(feas) == 6 and feas["best_return"].notna().all()
    per_param_best = max(pd.read_csv(tmp_path / m / f"seed_{s}" / "eval_train_range.csv")
                         .groupby("param_idx")["return"].mean().iloc[0]
                         for m in ["nominal", "dr", "oracle"] for s in [1, 2])
    assert feas.loc[0, "best_return"] == pytest.approx(per_param_best)  # max over all methods and seeds
    groups = pd.read_csv(out / "group_comparison.csv")
    assert groups.groupby("group")["n_param_sets"].first().sum() == 6  # every param set in one group
    per_seed = pd.read_csv(out / "per_seed.csv")
    assert len(per_seed) == 6 and set(per_seed["seed"]) == {1, 2}
    assert {"all", "min_gain<0.5", "min_gain>=0.5", "nominal"} <= set(per_seed.columns)
    # per-seed "all" must equal the plain mean of that seed's eval CSV (averaged per param set)
    ev = pd.read_csv(tmp_path / "dr" / "seed_2" / "eval_train_range.csv")
    row = per_seed[(per_seed["method"] == "dr") & (per_seed["seed"] == 2)].iloc[0]
    assert row["all"] == pytest.approx(ev.groupby("param_idx")["return"].mean().mean())
    sld = pd.read_csv(out / "seed_level_diff.csv")
    assert "all" in set(sld["condition"]) and sld["t_lo"].notna().any()  # 2 seeds -> t-interval defined
    summary = (out / "gap_summary.md").read_text()
    assert "NO DECISION: fewer than 5 seeds" in summary              # default min seeds = 5
    assert "use the Welch t-interval" in summary                     # n = 2 < 5 warning
    assert set(sld["preferred_ci"]) == {"welch_t"}


def test_train_cli_overrides_reach_config():
    train = load_script("train")
    cfg = train.build_config(train.parse_args(["--method", "oracle_const", "--num-envs", "8", "--num-steps", "256",
                                               "--target-kl", "0.02"]))
    assert cfg["run"]["method"] == "oracle_const" and cfg["run"]["num_envs"] == 8
    assert cfg["ppo"]["num_steps"] == 256 and cfg["ppo"]["target_kl"] == 0.02
    assert train.build_config(train.parse_args(["--method", "dr"]))["ppo"]["target_kl"] == 0.02
    assert train.build_config(train.parse_args(["--method", "dr", "--target-kl", "none"]))["ppo"]["target_kl"] is None
    with pytest.raises(SystemExit):
        train.parse_args(["--method", "dr", "--target-kl", "-1"])


def test_interaction_ci_and_failed_seeds():
    from dr_adapt.eval.plots import failed_seeds, interaction_ci

    at, ab = np.array([10.0, 12, 14]), np.array([1.0, 2, 3])      # effect on a: +10
    bt, bb = np.array([5.0, 6, 7]), np.array([4.0, 5, 6])          # effect on b: +1
    r = interaction_ci(at, ab, bt, bb, reps=4000)
    assert r["interaction"] == pytest.approx(9.0)
    assert r["boot_lo"] < 9.0 < r["boot_hi"] and r["t_lo"] < 9.0 < r["t_hi"]
    se = np.sqrt(sum(g.var(ddof=1) / 3 for g in (at, ab, bt, bb)))
    assert (r["t_hi"] - r["t_lo"]) / 2 > 1.96 * se  # t quantile with finite dof > normal quantile

    thr, failed = failed_seeds({"dr": {1: 100.0, 2: 200.0, 3: 300.0}, "oracle": {1: 90.0, 2: 99.9, 3: 150.0}})
    assert thr == 100.0 and failed == {"dr": [], "oracle": [1, 2]}


def _fake_root(root: Path, means: dict, params: list):
    """Synthetic gap-test root: every seed gets constant returns equal to its mean."""
    root.mkdir(parents=True)
    (root / "eval_params.json").write_text(json.dumps({"env_id": "HalfCheetah-v5", "params": params}))
    for m, seeds in means.items():
        for s, v in seeds.items():
            d = root / m / f"seed_{s}"
            d.mkdir(parents=True)
            pd.DataFrame({"param_idx": [0, 0, 1, 1], "episode": [0, 1, 0, 1], "return": [v] * 4,
                          "length": [1000] * 4}).to_csv(d / "eval_train_range.csv", index=False)
            pd.DataFrame({"param_idx": [0], "episode": [0], "return": [v + 1], "length": [1000]}).to_csv(
                d / "eval_nominal.csv", index=False)


def test_analyze_gap_imports_methods_from_other_roots(tmp_path):
    analyze = load_script("analyze_gap")
    params = [{"gains": [0.4] * 6, "mass_scale": 1.0, "friction_scale": 1.0},
              {"gains": [1.0] * 6, "mass_scale": 1.0, "friction_scale": 1.0}]
    _fake_root(tmp_path / "main", {"dr": {1: 900.0, 2: 1000.0, 3: 1100.0}, "rma": {1: 1300.0, 2: 1400.0, 3: 1500.0}},
               params)
    _fake_root(tmp_path / "variant", {"history_mlp": {1: 950.0, 2: 1050.0, 3: 1250.0}}, params)
    diag = tmp_path / "variant" / "analysis" / "diagnostics"
    diag.mkdir(parents=True)
    pd.DataFrame([{"metric": "return", "comparison": "normal - zero", "mean_diff": 12.0, "paired_t_lo": -1.0,
                   "paired_t_hi": 25.0, "seeds_normal_better": 2, "n_seeds": 3}]).to_csv(
        diag / "history_mlp_history_ablation_paired.csv", index=False)
    out = tmp_path / "combined"
    analyze.main(["--root", str(tmp_path / "main"), "--out", str(out), "--methods", "dr", "rma", "hm_var",
                  "--import", f"hm_var={tmp_path / 'variant' / 'history_mlp'}",
                  "--extra-pairs", "hm_var:dr", "rma:hm_var", "--reps", "100"])
    assert list(pd.read_csv(out / "iqm.csv")["method"]) == ["dr", "rma", "hm_var"]
    pairs = pd.read_csv(out / "phase2_pairs.csv")
    assert {"hm_var-dr", "rma-hm_var"} <= set(pairs["pair"])
    row = pairs[(pairs["pair"] == "rma-hm_var") & (pairs["metric"] == "return")].iloc[0]
    assert row["diff"] == pytest.approx(1400.0 - 1083.3333, abs=1e-3)
    abl = pd.read_csv(out / "history_ablation_summary.csv")
    assert list(abl["method"]) == ["hm_var"] and abl["mean_diff"].iloc[0] == 12.0
    assert not (tmp_path / "main" / "analysis").exists()          # --out: the main root is not touched
    # a root with a different evaluation set is refused
    _fake_root(tmp_path / "other", {"history_mlp": {1: 1.0}}, [{**params[0], "mass_scale": 0.9}, params[1]])
    with pytest.raises(SystemExit):
        analyze.main(["--root", str(tmp_path / "main"), "--out", str(out), "--methods", "dr", "x",
                      "--import", f"x={tmp_path / 'other' / 'history_mlp'}"])
