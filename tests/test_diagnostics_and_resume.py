"""Survival / convergence diagnostics and resuming gap tests (skip completed runs)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dr_adapt.eval.diagnostics import convergence_stats, feasibility_table, one_sample_t, per_param_survival

ROOT = Path(__file__).resolve().parents[1]


def test_per_param_survival():
    df = pd.DataFrame({"param_idx": [0, 0, 1, 1], "episode": [0, 1, 0, 1],
                       "return": [100.0, 300.0, 2000.0, 1000.0], "length": [100, 200, 1000, 500]})
    s = per_param_survival(df, max_steps=1000)
    np.testing.assert_allclose(s.loc[0, ["return", "length", "fall"]], [200.0, 150.0, 1.0])
    np.testing.assert_allclose(s.loc[1, ["length", "fall"]], [750.0, 0.5])     # 1000 steps = not a fall
    np.testing.assert_allclose(s.loc[0, "return_per_step"], (1.0 + 1.5) / 2)  # mean of per-episode rates
    np.testing.assert_allclose(s.loc[1, "return_per_step"], (2.0 + 2.0) / 2)


def test_convergence_stats_on_known_curves():
    steps = np.arange(1, 101) * 20000  # 2M steps, 100 iterations
    rising = pd.DataFrame({"global_step": steps, "episodic_return_mean": 500.0 * steps / 1e6})  # +500 per 1M
    c = convergence_stats(rising)
    assert c["slope_per_1M"] == pytest.approx(500.0)
    assert c["tail_diff"] == pytest.approx(500.0 * 0.2, rel=1e-6)  # last 10% vs previous 10% = 0.2M apart
    flat = pd.DataFrame({"global_step": steps, "episodic_return_mean": np.full(100, 3000.0)})
    assert convergence_stats(flat)["slope_per_1M"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(convergence_stats(flat.assign(episodic_return_mean=np.nan))["slope_per_1M"])
    m, lo, hi = one_sample_t([1.0, 2.0, 3.0])
    assert m == 2.0 and lo < 2.0 < hi
    assert np.isnan(one_sample_t([1.0])[1])


def _run_one(env, method, seed):
    return subprocess.run(["bash", str(ROOT / "scripts" / "run_one.sh"), method, str(seed)],
                          env=env, capture_output=True, text=True)


def test_run_one_resumes_and_checks_settings(tmp_path):
    out = tmp_path / "gap"
    params = out / "eval_params.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_eval_params.py"), "--env-id", "HalfCheetah-v5",
                    "--n", "2", "--out", str(params)], check=True, capture_output=True)
    env = {**os.environ, "OUT": str(out), "ENV_ID": "HalfCheetah-v5", "STEPS": "128", "NUM_ENVS": "2",
           "NUM_STEPS": "64", "PARAMS": str(params), "PYTHON": sys.executable, "MAX_PARAMS": "1"}
    first = _run_one(env, "dr", 1)
    assert first.returncode == 0, first.stderr
    assert "done: dr seed 1" in first.stdout
    model = out / "dr" / "seed_1" / "model.pt"
    mtime = model.stat().st_mtime_ns

    second = _run_one(env, "dr", 1)                      # complete -> skipped, nothing retrained
    assert second.returncode == 0 and "skip (complete)" in second.stdout
    assert model.stat().st_mtime_ns == mtime

    (out / "dr" / "seed_1" / "eval_nominal.csv").unlink()  # evaluation missing -> evaluate only
    third = _run_one(env, "dr", 1)
    assert third.returncode == 0 and "evaluate only" in third.stdout
    assert model.stat().st_mtime_ns == mtime and (out / "dr" / "seed_1" / "eval_nominal.csv").exists()

    bad = _run_one({**env, "STEPS": "256"}, "dr", 1)       # different settings -> refuse to reuse
    assert bad.returncode != 0 and "total_steps" in bad.stderr
    assert model.stat().st_mtime_ns == mtime


def test_feasibility_table():
    params = [{"gains": [1.0, 0.2, 0.9], "mass_scale": 1.1, "friction_scale": 0.8},
              {"gains": [0.7, 1.2, 1.0], "mass_scale": 0.9, "friction_scale": 1.2}]
    t = feasibility_table(np.array([300.0, 900.0]), ["dr/seed_1", "oracle/seed_4"], params,
                          ["thigh", "leg", "foot"], threshold=500)
    assert list(t["infeasible"]) == [True, False]
    assert list(t["weakest_actuator_name"]) == ["leg", "thigh"] and list(t["min_gain"]) == [0.2, 0.7]
    assert t.loc[1, "best_run"] == "oracle/seed_4"
    assert t.loc[0, "mean_gain"] == pytest.approx(0.7)


def test_actuator_names_fall_back_to_joint_names():
    import gymnasium as gym

    from dr_adapt.eval.diagnostics import actuator_names

    assert actuator_names(gym.make("Hopper-v5").unwrapped.model) == ["thigh_joint", "leg_joint", "foot_joint"]
    assert actuator_names(gym.make("HalfCheetah-v5").unwrapped.model)[0] == "bthigh"
