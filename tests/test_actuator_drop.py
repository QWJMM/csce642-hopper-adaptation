"""Oracle motor-drop branches, the actuator-drop headroom screen and actuator-drop training."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from gymnasium.wrappers import TimeLimit

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.diagnostics import actuator_names

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "scripts" / "report"
sys.path.insert(0, str(REPORT))

import evaluate_oracle_motor_drop as eom  # noqa: E402
import screen_motor_drop_headroom as smd  # noqa: E402
import train_hopper_actuator_drop as tad  # noqa: E402

WIDE = ROOT / "runs" / "headroom_2m" / "wide_gain_mass"
RESULTS = ROOT / "results_motor_drop"
WIDE_CFG = RandomizationConfig(gain_range=(0.1, 1.5), mass_range=(0.5, 1.5), friction_range=(0.5, 1.5))
needs_runs = pytest.mark.skipif(
    not all((WIDE / m / f"seed_{s}" / "model.pt").exists() for m in ("dr", "oracle") for s in range(1, 11)),
    reason="needs the committed checkpoints in runs/")
RTOL = 1e-4


# --- actuator-drop training wrapper --------------------------------------------------------------

@pytest.mark.parametrize("method", ["dr", "oracle"])
def test_actuator_drop_schedule(method):
    env = tad.ActuatorDropTraining(make_env("Hopper-v5", method, WIDE_CFG))
    try:
        rows = []
        for seed in range(600):
            env.reset(seed=seed)
            d = env.dynamics
            if d.change_at_step is not None:
                rows.append((env.target, d.change_at_step, d.change_value / d.current.gains[d.change_actuator]))
                assert actuator_names(env.unwrapped.model)[d.change_actuator] == env.target
            else:
                assert env.target is None
        targets, steps, ratios = zip(*rows)
        assert 0.43 < len(rows) / 600 < 0.57
        assert all(targets.count(a) > 0.25 * len(rows) for a in tad.ACTUATORS)   # roughly uniform
        assert min(steps) >= 50 and max(steps) <= 140
        assert min(ratios) >= 0.2 and max(ratios) <= 0.6
        env.reset(seed=11)
        first = (env.target, env.dynamics.change_at_step, env.dynamics.change_value)
        env.reset(seed=12)
        env.reset(seed=11)
        assert (env.target, env.dynamics.change_at_step, env.dynamics.change_value) == first
    finally:
        env.close()


def test_actuator_drop_is_applied_and_seen_by_the_oracle():
    env = tad.ActuatorDropTraining(make_env("Hopper-v5", "oracle", WIDE_CFG))
    try:
        seed = next(s for s in range(100) if (env.reset(seed=s), env.target)[1] == "foot_joint")
        obs, _ = env.reset(seed=seed)
        d = env.dynamics
        k, step, value = d.change_actuator, d.change_at_step, d.change_value
        nominal_gear, g0 = d._nominal["actuator_gear"][k, 0], d.current.gains[k]
        e_before = obs[-5:].copy()
        zero = np.zeros(3)
        for _ in range(step + 1):        # actions 0 .. step (the drop is applied at action `step`)
            assert env.unwrapped.model.actuator_gear[k, 0] == pytest.approx(nominal_gear * (g0 if _ <= step else value))
            obs, *_ = env.step(zero)
        assert env.unwrapped.model.actuator_gear[k, 0] == pytest.approx(nominal_gear * value)
        assert env.applied == 1 and env.applied_by_actuator["foot_joint"] == 1
        changed = np.flatnonzero(~np.isclose(obs[-5:], e_before))
        assert list(changed) == [k]      # only that actuator's entry of e changes, right after the drop
    finally:
        env.close()


# --- Oracle true / frozen branches ---------------------------------------------------------------

@needs_runs
def test_oracle_frozen_branch_keeps_pre_drop_e():
    agent, norm, meta = load_checkpoint(WIDE / "oracle" / "seed_2" / "model.pt")
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    with TimeLimit(make_env(meta["env_id"], "oracle", cfg, mode="nominal", change_at_step=eom.T0,
                            change_actuator=1, change_value=0.3), eom.T0 + eom.WINDOW) as env:
        with torch.inference_mode():
            r_true, _, e_true = eom.rollout(env, agent, norm, 7, 5)
            r_frozen, _, e_frozen = eom.rollout(env, agent, norm, 7, 5, freeze_at=eom.T0)
    assert len(e_true) > eom.T0 + 1 and len(e_frozen) > eom.T0 + 1
    np.testing.assert_array_equal(r_true[:eom.T0 + 1], r_frozen[:eom.T0 + 1])  # same up to the drop action
    assert not np.array_equal(e_true[eom.T0 + 1], e_true[eom.T0])
    assert (e_frozen[eom.T0:] == e_true[eom.T0]).all()


def test_oracle_motor_drop_summary_recomputes():
    raw = pd.read_csv(RESULTS / "oracle_motor_drop" / "episodes.csv")
    assert len(raw) == 10 * (10 + 8 * 5)
    _, summary = eom.summarize(raw, eom.reference_episodes(RESULTS))
    stored = pd.read_csv(RESULTS / "oracle_motor_drop" / "summary.csv")
    summary["n"] = summary["n"].astype(str)
    stored["n"] = stored["n"].astype(str)
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)


# --- headroom screen ------------------------------------------------------------------------------

def test_screen_summary_recomputes():
    raw = pd.read_csv(RESULTS / "drop_screen" / "episodes.csv")
    assert len(raw) == 2 * 10 * 9 * 5
    assert raw.reset_seed.min() == smd.SCREEN_RESET_SEED
    _, summary = smd.summarize(raw)
    stored = pd.read_csv(RESULTS / "drop_screen" / "summary.csv")
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)
    s = summary.set_index(["actuator", "multiplier"])
    assert s.loc[("leg_joint", 0.3), "dr_drop_effect"] == pytest.approx(-5.91, abs=0.01)
    assert s.loc[("foot_joint", 0.3), "dr_drop_effect"] == pytest.approx(-347.97, abs=0.01)


@needs_runs
@pytest.mark.parametrize("method", ["dr", "oracle"])
def test_screen_episode_reproduces(method):
    rows = smd.run_job((method, 4, WIDE / method / "seed_4" / "model.pt", [("thigh_joint", 0.0)],
                        [smd.SCREEN_RESET_SEED + 2]))
    stored = pd.read_csv(RESULTS / "drop_screen" / "episodes.csv")
    ref = stored[(stored.method == method) & (stored.seed == 4) & (stored.actuator == "thigh_joint")
                 & (stored.multiplier == 0.0) & (stored.reset_seed == smd.SCREEN_RESET_SEED + 2)].iloc[0]
    (row,) = rows
    for key, value in row.items():
        if isinstance(value, str):
            assert value == ref[key]
        else:
            assert value == pytest.approx(ref[key], rel=RTOL)


# --- training smoke -------------------------------------------------------------------------------

@pytest.mark.slow
@needs_runs
def test_actuator_drop_training_smoke(tmp_path):
    cmd = [sys.executable, str(REPORT / "train_hopper_actuator_drop.py"), "--repo", str(ROOT), "--out", str(tmp_path),
           "--method", "oracle", "--seed", "2", "--smoke"]
    subprocess.run(cmd, check=True, cwd=REPORT, capture_output=True)
    out = tmp_path / "oracle" / "seed_2"
    progress = pd.read_csv(out / "progress.csv")
    assert len(progress) == 1 and progress.scheduled.iloc[0] > 0
    config = yaml.safe_load((out / "config.yaml").read_text())
    assert config["actuator_drop"]["multiplier_range"] == [0.2, 0.6] and config["run"]["method"] == "oracle"
    assert load_checkpoint(out / "model.pt")[2]["method"] == "oracle"
    with pytest.raises(subprocess.CalledProcessError):  # refuses an existing seed directory
        subprocess.run(cmd, check=True, cwd=REPORT, capture_output=True)


# --- confirmatory test and feasibility check -----------------------------------------------------

import evaluate_actuator_drop as ead  # noqa: E402
import evaluate_drop_feasibility as edf  # noqa: E402

TRAINED = ROOT / "runs" / "actuator_drop_training"
needs_trained = pytest.mark.skipif(
    not all((TRAINED / m / f"seed_{s}" / "static.csv").exists() for m in ("dr", "oracle") for s in range(1, 11)),
    reason="needs the committed actuator-drop runs in runs/")


def test_confirmatory_summary_recomputes_and_uses_fresh_resets():
    raw = pd.read_csv(RESULTS / "actuator_drop" / "episodes.csv")
    assert len(raw) == 2 * 2 * 10 * len(ead.DROPS) * ead.RESETS
    screen = pd.read_csv(RESULTS / "drop_screen" / "episodes.csv")
    assert not set(raw.reset_seed) & set(screen.reset_seed)            # confirmation resets are new
    assert set(zip(raw.actuator, raw.multiplier)) == set(ead.DROPS)
    _, summary = ead.summarize(raw)
    stored = pd.read_csv(RESULTS / "actuator_drop" / "summary.csv")
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)
    s = summary.set_index(["actuator", "quantity"])["mean"]
    assert s[("foot_joint", "dr drop-trained minus static: drop_return")] == pytest.approx(4.06, abs=0.01)
    assert s[("thigh_joint", "oracle drop-trained minus static: drop_return")] == pytest.approx(107.27, abs=0.01)


def test_feasibility_summary_recomputes():
    raw = pd.read_csv(RESULTS / "drop_feasibility" / "episodes.csv")
    assert len(raw) == 2 * 2 * 10 * len(edf.CONDITIONS) * edf.RESETS
    _, summary = edf.summarize(raw)
    stored = pd.read_csv(RESULTS / "drop_feasibility" / "summary.csv")
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)
    # the costly drops of the screen are the ones whose post-drop dynamics nobody can hop in
    worst = summary[summary.actuator.isin(["foot_joint"]) | (summary.multiplier == 0.0)]
    assert worst.survived.max() <= 0.08   # at most 4 of 50 episodes per policy group survive 350 steps


@needs_trained
def test_actuator_drop_runs_are_complete_and_static_returns_match():
    for m in ("dr", "oracle"):
        for s in range(1, 11):
            run = TRAINED / m / f"seed_{s}"
            config = yaml.safe_load((run / "config.yaml").read_text())
            assert config["run"]["method"] == m and config["run"]["seed"] == s
            assert config["actuator_drop"]["multiplier_range"] == [0.2, 0.6]
            progress = pd.read_csv(run / "progress.csv")
            assert progress.global_step.iloc[-1] == 1_998_848
            assert min(progress[f"applied_{a}"].iloc[-1] for a in tad.ACTUATORS) > 500
            assert len(pd.read_csv(run / "static.csv")) == 100


@needs_runs
@needs_trained
@pytest.mark.parametrize("method", ["dr", "oracle"])
def test_confirmatory_episode_reproduces(method):
    rows = smd.run_job((method, 6, TRAINED / method / "seed_6" / "model.pt", [("thigh_joint", 0.0)],
                        [ead.CONFIRM_RESET_SEED + 3]))
    stored = pd.read_csv(RESULTS / "actuator_drop" / "episodes.csv")
    ref = stored[(stored.method == method) & (stored.recipe == "drop") & (stored.seed == 6)
                 & (stored.actuator == "thigh_joint") & (stored.reset_seed == ead.CONFIRM_RESET_SEED + 3)].iloc[0]
    (row,) = rows
    for key, value in row.items():
        if isinstance(value, str):
            assert value == ref[key]
        else:
            assert value == pytest.approx(ref[key], rel=RTOL)


@needs_runs
@needs_trained
def test_static_summary_recomputes():
    summary = ead.static_summary(WIDE, TRAINED)
    stored = pd.read_csv(RESULTS / "actuator_drop" / "static_summary.csv")
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)
    s = summary.set_index("method")
    assert s.loc["dr", "difference"] == pytest.approx(103.6, abs=0.05)
    assert s.loc["oracle", "difference"] == pytest.approx(-9.7, abs=0.05)
