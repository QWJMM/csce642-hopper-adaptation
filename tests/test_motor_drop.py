"""Motor-drop experiments: training schedule, shared-prefix latent switch, stress grid, ensembles.

Three kinds of checks:
- the mechanics (drop schedule, drop actually applied, paired statistics) on synthetic inputs;
- the committed summaries in results_motor_drop/ are recomputed from the committed per-episode and
  per-run files;
- single episodes are re-run from the committed checkpoints and must match the committed CSVs.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from dr_adapt.algos.ppo import load_checkpoint
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, normalize_params
from dr_adapt.eval.diagnostics import actuator_names

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "scripts" / "report"
sys.path.insert(0, str(REPORT))  # the report scripts import each other by module name

import evaluate_dr_ensemble as ede  # noqa: E402
import evaluate_hopper_latent_switch as els  # noqa: E402
import evaluate_hopper_motor_drop as ehm  # noqa: E402
import evaluate_motor_drop_grid as emg  # noqa: E402
import train_hopper_motor_drop as tmd  # noqa: E402

WIDE = ROOT / "runs" / "headroom_2m" / "wide_gain_mass"
TRAINED = ROOT / "runs" / "motor_drop_training"
RESULTS = ROOT / "results_motor_drop"
WIDE_CFG = RandomizationConfig(gain_range=(0.1, 1.5), mass_range=(0.5, 1.5), friction_range=(0.5, 1.5))
SEEDS = range(1, 11)

needs_runs = pytest.mark.skipif(
    not all((WIDE / m / f"seed_{s}" / "model.pt").exists() for m in ("dr", "rma") for s in SEEDS)
    or not all((TRAINED / f"seed_{s}" / "model.pt").exists() for s in SEEDS),
    reason="needs the committed checkpoints in runs/")
# Re-running an episode on another CPU / BLAS build can change the last bits of the network output;
# returns are compared with a small relative tolerance instead of bit-for-bit.
RTOL = 1e-4


def _drop_env(seed=None):
    env = tmd.MotorDropTraining(make_env("Hopper-v5", "dr", WIDE_CFG))
    if seed is not None:
        env.reset(seed=seed)
    return env


# --- 1. training-time drop schedule -------------------------------------------------------------

def test_training_drop_schedule_matches_the_report():
    env = _drop_env()
    try:
        schedules = []
        for seed in range(400):
            env.reset(seed=seed)
            d = env.dynamics
            if d.change_at_step is not None:
                assert d.change_actuator == env.leg
                schedules.append((d.change_at_step, d.change_value / d.current.gains[env.leg]))
        steps, ratios = np.array(schedules).T
        assert 0.42 < len(schedules) / 400 < 0.58                      # about half the resets
        assert steps.min() >= 50 and steps.max() <= 140                # action index 50..140
        assert steps.min() < 60 and steps.max() > 130                  # the whole range is used
        assert np.allclose(steps, np.round(steps))
        assert ratios.min() >= 0.4 and ratios.max() <= 0.8             # multiplier on [0.4, 0.8]
        # the schedule is a deterministic function of the reset seed
        env.reset(seed=7)
        first = (env.dynamics.change_at_step, env.dynamics.change_value)
        env.reset(seed=3)
        env.reset(seed=7)
        assert (env.dynamics.change_at_step, env.dynamics.change_value) == first
    finally:
        env.close()


def test_training_drop_is_applied_at_the_scheduled_step():
    env = _drop_env()
    try:
        seed = next(s for s in range(100) if (env.reset(seed=s), env.dynamics.change_at_step)[1] is not None)
        env.reset(seed=seed)
        d = env.dynamics
        nominal_gear = d._nominal["actuator_gear"][env.leg, 0]
        g0, step, value = d.current.gains[env.leg], d.change_at_step, d.change_value
        gear = lambda: env.unwrapped.model.actuator_gear[env.leg, 0]  # noqa: E731
        zero = np.zeros(env.action_space.shape)
        for _ in range(step):                     # actions 0 .. step-1: old gain
            assert gear() == pytest.approx(nominal_gear * g0)
            env.step(zero)
        assert env.applied == 0
        env.step(zero)                            # action `step` is executed with the new gain
        assert gear() == pytest.approx(nominal_gear * value)
        assert env.applied == 1 and env.scheduled == 2  # reset twice with the same seed
        env.step(zero)
        assert gear() == pytest.approx(nominal_gear * value)
        assert env.applied == 1
        env.reset(seed=seed)                      # the next reset restores the initial gain
        assert gear() == pytest.approx(nominal_gear * g0)
    finally:
        env.close()


# --- 3. paired statistics -----------------------------------------------------------------------

def test_t_interval():
    mean, lo, hi = ehm.interval(pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert mean == 2.5
    assert (lo, hi) == pytest.approx((2.5 - 2.054253, 2.5 + 2.054253), abs=1e-5)  # t(0.975, 3) * sd / 2


def test_grid_summary_is_paired_over_training_seeds():
    rows = []
    for seed, base, drop in [(1, 100.0, 130.0), (2, 200.0, 210.0), (3, 50.0, 110.0)]:
        for method, value in (("baseline", base), ("motor_drop", drop)):
            for reset in range(2):  # two resets with the same value: the seed mean is the value
                rows.append(dict(seed=seed, method=method, mass=1.0, friction=1.0, gain=1.0, reset_seed=reset,
                                 **{m: value for m in emg.METRICS}))
    summary = emg.summarize(pd.DataFrame(rows), []).set_index("metric").loc["drop_return"]
    mean, lo, hi = ehm.interval(pd.Series([30.0, 10.0, 60.0]))
    assert summary.baseline == pytest.approx(350 / 3) and summary.motor_drop == pytest.approx(450 / 3)
    assert (summary.difference, summary.ci95_low, summary.ci95_high) == pytest.approx((mean, lo, hi))


def test_latent_switch_summary_refuses_incomplete_branches():
    raw = pd.read_csv(RESULTS / "latent_switch_episodes.csv")
    reached = raw[raw.reached]
    first = reached.iloc[0]
    broken = raw.drop(index=reached.index[(reached.seed == first.seed) & (reached.reset_seed == first.reset_seed)][0])
    with pytest.raises(ValueError, match="Incomplete"):
        els.summarize(broken)


# --- 5. committed summaries are recomputed from committed per-episode / per-run files ------------

def test_stress_grid_summaries_recompute():
    raw = pd.read_csv(RESULTS / "motor_drop_grid_10seed" / "episodes.csv")
    assert sorted(raw.seed.unique()) == list(SEEDS) and set(raw.method) == {"baseline", "motor_drop"}
    assert len(raw) == 10 * 2 * len(emg.GRID) * len(emg.RESET_SEEDS)
    pd.testing.assert_frame_equal(
        emg.summarize(raw, []), pd.read_csv(RESULTS / "motor_drop_grid_10seed" / "paired_summary.csv"),
        check_exact=False, rtol=1e-9)
    by_condition = emg.summarize(raw, ["mass", "friction", "gain"]).reset_index()
    stored = pd.read_csv(RESULTS / "motor_drop_grid_10seed" / "condition_differences.csv")
    pd.testing.assert_frame_equal(by_condition, stored, check_exact=False, rtol=1e-9, check_dtype=False)
    # headline numbers of report Table 2
    s = emg.summarize(raw, []).set_index("metric")
    assert (s.loc["drop_return", ["difference", "ci95_low", "ci95_high"]].tolist()
            == pytest.approx([34.14, -96.83, 165.11], abs=0.01))
    assert s.loc["return_effect", "difference"] == pytest.approx(-15.30, abs=0.01)
    assert s.loc["drop_survival", ["baseline", "motor_drop"]].tolist() == pytest.approx([0.1525, 0.22])


def test_latent_switch_summary_recomputes():
    raw = pd.read_csv(RESULTS / "latent_switch_episodes.csv")
    reached = raw[raw.reached]
    assert reached.groupby(["seed", "reset_seed"]).ngroups == 85 and reached.seed.nunique() == 9
    _, summary = els.summarize(raw)
    stored = pd.read_csv(RESULTS / "latent_switch_summary.csv")
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)
    s = summary[(summary.metric == "window_return") & (summary.condition == "drop")].set_index("contrast")
    for contrast, expected in [("online minus frozen", (-7.17, -26.36, 12.01)),
                               ("true minus frozen", (-15.53, -43.85, 12.79)),
                               ("true minus online", (-8.35, -39.50, 22.79))]:
        assert s.loc[contrast, ["mean", "ci_low", "ci_high"]].tolist() == pytest.approx(expected, abs=0.01)


def test_nominal_motor_drop_summary_recomputes():
    raw = pd.read_csv(RESULTS / "abrupt_change_episodes.csv")
    _, summary = ehm.summarize(raw)
    stored = pd.read_csv(RESULTS / "abrupt_change_summary.csv")
    pd.testing.assert_frame_equal(summary, stored, check_exact=False, rtol=1e-9)


@needs_runs
def test_motor_drop_training_metrics_and_summary_recompute(tmp_path):
    for seed in SEEDS:
        run = TRAINED / f"seed_{seed}"
        metrics = json.loads((run / "metrics.json").read_text())
        config = yaml.safe_load((run / "config.yaml").read_text())
        assert config["motor_drop"]["probability"] == 0.5
        assert config["motor_drop"]["step_range"] == [50, 140]
        assert config["motor_drop"]["multiplier_range"] == [0.4, 0.8]
        assert config["run"]["seed"] == seed
        baseline_static = pd.read_csv(WIDE / "dr" / f"seed_{seed}" / "eval_train_range.csv")["return"].mean()
        for name, shocks, static in (("trained", "motor_drop.csv", pd.read_csv(run / "static.csv")["return"].mean()),
                                     ("baseline", "baseline_motor_drop.csv", baseline_static)):
            data = pd.read_csv(run / shocks).drop(columns="reset_seed").astype(float).mean()
            assert metrics[name]["static_return"] == pytest.approx(static, rel=1e-12)
            for key, value in data.items():
                assert metrics[name][key] == pytest.approx(value, rel=1e-12)
    out = tmp_path / "summary"
    subprocess.run([sys.executable, str(REPORT / "summarize_hopper_motor_drop.py"), "--runs", str(TRAINED),
                    "--out", str(out), "--seeds", *map(str, SEEDS)], check=True, cwd=ROOT,
                   capture_output=True)
    for name in ("paired_summary.csv", "seed_differences.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name),
                                      pd.read_csv(RESULTS / "motor_drop_10seed" / name), check_exact=False, rtol=1e-9)
    s = pd.read_csv(out / "paired_summary.csv").set_index("metric")
    assert s.loc["static_return", ["difference", "ci95_low", "ci95_high"]].tolist() == pytest.approx(
        [82.08, -43.11, 207.28], abs=0.01)
    assert s.loc["changed_return", "difference"] == pytest.approx(-91.45, abs=0.01)


# --- 2 / 4. single episodes re-run from the committed checkpoints ----------------------------------

@needs_runs
def test_shared_prefix_branches_reproduce_committed_episodes():
    """Re-run all six branches of one reset (seed 1); rollout() asserts nothing, so compare here."""
    agent, norm, meta = load_checkpoint(WIDE / "rma" / "seed_1" / "model.pt")
    cfg = RandomizationConfig.from_dict(meta["randomization"])
    kwargs = dict(history_len=int(meta.get("history_len", 50)), mode="nominal")
    stored = pd.read_csv(RESULTS / "latent_switch_episodes.csv")
    stored = stored[(stored.seed == 1) & (stored.reset_seed == ehm.RESET_SEED)].set_index(["condition", "variant"])
    assert len(stored) == 6
    with make_env(meta["env_id"], "rma", cfg, **kwargs) as control:
        leg = actuator_names(control.unwrapped.model).index("leg_joint")
        gains = np.ones(control.unwrapped.model.nu)
        gains[leg] = els.GAIN
        with make_env(meta["env_id"], "rma", cfg, change_at_step=ehm.T0, change_actuator=leg,
                      change_value=els.GAIN, **kwargs) as changed:
            prefixes = []
            for condition, env, params in (("control", control, DynParams.nominal(len(gains))),
                                           ("drop", changed, DynParams(gains))):
                e = torch.as_tensor(normalize_params(params.to_vector(), cfg)[None], dtype=torch.float32)
                for variant in els.VARIANTS:
                    with torch.inference_mode():
                        prefix, reached, total, survived, _ = els.rollout(env, agent, norm, ehm.RESET_SEED, variant, e)
                    prefixes.append(prefix)
                    row = stored.loc[(condition, variant)]
                    assert reached == bool(row.reached) and survived == int(row.survived)
                    assert total == pytest.approx(row.window_return, rel=RTOL)
    assert len(prefixes[0]) == ehm.T0
    for p in prefixes[1:]:  # the six branches share the same pre-drop states
        np.testing.assert_array_equal(p, prefixes[0])


@needs_runs
@pytest.mark.parametrize("method,root", [("baseline", WIDE / "dr"), ("motor_drop", TRAINED)])
def test_stress_grid_episode_reproduces(method, root):
    stored = pd.read_csv(RESULTS / "motor_drop_grid_10seed" / "episodes.csv")
    condition, reset = emg.GRID[5], emg.RESET_SEEDS[0]
    with torch.inference_mode():
        (row,) = list(emg.evaluate(root / "seed_3" / "model.pt", 3, method, grid=[condition], reset_seeds=[reset]))
    ref = stored[(stored.seed == 3) & (stored.method == method) & (stored.mass == condition[0])
                 & (stored.friction == condition[1]) & (stored.gain == condition[2]) & (stored.reset_seed == reset)]
    assert len(ref) == 1
    ref = ref.iloc[0]
    for key in ("reached", "drop_survival", "control_survival"):
        assert row[key] == ref[key]
    for key in ("drop_return", "control_return"):
        assert row[key] == pytest.approx(ref[key], rel=RTOL)


@needs_runs
def test_ensemble_averages_clipped_member_actions():
    members = [load_checkpoint(TRAINED / f"seed_{s}" / "model.pt") for s in (1, 2)]
    ensemble = ede.Ensemble(members)
    obs = torch.as_tensor(np.random.default_rng(0).normal(size=(1, 11)) * 5, dtype=torch.float32)
    with torch.inference_mode():
        expected = torch.stack([a.act_deterministic(torch.as_tensor(n(obs.numpy(), update=False))).clamp(-1, 1)
                                for a, n, _ in members]).mean(dim=0)
        np.testing.assert_allclose(ensemble.act_deterministic(obs).numpy(), expected.numpy())
    assert ensemble.act_deterministic(obs).abs().max() <= 1


@pytest.mark.slow
@needs_runs
def test_motor_drop_training_smoke(tmp_path):
    """One PPO rollout with the motor-drop wrapper, from the committed DR seed-1 configuration."""
    subprocess.run([sys.executable, str(REPORT / "train_hopper_motor_drop.py"), "--repo", str(ROOT),
                    "--out", str(tmp_path), "--seed", "1", "--smoke"], check=True, cwd=REPORT, capture_output=True)
    out = tmp_path / "seed_1"
    progress = pd.read_csv(out / "progress.csv")
    assert len(progress) == 1 and progress.scheduled.iloc[0] > 0
    assert (out / "model.pt").exists()
    config = yaml.safe_load((out / "config.yaml").read_text())
    assert config["motor_drop"]["step_range"] == [50, 140]
    with pytest.raises(subprocess.CalledProcessError):  # refuses an existing seed directory
        subprocess.run([sys.executable, str(REPORT / "train_hopper_motor_drop.py"), "--repo", str(ROOT),
                        "--out", str(tmp_path), "--seed", "1", "--smoke"], check=True, cwd=REPORT,
                       capture_output=True)
