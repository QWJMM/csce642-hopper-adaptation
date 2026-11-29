"""Phase 3: extrapolation / mid-episode-change protocol, metrics, and end-to-end scripts."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.phase3 import change_conditions, change_metrics, extrap_conditions

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ["thigh_joint", "leg_joint", "foot_joint"]


def test_extrapolation_conditions():
    conds = dict(extrap_conditions(JOINTS))
    assert list(conds)[0] == "nominal" and len(conds) == 1 + 3 * 2 + 2 + 2
    p = conds["gain_leg_joint=0.1"]
    np.testing.assert_array_equal(p.gains, [1.0, 0.1, 1.0])
    assert p.mass_scale == 1.0 and p.friction_scale == 1.0
    assert conds["mass=0.5"].mass_scale == 0.5 and conds["friction=2.0"].friction_scale == 2.0
    ch = change_conditions(JOINTS, 300, 0.3)
    assert [kw["change_actuator"] for _, _, kw in ch] == [0, 1, 2]
    assert all(kw["change_at_step"] == 300 and kw["change_value"] == 0.3 for _, _, kw in ch)


def test_oracle_sees_out_of_range_e_in_extrapolation():
    conds = dict(extrap_conditions(JOINTS))
    env = make_env("Hopper-v5", "oracle", RandomizationConfig(), mode="fixed", fixed_params=conds["gain_thigh_joint=0.1"])
    obs, info = env.reset(seed=0)
    # training range [0.3, 1.3] -> 0.1 maps to -1.4 (outside [-1, 1]); the Oracle sees it unclipped
    assert info["dyn_params"][0] == pytest.approx(-1.4)
    assert obs[-5] == pytest.approx(-1.4)


def test_change_metrics_known_answer():
    r = np.r_[np.full(300, 3.0), np.full(20, 1.0), np.full(280, 3.0)]
    m = change_metrics(r, t0=300, terminated=False)
    assert m["reached_change"] and m["pre_rate"] == 3.0
    assert m["post_rate"] == pytest.approx((20 * 1 + 80 * 3) / 100)
    assert m["drop"] == pytest.approx(3.0 - 2.6)
    # rolling mean over 25 steps starting k steps after t0 reaches 0.9 * 3 = 2.7 first at k = 17
    assert m["recovered"] == 1.0 and m["recovery_time"] == 17 + 25
    assert m["fall_after"] == 0.0


def test_change_metrics_no_recovery_and_early_fall():
    r = np.r_[np.full(300, 3.0), np.full(60, 0.5)]
    m = change_metrics(r, t0=300, terminated=True)
    assert m["fall_after"] == 1.0 and m["recovered"] == 0.0 and np.isnan(m["recovery_time"])
    early = change_metrics(np.full(200, 3.0), t0=300, terminated=True)
    assert not early["reached_change"] and np.isnan(early["drop"])


def test_paired_change_effect():
    from dr_adapt.eval.phase3 import paired_change_effect

    ctrl = np.r_[np.full(300, 3.0), np.full(400, 3.0)]                  # survives 400 steps after t0
    chg = np.r_[np.full(300, 3.0), np.full(150, 2.0)]                   # falls 150 steps after t0
    e = paired_change_effect(chg, True, ctrl, True, t0=300, within=200)
    assert e["d_survival_after"] == 150 - 400 and e["d_return_after"] == 150 * 2.0 - 400 * 3.0
    assert e["fell_within"] == 1.0 and e["control_fell_within"] == 0.0
    with pytest.raises(AssertionError):                                  # not a valid pair before t0
        paired_change_effect(np.r_[np.full(300, 2.0), chg[300:]], True, ctrl, True, t0=300)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase3_end_to_end(tmp_path):
    train = _load(ROOT / "scripts" / "train.py", "train")
    for m in ["nominal", "dr", "oracle", "history_mlp", "rma"]:
        train.main(["--method", m, "--env-id", "Hopper-v5", "--seed", "1", "--total-steps", "256",
                    "--num-steps", "128", "--rma-phase2-steps", "128", "--out-dir", str(tmp_path)])
    ev = _load(ROOT / "scripts" / "phase3_eval.py", "phase3_eval")
    for m in ["nominal", "dr", "oracle", "history_mlp", "rma"]:
        ev.main(["--run-dir", str(tmp_path / m / "seed_1"), "--episodes", "1", "--t0", "20"])
    rdir = tmp_path / "rma" / "seed_1"
    extrap_mtime = (rdir / "phase3_extrap.csv").stat().st_mtime_ns
    # a second T0 on the same runs: change files side by side, extrapolation not recomputed
    for m in ["nominal", "dr", "oracle", "history_mlp", "rma"]:
        ev.main(["--run-dir", str(tmp_path / m / "seed_1"), "--episodes", "1", "--t0", "10"])
    assert (rdir / "phase3_extrap.csv").stat().st_mtime_ns == extrap_mtime
    for t in ["t20", "t10"]:
        for f in [f"phase3_change_{t}.csv", f"phase3_change_{t}_true_z.csv", f"phase3_change_rewards_{t}.csv",
                  f"phase3_change_zerr_{t}.csv"]:
            assert (rdir / f).exists(), f
    for f in ["phase3_extrap.csv", "phase3_extrap_true_z.csv", "phase3_meta.json"]:
        assert (rdir / f).exists(), f
    meta = json.loads((rdir / "phase3_meta.json").read_text())
    assert set(meta["change"]) == {"20", "10"} and meta["change"]["20"]["settings"]["t0"] == 20
    ex = pd.read_csv(tmp_path / "dr" / "seed_1" / "phase3_extrap.csv")
    assert len(ex) == 11 and set(ex["fall"]) <= {0.0, 1.0}
    rw = pd.read_csv(rdir / "phase3_change_rewards_t20.csv")
    rw = rw[~rw["condition"].str.endswith("[control]")]
    ch = pd.read_csv(rdir / "phase3_change_t20.csv")
    assert {"d_survival_after", "d_return_after", "fell_within", "control_fell_within"} <= set(ch.columns)
    steps = rw.groupby(["condition", "episode"]).size().rename("n_steps").reset_index()
    merged = ch.merge(steps, on=["condition", "episode"])
    assert len(merged) == len(ch) and (merged["n_steps"] == merged["length"]).all()  # one reward row per step
    # same settings again -> skipped entirely
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "phase3_eval.py"), "--run-dir", str(rdir),
                        "--episodes", "1", "--t0", "20"], capture_output=True, text=True)
    assert r.returncode == 0 and "skip (complete)" in r.stdout
    an = _load(ROOT / "scripts" / "analyze_phase3.py", "analyze_phase3")
    an.main(["--root", str(tmp_path)])
    out = tmp_path / "analysis" / "phase3"
    for f in ["extrap_per_seed.csv", "extrap_summary.csv", "extrap_pairs.csv", "extrap_return.png", "phase3_summary.md"]:
        assert (out / f).exists(), f
    for t in ["t20", "t10"]:
        for f in [f"change_per_seed_{t}.csv", f"change_summary_{t}.csv", f"change_pairs_{t}.csv",
                  f"change_curves_{t}.png", f"rma_change_zerr_by_t_{t}.csv", f"rma_change_zerr_windows_{t}.csv",
                  f"rma_change_zerr_{t}.png"]:
            assert (out / f).exists(), f
    summary = (out / "phase3_summary.md").read_text()
    assert "T0 = 10" in summary and "T0 = 20" in summary
    assert "number of pairwise intervals in this report" in summary and "multiplicity" in summary
    summ = pd.read_csv(out / "extrap_summary.csv")
    assert set(summ["method"]) == {"nominal", "dr", "oracle", "history_mlp", "rma", "rma_true_z"}
    assert "rma_true_z-rma" in set(pd.read_csv(out / "extrap_pairs.csv")["pair"])


def test_phase3_legacy_files_are_migrated(tmp_path):
    ev = _load(ROOT / "scripts" / "phase3_eval.py", "phase3_eval")
    run = tmp_path / "rma" / "seed_1"
    run.mkdir(parents=True)
    for f in ["phase3_change.csv", "phase3_change_true_z.csv", "phase3_change_rewards.csv",
              "phase3_change_rewards_true_z.csv", "phase3_change_zerr.csv"]:
        (run / f).write_text("x\n1\n")
    legacy = {"settings": {"episodes": 10, "t0": 150, "change_value": 0.3, "seed_base": 777000, "within": 200,
                           "control": True}, "method": "rma", "seed": 1,
              "extrap_conditions": ["nominal"], "change_conditions": ["a"]}
    (run / "phase3_meta.json").write_text(json.dumps(legacy))
    state = ev.migrate_legacy(run, run / "phase3_meta.json")
    for f in ["phase3_change_t150.csv", "phase3_change_t150_true_z.csv", "phase3_change_rewards_t150.csv",
              "phase3_change_rewards_t150_true_z.csv", "phase3_change_zerr_t150.csv"]:
        assert (run / f).exists(), f
    assert not (run / "phase3_change.csv").exists()
    assert state["change"]["150"]["settings"] == legacy["settings"]
    assert state["extrap"]["settings"] == {"episodes": 10, "seed_base": 777000}
    assert json.loads((run / "phase3_meta.json").read_text()) == state
