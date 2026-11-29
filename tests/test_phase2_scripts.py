"""Phase 2 through the real entry points: run_one.sh (train + evaluate, resume/skip) and analyze_gap."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _run_one(env, method, seed):
    return subprocess.run(["bash", str(ROOT / "scripts" / "run_one.sh"), method, str(seed)],
                          env=env, capture_output=True, text=True)


def test_phase2_methods_end_to_end(tmp_path):
    out = tmp_path / "gap"
    params = out / "eval_params.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_eval_params.py"), "--env-id", "Hopper-v5",
                    "--n", "3", "--out", str(params)], check=True, capture_output=True)
    env = {**os.environ, "OUT": str(out), "ENV_ID": "Hopper-v5", "STEPS": "512", "NUM_ENVS": "1",
           "NUM_STEPS": "128", "RMA_PHASE2_STEPS": "128", "PARAMS": str(params), "PYTHON": sys.executable,
           "MAX_PARAMS": "3"}
    for method in ["dr", "oracle", "history_mlp", "rma"]:
        for seed in [1, 2]:
            r = _run_one(env, method, seed)
            assert r.returncode == 0, (method, seed, r.stderr[-2000:])

    # RMA: budget split recorded and actually used; variants and z-error diagnostics written
    rdir = out / "rma" / "seed_1"
    cfg = yaml.safe_load((rdir / "config.yaml").read_text())
    p1, p2 = cfg["rma"]["phase1_env_steps"], cfg["rma"]["phase2_env_steps"]
    assert p1 + p2 == 512                                               # == dr's 4 PPO iterations x 128
    assert pd.read_csv(rdir / "progress.csv")["global_step"].iloc[-1] == p1
    assert pd.read_csv(rdir / "progress_phase2.csv")["phase2_steps"].iloc[-1] == p2
    assert pd.read_csv(out / "dr" / "seed_1" / "progress.csv")["global_step"].iloc[-1] == 512
    for f in ["eval_train_range_true_z.csv", "eval_nominal_true_z.csv", "eval_train_range_const_z.csv",
              "eval_nominal_const_z.csv", "zhat_error.csv", "zhat_error_by_t.csv"]:
        assert (rdir / f).exists(), f
    z = pd.read_csv(rdir / "zhat_error.csv")
    ev = pd.read_csv(rdir / "eval_train_range.csv")
    assert len(z) == ev["length"].sum()                                 # one z-error row per evaluation step
    summ = json.loads((rdir / "eval_summary.json").read_text())
    assert {"true_z", "const_z", "zhat_mse_mean", "zhat_error_by_dim", "probe_r2"} <= set(summ)
    names = ["gain_thigh_joint", "gain_leg_joint", "gain_foot_joint", "mass", "friction"]
    assert list(pd.read_csv(rdir / "zprobe.csv")["param"]) == names
    zcols = set(z.columns)
    assert {f"z{j}_sq" for j in range(8)} <= zcols
    assert {f"{k}_sq" for k in names} | {f"{k}_probe_floor_sq" for k in names} <= zcols
    assert {"t", "count", "mean", "gain_foot_joint_sq"} <= set(pd.read_csv(rdir / "zhat_error_by_t.csv").columns)
    # same parameter sets and episode seeds for all three evaluation modes
    assert list(pd.read_csv(rdir / "eval_train_range_true_z.csv")["param_idx"]) == list(ev["param_idx"])

    # resume: completed runs are skipped for the new methods too; different settings are refused
    for method in ["history_mlp", "rma"]:
        r = _run_one(env, method, 1)
        assert r.returncode == 0 and "skip (complete)" in r.stdout, r.stderr
    bad = _run_one({**env, "RMA_PHASE2_STEPS": "256"}, "rma", 1)
    assert bad.returncode != 0 and "phase" in bad.stderr

    # analysis: virtual RMA variants + default Phase-2 comparisons with survival metrics
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_gap.py"), "--root", str(out),
                        "--methods", "dr", "oracle", "history_mlp", "rma", "--reps", "100"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    a = out / "analysis"
    iqm = pd.read_csv(a / "iqm.csv")
    assert list(iqm["method"]) == ["dr", "oracle", "history_mlp", "rma", "rma_true_z", "rma_const_z"]
    pairs = pd.read_csv(a / "phase2_pairs.csv")
    assert set(pairs["pair"]) == {"rma-history_mlp", "history_mlp-dr", "rma-dr", "oracle-rma",
                                  "rma_true_z-rma", "rma_true_z-rma_const_z"}
    assert set(pairs["metric"]) == {"return", "length", "fall", "return_per_step"}
    assert pairs["welch_lo"].notna().all()                              # 2 seeds -> Welch defined
    same = pairs[pairs["pair"].isin(["rma_true_z-rma", "rma_true_z-rma_const_z"])]
    assert same["paired_lo"].notna().all()
    surv = pd.read_csv(a / "survival_per_seed.csv")
    assert {"rma_true_z", "rma_const_z"} <= set(surv["method"])
    for f in ["zhat_error_by_t.csv", "zhat_error_by_t.png", "zhat_error_by_t_dim.csv", "zhat_error_physical.csv",
              "zhat_error_latent.csv", "zhat_error_by_t_physical.png"]:
        assert (a / f).exists(), f
    phys = pd.read_csv(a / "zhat_error_physical.csv")
    assert list(phys["param"]) == names and phys["probe_r2_mean_over_seeds"].notna().all()
    assert "Phase-2 comparisons" in (a / "gap_summary.md").read_text()
