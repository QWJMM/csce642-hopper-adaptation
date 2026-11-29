"""Wide-range report: completeness check, parameter-set filter, same-model pairs, feasible-only sensitivity,
side-by-side comparison of two builds and the default-vs-wide figure (synthetic data; the last test needs runs/)."""

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dr_adapt.eval.report import load_eval

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "runs" / "headroom_2m" / "wide_gain_mass"
RANGES = {"gain_range": [0.1, 1.5], "mass_range": [0.5, 1.5], "friction_range": [0.5, 1.5]}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(method, seed, ranges=RANGES):
    return {"run": {"env_id": "Hopper-v5", "method": method, "seed": seed, "total_steps": 10_000, "num_envs": 1},
            "ppo": {"num_steps": 2048, "target_kl": 0.02, "update_epochs": 10},
            "randomization": ranges,
            "eval": {"n_params": 3, "eval_seed": 7, "episodes_per_param": 2},
            "rma": {"phase1_env_steps": 6144, "phase2_env_steps": 4096}}


def _eval_csv(path, n_params=3, returns=None):
    rows = [{"param_idx": p, "episode": e, "return": (returns[p] if returns is not None else 100.0 * (p + 1)),
             "length": 100} for p in range(n_params) for e in range(2)]
    pd.DataFrame(rows).to_csv(path, index=False)


def _run(root, method, seed, last_step=10_000, ranges=RANGES, returns=None):
    d = root / method / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(_cfg(method, seed, ranges)))
    (d / "model.pt").write_bytes(b"x")
    steps = [2048, 6144] if method == "rma" else [2048, last_step]
    pd.DataFrame({"iteration": [1, 2], "global_step": steps}).to_csv(d / "progress.csv", index=False)
    if method == "rma":
        pd.DataFrame({"phase2_round": [1, 2], "phase2_steps": [2048, 4096],
                      "global_step": [8192, 10240]}).to_csv(d / "progress_phase2.csv", index=False)
    for suf in (["", "_true_z", "_const_z"] if method == "rma" else [""]):
        _eval_csv(d / f"eval_train_range{suf}.csv", returns=returns)
        _eval_csv(d / f"eval_nominal{suf}.csv", n_params=1)
    return d


def _root(tmp_path):
    root = tmp_path / "wide"
    root.mkdir()
    (root / "eval_params.json").write_text(json.dumps(
        {"env_id": "Hopper-v5", "seed": 7, "ranges": RANGES,
         "params": [{"gains": [1, 1, 1], "mass_scale": 1, "friction_scale": 1}] * 3}))
    return root


# ------------------------------------------------------------------------------------ completeness
def test_completeness_passes_and_flags_every_kind_of_problem(tmp_path):
    cc = _load("cc", "scripts/report/check_completeness.py")
    root = _root(tmp_path)
    for s in (1, 2):
        _run(root, "dr", s)
        _run(root, "rma", s)
    table, gp = cc.check_root(root, ["dr", "rma"], [1, 2])
    assert table.ok.all() and gp == []
    assert cc.main(["--root", str(root), "--methods", "dr", "rma", "--seeds", "1", "2",
                    "--out", str(tmp_path / "c.md")]) == 0
    assert "PASS" in (tmp_path / "c.md").read_text(encoding="utf-8")

    _run(root, "oracle", 1, last_step=4096)                                          # training stopped early
    d = _run(root, "oracle", 2, ranges={**RANGES, "gain_range": [0.3, 1.3]})          # wrong training range
    _eval_csv(d / "eval_train_range.csv", n_params=2)                                 # param_idx 2 missing
    d3 = _run(root, "nominal", 1)
    (d3 / "eval_nominal.csv").unlink()
    later = time.time() + 100                                                        # model newer than its eval
    os.utime(d3 / "model.pt", (later, later))
    d4 = _run(root, "rma", 3)
    (d4 / "eval_train_range_const_z.csv").unlink()
    table, gp = cc.check_root(root, ["dr", "rma", "oracle", "nominal", "history_mlp"], [1, 2, 3])
    t = table.set_index(["method", "seed"])
    assert "training incomplete" in t.loc[("oracle", 1), "problems"]
    assert "gain_range" in t.loc[("oracle", 2), "problems"] and "param_idx missing [2]" in t.loc[("oracle", 2), "problems"]
    assert "eval_nominal.csv missing" in t.loc[("nominal", 1), "problems"]
    assert "older than model.pt" in t.loc[("nominal", 1), "problems"]
    assert "eval_train_range_const_z.csv missing" in t.loc[("rma", 3), "problems"]
    assert "missing" in t.loc[("history_mlp", 1), "problems"]
    assert t.loc[("dr", 1), "ok"] and not t.loc[("oracle", 1), "ok"]
    assert cc.main(["--root", str(root), "--methods", "oracle", "--seeds", "1"]) == 1


def test_completeness_rma_phase2_incomplete(tmp_path):
    cc = _load("cc", "scripts/report/check_completeness.py")
    root = _root(tmp_path)
    d = _run(root, "rma", 1)
    pd.DataFrame({"phase2_round": [1], "phase2_steps": [2048], "global_step": [8192]}).to_csv(
        d / "progress_phase2.csv", index=False)
    table, _ = cc.check_root(root, ["rma"], [1])
    assert "phase 2 incomplete" in table.problems.iloc[0]


# ------------------------------------------------------------------------------------ helpers
def test_load_eval_keep_filters_parameter_sets_only(tmp_path):
    root = _root(tmp_path)
    _run(root, "dr", 1, returns=[100.0, 200.0, 600.0])
    full, mat = load_eval(root / "dr", "", 1000)
    sub, mat_k = load_eval(root / "dr", "", 1000, keep=[0, 2])
    assert full["return"].iloc[0] == pytest.approx(300.0) and mat.shape == (1, 3)
    assert sub["return"].iloc[0] == pytest.approx(350.0) and mat_k.shape == (1, 2)
    assert sub["nominal_return"].iloc[0] == full["nominal_return"].iloc[0]          # nominal eval unaffected


def test_same_model_pairs_and_pair_parsing():
    mra = _load("mra", "scripts/report/make_report_assets.py")
    assert mra.is_paired("rma", "rma_const_z") and mra.is_paired("rma_true_z", "rma")
    assert not mra.is_paired("rma", "dr") and not mra.is_paired("history_mlp", "hmlp_frozen")
    assert mra.parse_pairs(["dr:nominal", "rma:rma_const_z"]) == [("dr", "nominal"), ("rma", "rma_const_z")]
    assert not mra.given("") and not mra.given(None) and not mra.given("does/not/exist")


def test_pairwise_rows_paired_interval_only_for_same_model_pairs():
    mra = _load("mra", "scripts/report/make_report_assets.py")
    rng = np.random.default_rng(0)

    def seeds(mu):
        return pd.DataFrame({"seed": range(1, 6), "return": rng.normal(mu, 5, 5), "return_per_step": rng.normal(2, .1, 5)})

    ps = {"rma": seeds(100), "rma_const_z": seeds(80), "dr": seeds(90)}
    df = mra.pairwise_rows(ps, [("rma", "rma_const_z"), ("rma", "dr"), ("rma", "oracle")], ["return"])
    assert list(df.pair) == ["rma-rma_const_z", "rma-dr"]                           # missing methods skipped
    assert np.isfinite(df.paired_lo.iloc[0]) and np.isnan(df.paired_lo.iloc[1])
    assert df["diff"].iloc[0] == pytest.approx(ps["rma"]["return"].mean() - ps["rma_const_z"]["return"].mean())


def test_compare_runs_custom_names_and_side_by_side_md():
    mra = _load("mra", "scripts/report/make_report_assets.py")
    nan = float("nan")
    cols = ["pair", "metric", "diff", "welch_lo", "welch_hi", "n_a", "n_b", "paired_lo", "paired_hi"]
    a = pd.DataFrame([["dr-nominal", "return", 10.0, 2.0, 18.0, 20, 20, nan, nan],
                      ["rma-rma_const_z", "return", 5.0, 1.0, 9.0, 20, 20, 1.0, 9.0]], columns=cols)
    b = pd.DataFrame([["dr-nominal", "return", -3.0, -9.0, 3.0, 10, 10, nan, nan],
                      ["rma-rma_const_z", "return", 4.0, -1.0, 9.0, 10, 10, -0.5, 8.5]], columns=cols)
    c = mra.compare_runs(a, b, names=("default", "wide")).set_index("pair")
    assert {"default_diff", "wide_diff", "default_sig", "wide_sig"} <= set(c.columns)
    assert not c.loc["dr-nominal", "direction_same"] and not c.loc["dr-nominal", "significance_same"]
    assert c.loc["rma-rma_const_z", "default_paired_sig"] == "+" and c.loc["rma-rma_const_z", "wide_paired_sig"] == "n.s."
    md = "\n".join(mra.side_by_side_md(c.reset_index(), ("default", "wide"), ("Default", "Wide")))
    assert "direction differs in 1" in md and "Welch significance verdict differs in 2" in md
    assert "Default paired" in md and "**no**" in md


# ------------------------------------------------------------------------------------ feasible-only
def _feasibility_csv(path, best, threshold=500.0):
    pd.DataFrame({"param_idx": range(len(best)), "best_return": best, "best_run": ["dr/seed_1"] * len(best),
                  "infeasible": [b < threshold for b in best], "min_gain": 0.5, "weakest_actuator_name": "leg_joint",
                  "mean_gain": 0.8, "mass_scale": 1.0, "friction_scale": 1.0}).to_csv(path, index=False)


def test_feasible_only_removes_sets_and_checks_the_list(tmp_path):
    mra = _load("mra", "scripts/report/make_report_assets.py")
    mra.GENERATED.clear()
    mra.STATS_NOTES.clear()
    root = _root(tmp_path)
    for s in (1, 2, 3):
        _run(root, "dr", s, returns=[100.0 + s, 600.0 + s, 700.0 + s])
        _run(root, "oracle", s, returns=[200.0 + s, 800.0 + 3 * s, 900.0 + s])
    roots = {"screen": str(root), "frozen": str(root), "enclr": "", "kl005": "", "nokl": ""}
    per_seed, mats = mra.load_all(roots, 1000)
    pw = mra.pairwise_rows(per_seed, [("oracle", "dr")], mra.COMPARE_METRICS)
    out = tmp_path / "out"
    out.mkdir()
    feas = tmp_path / "feasibility.csv"
    _feasibility_csv(feas, [203.0, 809.0, 903.0])                                    # set 0 infeasible
    df = mra.feasible_only(roots, 1000, mats, feas, [("oracle", "dr")], pw, out, 500.0)
    ret = df[df.metric == "return"].iloc[0]
    expect = np.mean([(800 + 3 * s + 900 + s) / 2 for s in (1, 2, 3)]) - np.mean([(600 + s + 700 + s) / 2
                                                                                    for s in (1, 2, 3)])
    assert ret["diff"] == pytest.approx(expect)
    assert pd.read_csv(out / "infeasible_sets.csv").param_idx.tolist() == [0]
    md = (out / "pairwise_feasible_only.md").read_text(encoding="utf-8")
    assert "Infeasible: 1 / 3 sets" in md and "no multiple-comparison correction" in md
    assert (out / "pairwise_feasible_only_vs_all.csv").exists() and mra.STATS_NOTES
    _feasibility_csv(feas, [203.0, 409.0, 903.0])                                    # disagrees with the eval CSVs
    with pytest.raises(SystemExit):
        mra.feasible_only(roots, 1000, mats, feas, [("oracle", "dr")], pw, out, 500.0)


def test_fig_narrow_vs_wide_writes_figure_and_values(tmp_path):
    mra = _load("mra", "scripts/report/make_report_assets.py")
    mra.GENERATED.clear()
    mra.CAPTIONS.clear()

    def main(n, shift):
        return pd.DataFrame([{"method": m, "n_seeds": n, "return": 500 + shift + 50 * i, "return_lo": 450 + shift + 50 * i,
                              "return_hi": 550 + shift + 50 * i} for i, m in enumerate(["nominal", "dr", "oracle", "rma"])])

    narrow = tmp_path / "narrow"
    narrow.mkdir()
    main(20, 0).to_csv(narrow / "main_table.csv", index=False)
    cmp_ = pd.DataFrame([{"pair": p, "metric": "return", "default_diff": 10.0, "default_welch_lo": -5.0,
                          "default_welch_hi": 25.0, "default_n": 20, "wide_diff": 30.0, "wide_welch_lo": 5.0,
                          "wide_welch_hi": 55.0, "wide_n": 10} for p in ["dr-nominal", "rma-dr", "oracle-dr"]])
    out = tmp_path / "out"
    out.mkdir()
    mra.fig_narrow_vs_wide(main(10, -100), narrow / "main_table.csv", cmp_, out)
    for f in ["fig_narrow_vs_wide.png", "fig_narrow_vs_wide.pdf", "fig_narrow_vs_wide_nocap.png",
              "narrow_vs_wide_plotted.csv"]:
        assert (out / f).exists(), f
    v = pd.read_csv(out / "narrow_vs_wide_plotted.csv")
    assert len(v[v.panel == "return"]) == 8 and len(v[v.panel == "difference"]) == 6
    assert set(v.n_seeds) == {10, 20}


# ------------------------------------------------------------------------------------ real runs
@pytest.mark.skipif(not (WIDE / "analysis_full" / "phase2_pairs.csv").exists(),
                    reason="needs the local wide-range results in runs/")
def test_wide_numbers_match_the_full_gap_analysis():
    mra = _load("mra", "scripts/report/make_report_assets.py")
    roots = {"screen": str(WIDE), "frozen": str(WIDE), "enclr": "", "kl005": "", "nokl": ""}
    per_seed, mats = mra.load_all(roots, 1000)
    assert all(len(per_seed[m]) == 10 for m in mra.MAIN_ROWS)
    pw = mra.pairwise_rows(per_seed, mra.parse_pairs(["dr:nominal", "rma:dr", "oracle:dr", "rma:rma_const_z"]))
    ref = pd.read_csv(WIDE / "analysis_full" / "phase2_pairs.csv")
    m = pw.merge(ref, on=["pair", "metric"], suffixes=("", "_ref"))
    assert len(m) == 16 and np.allclose(m["diff"], m["diff_ref"]) and np.allclose(m.welch_lo, m.welch_lo_ref)
    feas = pd.read_csv(WIDE / "analysis_full" / "feasibility.csv")
    assert (mra.infeasible_from_mats(mats, mra.MAIN_ROWS, 500.0) == feas.infeasible.to_numpy()).all()
