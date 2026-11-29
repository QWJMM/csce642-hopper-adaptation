"""Report assets: naming/colours, normalized score + bootstrap, curve binning, AUC, and consistency with
the existing gap summaries (the last one needs the local runs/ directory and is skipped without it)."""

import importlib.util
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dr_adapt.eval.report import FEATURES, METHODS, auc, bin_series, curve_band, normalized_score, savefig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def test_every_method_and_feature_has_a_unique_colour_and_label():
    required = ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma", "rma_true_z", "rma_const_z",
                "hmlp_enclr", "hmlp_kl005", "hmlp_nokl"]
    assert set(required) <= set(METHODS)
    colours = [m.color for m in METHODS.values()]
    assert len(colours) == len(set(c.lower() for c in colours))            # unique per method
    labels = [m.label for m in METHODS.values()]
    assert len(labels) == len(set(labels)) and all(labels)
    assert METHODS["history_mlp"].label == "History-MLP (learned encoder)"
    assert METHODS["hmlp_frozen"].label == "History-MLP (frozen encoder)"
    feat_colours = [c for _, c in FEATURES.values()]
    assert len(feat_colours) == len(set(feat_colours))                     # unique among probe features


def test_normalized_score_formula_and_bootstrap():
    rng = np.random.default_rng(0)
    dr = rng.normal(800, 20, 10)
    oracle = rng.normal(1200, 20, 10)
    m = rng.normal(1000, 20, 10)
    r = normalized_score(m, dr, oracle, n_boot=10_000, seed=0)
    assert r["score"] == pytest.approx((m.mean() - dr.mean()) / (oracle.mean() - dr.mean()))
    assert r["ci_lo"] < r["score"] < r["ci_hi"] and r["n_boot"] == 10_000
    assert r["denominator"] == pytest.approx(oracle.mean() - dr.mean())
    assert not r["denominator_unstable"] and r["den_ci_lo"] > 0
    # identical inputs -> identical bootstrap (seeded), and exact 0 / 1 anchors
    assert normalized_score(m, dr, oracle, seed=0)["ci_lo"] == r["ci_lo"]
    assert normalized_score(dr, dr, oracle)["score"] == 0.0
    assert normalized_score(oracle, dr, oracle)["score"] == pytest.approx(1.0)


def test_normalized_score_flags_unstable_denominator():
    rng = np.random.default_rng(1)
    dr = rng.normal(900, 150, 10)
    oracle = dr.mean() + 30 + rng.normal(0, 150, 10)    # Oracle - DR small relative to seed noise
    r = normalized_score(rng.normal(950, 150, 10), dr, oracle, n_boot=5000)
    assert r["denominator_unstable"]
    assert r["den_ci_lo"] <= 0 <= r["den_ci_hi"] or r["den_near_zero_frac"] > 0.05


def test_bin_series_aligns_seeds_with_different_step_grids():
    # seed A logs every 2048 steps, seed B every 1000 steps; both must land on the same 20k grid
    sa = np.arange(1, 50) * 2048
    sb = np.arange(1, 101) * 1000
    ba = bin_series(sa, np.ones_like(sa, dtype=float) * 5.0, 20_000, 100_000)
    bb = bin_series(sb, sb / 1000.0, 20_000, 100_000)
    assert list(ba.index) == list(bb.index) == [20_000, 40_000, 60_000, 80_000, 100_000]
    assert (ba.dropna() == 5.0).all()
    # seed B, bin (0, 20k]: values 1..20 -> mean 10.5; bin (80k, 100k]: 81..100 -> 90.5
    assert bb.loc[20_000] == pytest.approx(10.5) and bb.loc[100_000] == pytest.approx(90.5)
    band = curve_band([ba, bb])
    assert band.loc[band.step == 20_000, "mean"].iloc[0] == pytest.approx((5.0 + 10.5) / 2)
    assert (band.n_seeds <= 2).all()
    # NaN episodic returns (no finished episode) are ignored, empty bins stay NaN
    bn = bin_series([1000, 2000, 30_000], [np.nan, 4.0, np.nan], 20_000, 60_000)
    assert bn.loc[20_000] == 4.0 and np.isnan(bn.loc[40_000]) and np.isnan(bn.loc[60_000])


def test_auc():
    b = pd.Series([1.0, 2.0, 3.0, 4.0], index=[10, 20, 30, 40])
    assert auc(b, 20, 10) == 30.0
    assert auc(b, 40, 10) == 100.0
    assert np.isnan(auc(pd.Series([1.0, np.nan], index=[10, 20]), 20, 10))


def test_savefig_writes_png_and_pdf(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    paths = savefig(fig, tmp_path / "x")
    plt.close(fig)
    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.exists() for p in paths)


@pytest.mark.skipif(not (RUNS / "screen_hopper" / "analysis" / "gap_summary.md").exists()
                    or not (RUNS / "hmlp_frozen_analysis" / "gap_summary.md").exists(),
                    reason="needs the local experiment results in runs/")
def test_main_numbers_match_existing_gap_summaries(tmp_path):
    spec = importlib.util.spec_from_file_location("mra", ROOT / "scripts" / "report" / "make_report_assets.py")
    mra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mra)
    roots = {"screen": RUNS / "screen_hopper", "frozen": RUNS / "hmlp_frozen", "enclr": RUNS / "hmlp_enclr",
             "kl005": RUNS / "hmlp_kl005", "nokl": RUNS / "hmlp_nokl"}
    per_seed, _ = mra.load_all(roots, 1000)
    pw = mra.pairwise(per_seed, tmp_path, roots)

    def diff(pair, metric="return"):
        return float(pw[(pw.pair == pair) & (pw.metric == metric)]["diff"].iloc[0])

    # the headline numbers quoted in the report, read from the existing markdown summaries
    for f, pair in [(RUNS / "screen_hopper" / "analysis" / "gap_summary.md", "rma-history_mlp"),
                    (RUNS / "hmlp_frozen_analysis" / "gap_summary.md", "hmlp_frozen-history_mlp"),
                    (RUNS / "hmlp_frozen_analysis" / "gap_summary.md", "rma-hmlp_frozen"),
                    (RUNS / "screen_hopper" / "analysis" / "gap_summary.md", "history_mlp-dr")]:
        ref = float(re.search(rf"^\s*{re.escape(pair)}\s+return\s+(-?[\d.]+)", f.read_text(encoding="utf-8"),
                              re.M).group(1))
        assert diff(pair) == pytest.approx(ref, abs=0.01)
    # headline numbers of the current runs/ (Windows replication, 20 seeds). The original Mac build (10 seeds) had
    # rma-history_mlp = 339.72 and hmlp_frozen-history_mlp = 344.74 (not part of this repository).
    assert diff("rma-history_mlp") == pytest.approx(312.79, abs=0.01)
    assert diff("rma-hmlp_frozen") == pytest.approx(214.72, abs=0.01)
    assert diff("history_mlp-dr") == pytest.approx(-247.62, abs=0.01)
    # and every overlapping number of the existing phase2_pairs.csv files (diff and Welch bounds)
    chk = mra.consistency_check(pw, [RUNS / "screen_hopper" / "analysis" / "phase2_pairs.csv",
                                     RUNS / "hmlp_frozen_analysis" / "phase2_pairs.csv"], [], tmp_path)
    assert len(chk) > 50 and (chk.abs_diff <= 0.01).all()


def _mra():
    spec = importlib.util.spec_from_file_location("mra", ROOT / "scripts" / "report" / "make_report_assets.py")
    mra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mra)
    return mra


def test_compare_runs_direction_and_significance():
    mra = _mra()
    cols = ["pair", "metric", "diff", "welch_lo", "welch_hi", "n_a", "n_b", "paired_lo", "paired_hi"]
    nan = float("nan")
    mac = pd.DataFrame([["a-b", "return", 10.0, 2.0, 18.0, 10, 10, nan, nan],
                        ["c-b", "return", -5.0, -20.0, 10.0, 10, 10, nan, nan],
                        ["d-b", "return", 3.0, 1.0, 5.0, 10, 10, 0.5, 5.5],
                        ["only_mac-b", "return", 1.0, 0.0, 2.0, 10, 10, nan, nan]], columns=cols)
    win = pd.DataFrame([["a-b", "return", 12.0, 5.0, 19.0, 20, 20, nan, nan],
                        ["c-b", "return", 4.0, 1.0, 7.0, 20, 20, nan, nan],
                        ["d-b", "return", 2.0, -1.0, 5.0, 20, 20, 0.2, 3.8],
                        ["a-b", "length", 1.0, 0.0, 2.0, 20, 20, nan, nan]], columns=cols)
    c = mra.compare_runs(mac, win, metrics=["return"]).set_index("pair")
    assert list(c.index) == ["a-b", "c-b", "d-b"]                    # only pairs present in both, chosen metrics
    assert c.loc["a-b", "direction_same"] and c.loc["a-b", "significance_same"]
    assert not c.loc["c-b", "direction_same"] and not c.loc["c-b", "significance_same"]
    assert (c.loc["c-b", "mac_sig"], c.loc["c-b", "win_sig"]) == ("n.s.", "+")
    assert c.loc["d-b", "direction_same"] and not c.loc["d-b", "significance_same"]
    assert c.loc["d-b", "paired_significance_same"] == True  # noqa: E712  (both paired intervals exclude 0)
    assert mra._sig(-3.0, -1.0) == "−" and mra._sig(nan, 1.0) == "n/a"


def _fake_phase3_dir(d: Path):
    d.mkdir(parents=True)
    rows = [{"method": m, "seed": s, "condition": c, "return": 100.0 * s, "length": 50, "fall": 1.0}
            for m in ["dr", "hmlp_frozen"] for s in (1, 2) for c in ["nominal", "mass=0.5"]]
    pd.DataFrame(rows).to_csv(d / "extrap_per_seed.csv", index=False)
    ch = [{"method": m, "seed": s, "condition": "leg->0.3@300", "reached_frac": 1.0, "n_eps": 10,
           "d_survival_after": -s} for m in ["dr", "hmlp_frozen"] for s in (1, 2)]
    pd.DataFrame(ch).to_csv(d / "change_per_seed_t300.csv", index=False)
    (d / "phase3_summary.md").write_text("number of pairwise intervals in this report: 7\n", encoding="utf-8")


def test_only_phase3_updates_readme_captions_and_manifest(tmp_path):
    mra = _mra()
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit):                                  # needs a full build first
        mra.main(["--out", str(out), "--only-phase3", "--phase3", str(tmp_path / "p3")])
    mra.GENERATED.clear()
    mra.CAPTIONS.clear()
    mra.note(out / "main_table.md", "main table", "x")
    mra.CAPTIONS["fig_main_returns"] = "cap"
    p3 = tmp_path / "p3"
    mra.finalize(out, {"n_boot": 10, "phase3": str(p3)}, ["other", mra.phase3_missing_note(p3)], ["variants skipped"])
    with pytest.raises(SystemExit):                                  # no Phase 3 outputs yet
        mra.main(["--out", str(out), "--only-phase3", "--phase3", str(p3)])
    _fake_phase3_dir(p3)
    mra.main(["--out", str(out), "--only-phase3", "--phase3", str(p3)])
    for f in ["fig_phase3.png", "fig_phase3.pdf", "fig_phase3_nocap.png", "phase3_plotted.csv"]:
        assert (out / f).exists(), f
    plotted = pd.read_csv(out / "phase3_plotted.csv")
    assert {"dr", "hmlp_frozen"} == set(plotted.method)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "fig_phase3.png" in readme and "main_table.md" in readme and "variants skipped" in readme
    assert "no analysis outputs" not in readme and "- other" in readme
    caps = (out / "captions.md").read_text(encoding="utf-8")
    assert "## fig_phase3" in caps and "## fig_main_returns" in caps
    # running it again does not duplicate entries
    mra.main(["--out", str(out), "--only-phase3", "--phase3", str(p3)])
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    files = [g["file"] for g in man["generated"]]
    assert files.count("fig_phase3.png") == 1


@pytest.mark.skipif(not (RUNS / "screen_hopper" / "analysis" / "gap_summary.md").exists()
                    or not (RUNS / "hmlp_frozen_analysis" / "gap_summary.md").exists(),
                    reason="needs the local experiment results in runs/")
def test_full_build_without_variant_runs(tmp_path):
    """The History-MLP variant directories do not exist in this runs/: the build must skip them, not fail."""
    mra = _mra()
    out = tmp_path / "rep"
    missing = str(tmp_path / "does_not_exist")
    mra.main(["--out", str(out), "--enclr", missing, "--kl005", missing, "--nokl", missing, "--n-boot", "200",
              "--phase3", str(tmp_path / "no_phase3")])
    assert not (out / "fig_learning_curves_appendix.png").exists()
    assert (out / "fig_kl_trigger.png").exists() and (out / "kl_early_stop.md").exists()   # KL from task A
    assert not set(pd.read_csv(out / "normalized_score.csv").method) & {"hmlp_enclr", "hmlp_kl005", "hmlp_nokl"}
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "results_kl_variants/" in readme and "--only-phase3" in readme
    assert "PASS" in (out / "consistency_check.md").read_text(encoding="utf-8")
    assert not (out / "comparison_mac_vs_windows.csv").exists()
