"""scripts/diagnose/kl_early_stop.py on synthetic progress.csv files: fractions, phase windows, 100k bins,
method summaries, Welch pairs, RMA phase-1 handling and the output files."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("kl_early_stop", ROOT / "scripts" / "diagnose" / "kl_early_stop.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_run(d: Path, steps, epochs, kl, method="dr", total=2_000_000, target_kl=0.02, update_epochs=10,
               with_epochs=True):
    d.mkdir(parents=True)
    cfg = {"ppo": {"update_epochs": update_epochs, "target_kl": target_kl},
           "run": {"method": method, "total_steps": total}, "rma": {"phase1_env_steps": 1_500_000}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    df = pd.DataFrame({"iteration": np.arange(1, len(steps) + 1), "global_step": steps, "approx_kl": kl})
    if with_epochs:
        df["epochs_done"] = epochs
    df.to_csv(d / "progress.csv", index=False)


def test_iteration_flags_and_window_boundaries():
    kl = _load()
    prog = pd.DataFrame({"global_step": [250_000, 500_000, 500_001, 1_000_000, 2_000_000],
                         "epochs_done": [10, 3, 10, 10, 1], "approx_kl": [0.03, 0.05, 0.01, 0.021, 0.019]})
    f = kl.iteration_flags(prog, update_epochs=10, target_kl=0.02)
    assert list(f["early"]) == [0, 1, 0, 0, 1]
    assert list(f["proxy"]) == [1, 1, 0, 1, 0]
    assert list(f["agree"]) == [0, 1, 1, 0, 0]
    # windows are (lo, hi]: step 500_000 belongs to 0-0.5M, 500_001 to 0.5-1.0M
    w = kl.window_stats(f, 0, 500_000)
    assert w["n_iter"] == 2 and w["early_stop_frac"] == 0.5 and w["mean_epochs_done"] == 6.5
    assert w["kl_proxy_frac"] == 1.0 and w["proxy_agreement"] == 0.5
    w = kl.window_stats(f, 500_000, 1_000_000)
    assert w["n_iter"] == 2 and w["early_stop_frac"] == 0.0 and w["kl_proxy_frac"] == 0.5
    assert kl.window_stats(f, 1_000_000, 1_500_000)["n_iter"] == 0
    assert np.isnan(kl.window_stats(f, 1_000_000, 1_500_000)["early_stop_frac"])
    # a log without epochs_done: actual quantities are NaN, the proxy is still computed
    g = kl.iteration_flags(prog.drop(columns="epochs_done"), 10, 0.02)
    assert g["early"].isna().all() and g["agree"].isna().all() and g["proxy"].sum() == 3


def test_end_to_end_synthetic_roots(tmp_path):
    kl = _load()
    steps = np.arange(1, 41) * 50_000                       # 40 iterations up to 2M, 10 per phase
    screen, frozen = tmp_path / "screen", tmp_path / "frozen"
    # dr: seed 1 stops early only in phase 2 (0.5-1.0M); seed 2 never
    e1 = np.where((steps > 500_000) & (steps <= 1_000_000), 4, 10)
    _write_run(screen / "dr" / "seed_1", steps, e1, np.where(e1 < 10, 0.03, 0.01))
    _write_run(screen / "dr" / "seed_2", steps, np.full(40, 10), np.full(40, 0.01))
    # history_mlp: always stops after 2 epochs; the proxy misses one iteration per seed
    for s in (1, 2):
        k = np.full(40, 0.05)
        k[0] = 0.01
        _write_run(screen / "history_mlp" / f"seed_{s}", steps, np.full(40, 2), k, method="history_mlp")
    # frozen encoder in another root; final-epoch crossings (epochs_done == 10 but approx_kl > target)
    for s in (1, 2):
        _write_run(frozen / "history_mlp_frozen" / f"seed_{s}", steps, np.full(40, 10),
                   np.where(steps <= 1_000_000, 0.03, 0.01), method="history_mlp")
    # rma: phase 1 only up to 1.5M (progress.csv stops there)
    s_rma = steps[steps <= 1_500_000]
    _write_run(screen / "rma" / "seed_1", s_rma, np.full(len(s_rma), 5), np.full(len(s_rma), 0.05), method="rma")
    out = tmp_path / "out"
    per_seed, summary, pairs, binned = kl.main(["--out", str(out), "--screen", str(screen), "--frozen", str(frozen)])

    def seed_val(m, s, w, q):
        return per_seed[(per_seed.method == m) & (per_seed.seed == s) & (per_seed.window == w)][q].iloc[0]

    assert seed_val("dr", 1, "all", "early_stop_frac") == pytest.approx(10 / 40)
    assert seed_val("dr", 1, "0.5-1.0M", "early_stop_frac") == 1.0
    assert seed_val("dr", 1, "0-0.5M", "early_stop_frac") == 0.0
    assert seed_val("dr", 1, "all", "mean_epochs_done") == pytest.approx((30 * 10 + 10 * 4) / 40)
    assert seed_val("history_mlp", 1, "all", "kl_proxy_frac") == pytest.approx(39 / 40)
    assert seed_val("history_mlp", 1, "all", "proxy_agreement") == pytest.approx(39 / 40)
    assert seed_val("hmlp_frozen", 2, "all", "early_stop_frac") == 0.0
    assert seed_val("hmlp_frozen", 2, "all", "kl_proxy_frac") == 0.5       # proxy over-counts final-epoch crossings
    assert seed_val("rma", 1, "1.0-1.5M", "n_iter") == 10
    assert seed_val("rma", 1, "1.5-2.0M", "n_iter") == 0
    assert np.isnan(seed_val("rma", 1, "1.5-2.0M", "early_stop_frac"))
    assert seed_val("rma", 1, "all", "early_stop_frac") == 1.0
    # method level: mean over seeds (dr: 0.25 and 0)
    r = summary[(summary.method == "dr") & (summary.window == "all") & (summary.quantity == "early_stop_frac")]
    assert r["mean"].iloc[0] == pytest.approx(0.125) and r["n_seeds"].iloc[0] == 2
    assert r["ci_lo"].iloc[0] < 0.125 < r["ci_hi"].iloc[0]
    # pairs: exactly the three requested, difference of seed means
    assert list(dict.fromkeys(pairs.pair)) == ["history_mlp-dr", "hmlp_frozen-dr", "history_mlp-hmlp_frozen"]
    p = pairs[(pairs.pair == "history_mlp-dr") & (pairs.window == "all") & (pairs.quantity == "early_stop_frac")]
    assert p["diff"].iloc[0] == pytest.approx(1.0 - 0.125)
    # 100k bins: 20 bins; dr bin (500k, 600k] is all early for seed 1 and none for seed 2
    b = binned[(binned.method == "dr") & (binned.quantity == "early_stop_frac")]
    assert len(b) == 20 and list(b.step[:2]) == [100_000, 200_000]
    assert b[b.step == 600_000]["mean"].iloc[0] == pytest.approx(0.5)
    assert b[b.step == 500_000]["mean"].iloc[0] == 0.0                  # step 500_000 is in bin (400k, 500k]
    rb = binned[(binned.method == "rma") & (binned.quantity == "early_stop_frac")]
    assert (rb[rb.step > 1_500_000].n_seeds == 0).all()
    for f in ["kl_early_stop.csv", "kl_early_stop.md", "kl_early_stop_per_seed.csv", "kl_early_stop_pairs.csv",
              "kl_early_stop_binned.csv", "fig_kl_trigger.png", "fig_kl_trigger.pdf"]:
        assert (out / f).exists(), f
    assert "n/a" in (out / "kl_early_stop.md").read_text(encoding="utf-8")   # RMA 1.5-2.0M


def test_mixed_settings_are_refused(tmp_path):
    kl = _load()
    steps = np.arange(1, 5) * 500_000
    _write_run(tmp_path / "s" / "dr" / "seed_1", steps, np.full(4, 10), np.full(4, 0.01))
    _write_run(tmp_path / "s" / "oracle" / "seed_1", steps, np.full(4, 10), np.full(4, 0.01), target_kl=0.05)
    with pytest.raises(SystemExit):
        kl.main(["--out", str(tmp_path / "o"), "--screen", str(tmp_path / "s"), "--frozen", str(tmp_path / "f")])
