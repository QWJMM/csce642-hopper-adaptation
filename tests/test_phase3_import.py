"""analyze_phase3.py --import / --extra-pairs / --out on synthetic per-run Phase 3 CSVs (no training)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
T0 = 30


def _load():
    spec = importlib.util.spec_from_file_location("analyze_phase3", ROOT / "scripts" / "analyze_phase3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_run(d: Path, ret: float, episodes: int = 2, seed_base: int = 777_000):
    """One seed directory with the files phase3_eval.py writes (extrapolation + change at T0)."""
    d.mkdir(parents=True)
    ex = [{"condition": c, "episode": e, "return": ret + e, "length": 100, "fall": 1.0}
          for c in ["nominal", "mass=0.5"] for e in range(episodes)]
    pd.DataFrame(ex).to_csv(d / "phase3_extrap.csv", index=False)
    ch, rw = [], []
    for e in range(episodes):
        ch.append({"condition": f"leg->0.3@{T0}", "episode": e, "return": ret, "length": 60, "reached_change": True,
                   "drop": 0.1, "fall_after": 1.0, "recovered": 1.0, "recovery_time": 25.0,
                   "d_survival_after": -ret / 100, "d_return_after": -ret / 10, "fell_within": 1.0,
                   "control_fell_within": 0.0})
        for cond in [f"leg->0.3@{T0}", f"leg->0.3@{T0} [control]"]:
            rw += [{"condition": cond, "episode": e, "t": t, "reward": 1.0} for t in range(60)]
    pd.DataFrame(ch).to_csv(d / f"phase3_change_t{T0}.csv", index=False)
    pd.DataFrame(rw).to_csv(d / f"phase3_change_rewards_t{T0}.csv", index=False)
    meta = {"extrap": {"settings": {"episodes": episodes, "seed_base": seed_base}},
            "change": {str(T0): {"settings": {"episodes": episodes, "t0": T0, "change_value": 0.3,
                                              "seed_base": seed_base, "within": 200, "control": True}}}}
    (d / "phase3_meta.json").write_text(json.dumps(meta))


def _roots(tmp_path, frozen_seed_base=777_000):
    main, other = tmp_path / "main", tmp_path / "other"
    for s, r in [(1, 1000.0), (2, 1200.0), (3, 1100.0)]:
        _fake_run(main / "dr" / f"seed_{s}", r)
        _fake_run(main / "history_mlp" / f"seed_{s}", r - 300)
        _fake_run(other / "history_mlp_frozen" / f"seed_{s}", r - 100, seed_base=frozen_seed_base)
    return main, other


def test_imported_method_and_extra_pairs(tmp_path):
    an = _load()
    main, other = _roots(tmp_path)
    out = tmp_path / "combined"
    an.main(["--root", str(main), "--out", str(out), "--methods", "dr", "history_mlp", "hmlp_frozen",
             "--import", f"hmlp_frozen={other / 'history_mlp_frozen'}",
             "--extra-pairs", "hmlp_frozen:dr", "hmlp_frozen:history_mlp"])
    summ = pd.read_csv(out / "extrap_summary.csv")
    assert set(summ.method) == {"dr", "history_mlp", "hmlp_frozen"}
    r = summ[(summ.method == "hmlp_frozen") & (summ.condition == "nominal")].iloc[0]
    assert r["return"] == pytest.approx(np.mean([900.5, 1100.5, 1000.5])) and r["n_seeds"] == 3
    pairs = pd.read_csv(out / "extrap_pairs.csv")
    assert {"history_mlp-dr", "hmlp_frozen-dr", "hmlp_frozen-history_mlp"} <= set(pairs.pair)
    p = pairs[(pairs.pair == "hmlp_frozen-dr") & (pairs.metric == "return") & (pairs.condition == "nominal")].iloc[0]
    assert p["diff"] == pytest.approx(-100.0)
    cp = pd.read_csv(out / f"change_pairs_t{T0}.csv")
    q = cp[(cp.pair == "hmlp_frozen-history_mlp") & (cp.metric == "d_survival_after")].iloc[0]
    assert q["diff"] == pytest.approx(-2.0)                       # -(r-100)/100 - (-(r-300)/100)
    summary = (out / "phase3_summary.md").read_text(encoding="utf-8")
    assert "hmlp_frozen" in summary and f"T0 = {T0}" in summary
    assert not (main / "analysis").exists()                       # --out: the root is not written to
    # without --extra-pairs only the default pairs are reported
    an.main(["--root", str(main), "--out", str(tmp_path / "plain"), "--methods", "dr", "history_mlp"])
    assert set(pd.read_csv(tmp_path / "plain" / "extrap_pairs.csv").pair) == {"history_mlp-dr"}


def test_import_with_different_phase3_settings_is_refused(tmp_path):
    an = _load()
    main, other = _roots(tmp_path, frozen_seed_base=1)
    with pytest.raises(SystemExit):
        an.main(["--root", str(main), "--out", str(tmp_path / "x"), "--methods", "dr", "hmlp_frozen",
                 "--import", f"hmlp_frozen={other / 'history_mlp_frozen'}"])
