"""Headroom screen: --mass-range plumbing (defaults unchanged) and scripts/headroom_summary.py on synthetic
evaluation results (region split, relative difference, range checks)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dr_adapt.config import default_config
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.evaluate import make_eval_param_set

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = {"gain_range": [0.3, 1.3], "mass_range": [0.7, 1.3], "friction_range": [0.5, 1.5]}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ --mass-range, defaults unchanged
def test_default_ranges_are_the_documented_ones():
    assert default_config()["randomization"] == DEFAULT
    assert RandomizationConfig().to_dict() == DEFAULT


def test_train_mass_range_flag_reaches_config_and_default_is_unchanged():
    train = _load("train", "scripts/train.py")
    base = ["--method", "dr", "--env-id", "Hopper-v5"]
    cfg0 = train.build_config(train.parse_args(base))
    assert cfg0 == default_config() | {"run": {**default_config()["run"], "method": "dr", "env_id": "Hopper-v5"}}
    assert cfg0["randomization"]["mass_range"] == [0.7, 1.3]
    cfg = train.build_config(train.parse_args(base + ["--mass-range", "0.5", "1.5", "--gain-range", "0.1", "1.5"]))
    assert cfg["randomization"] == {"gain_range": [0.1, 1.5], "mass_range": [0.5, 1.5], "friction_range": [0.5, 1.5]}


def test_check_run_config_detects_a_different_mass_range(tmp_path):
    chk = _load("check_run_config", "scripts/check_run_config.py")
    train = _load("train", "scripts/train.py")
    run = tmp_path / "dr" / "seed_1"
    run.mkdir(parents=True)
    args = ["--method", "dr", "--env-id", "Hopper-v5", "--total-steps", "1000", "--num-envs", "1"]
    (run / "config.yaml").write_text(yaml.safe_dump(train.build_config(train.parse_args(args + ["--mass-range", "0.5",
                                                                                               "1.5"]))))
    assert chk.main(["--run-dir", str(run), *args, "--mass-range", "0.5", "1.5"]) == 0
    assert chk.main(["--run-dir", str(run), *args]) == 1                     # default mass range requested


def test_make_eval_params_mass_range(tmp_path):
    mk = _load("make_eval_params", "scripts/make_eval_params.py")
    mk.main(["--env-id", "Hopper-v5", "--out", str(tmp_path / "default.json")])
    default = json.loads((tmp_path / "default.json").read_text())
    ref = make_eval_param_set("Hopper-v5", RandomizationConfig(), 50, default_config()["eval"]["eval_seed"])
    assert default == json.loads(json.dumps(ref))                           # no flag: identical to before
    mk.main(["--env-id", "Hopper-v5", "--gain-range", "0.1", "1.5", "--mass-range", "0.5", "1.5",
             "--out", str(tmp_path / "wide.json")])
    wide = json.loads((tmp_path / "wide.json").read_text())
    assert wide["ranges"] == {"gain_range": [0.1, 1.5], "mass_range": [0.5, 1.5], "friction_range": [0.5, 1.5]}
    mass = np.array([p["mass_scale"] for p in wide["params"]])
    gains = np.array([p["gains"] for p in wide["params"]])
    assert mass.min() >= 0.5 and mass.max() <= 1.5 and (mass < 0.7).any() and (mass > 1.3).any()
    assert gains.min() >= 0.1 and gains.max() <= 1.5 and gains.shape == (50, 3)


# ------------------------------------------------------------------ headroom_summary.py
def test_inside_ranges_and_region_masks():
    hs = _load("headroom_summary", "scripts/headroom_summary.py")
    p_in = {"gains": [0.3, 1.0, 1.3], "mass_scale": 0.7, "friction_scale": 1.5}           # bounds are inside
    p_gain = {"gains": [0.29, 1.0, 1.0], "mass_scale": 1.0, "friction_scale": 1.0}
    p_mass = {"gains": [1.0, 1.0, 1.0], "mass_scale": 1.31, "friction_scale": 1.0}
    assert hs.inside_ranges(p_in, DEFAULT)
    assert not hs.inside_ranges(p_gain, DEFAULT) and not hs.inside_ranges(p_mass, DEFAULT)
    m = hs.region_masks([p_in, p_gain, p_mass], DEFAULT)
    assert list(m["inside_default"]) == [True, False, False] and list(m["outside_default"]) == [False, True, True]


def _write_setting(d: Path, ranges: dict, params: list[dict], returns: dict, lengths: dict | None = None):
    """returns[method][seed] = list of per-parameter-set returns (2 identical episodes each)."""
    d.mkdir(parents=True)
    (d / "eval_params.json").write_text(json.dumps({"env_id": "Hopper-v5", "seed": 0, "ranges": ranges,
                                                    "params": params}))
    for m, by_seed in returns.items():
        for s, rets in by_seed.items():
            sd = d / m / f"seed_{s}"
            sd.mkdir(parents=True)
            (sd / "config.yaml").write_text(yaml.safe_dump({"randomization": ranges, "run": {"total_steps": 500_000}}))
            L = (lengths or {}).get(m, [1000] * len(rets))
            rows = [{"param_idx": i, "episode": e, "return": r, "length": L[i]} for i, r in enumerate(rets)
                    for e in range(2)]
            pd.DataFrame(rows).to_csv(sd / "eval_train_range.csv", index=False)


def _p(g, mass=1.0):
    return {"gains": [g, 1.0, 1.0], "mass_scale": mass, "friction_scale": 1.0}


def test_summary_region_split_and_relative_difference(tmp_path):
    hs = _load("headroom_summary", "scripts/headroom_summary.py")
    # narrow: 2 parameter sets; DR 100/200 per seed -> seed means 150, 250; Oracle +50 everywhere
    _write_setting(tmp_path / "narrow", DEFAULT, [_p(0.5), _p(1.0)],
                   {"dr": {1: [100, 200], 2: [200, 300]}, "oracle": {1: [150, 250], 2: [250, 350]}})
    wide = {**DEFAULT, "gain_range": [0.1, 1.5]}
    # wide_gain: sets 0 and 2 inside the default gain range, 1 and 3 outside (0.2 and 1.4)
    params = [_p(0.5), _p(0.2), _p(1.0), _p(1.4)]
    _write_setting(tmp_path / "wide_gain", wide, params,
                   {"dr": {1: [400, 100, 400, 100], 2: [600, 100, 600, 300], 3: [500, 100, 500, 200]},
                    "oracle": {1: [400, 300, 400, 300], 2: [600, 300, 600, 500], 3: [500, 300, 500, 400]}},
                   lengths={"dr": [1000, 200, 1000, 1000], "oracle": [1000] * 4})
    df, info = hs.main(["--root", str(tmp_path)])
    assert "wide_gain_mass" in info and "missing" in info["wide_gain_mass"]
    n = df[(df.setting == "narrow")]
    assert set(n.region) == {"all"}                                         # default ranges: no region split
    r = n[n.metric == "return"].iloc[0]
    assert r["dr_mean"] == pytest.approx(200) and r["oracle_mean"] == pytest.approx(250)
    assert r["diff"] == pytest.approx(50) and r["rel_diff"] == pytest.approx(0.25)
    assert r["n_dr"] == 2 and r["n_param_sets"] == 2
    w = df[(df.setting == "wide_gain") & (df.metric == "return")].set_index("region")
    assert w.loc["inside_default", "n_param_sets"] == 2 and w.loc["outside_default", "n_param_sets"] == 2
    assert w.loc["inside_default", "diff"] == pytest.approx(0.0)
    assert w.loc["inside_default", "rel_diff"] == pytest.approx(0.0)
    # outside: DR seed means 100, 200, 150 -> 150; Oracle 300, 400, 350 -> 350
    assert w.loc["outside_default", "dr_mean"] == pytest.approx(150)
    assert w.loc["outside_default", "diff"] == pytest.approx(200)
    assert w.loc["outside_default", "rel_diff"] == pytest.approx(200 / 150)
    assert w.loc["all", "diff"] == pytest.approx(100) and w.loc["all", "rel_diff"] == pytest.approx(100 / 325)
    assert w.loc["outside_default", "welch_lo"] < 200 < w.loc["outside_default", "welch_hi"]
    f = df[(df.setting == "wide_gain") & (df.metric == "fall")].set_index("region")
    assert f.loc["outside_default", "dr_mean"] == pytest.approx(0.5)       # param set 1 falls (length 200 < 1000)
    assert f.loc["inside_default", "dr_mean"] == 0.0 and f.loc["outside_default", "oracle_mean"] == 0.0
    md = (tmp_path / "headroom_summary.md").read_text(encoding="utf-8")
    assert "(2 of 4 parameter sets)" in md and "Screening only: 2/3 seeds per method and 500000 training steps" in md
    assert (tmp_path / "headroom_summary.csv").exists()


def test_summary_refuses_runs_trained_on_other_ranges(tmp_path):
    hs = _load("headroom_summary", "scripts/headroom_summary.py")
    _write_setting(tmp_path / "wide_gain", {**DEFAULT, "gain_range": [0.1, 1.5]}, [_p(0.5)],
                   {"dr": {1: [100]}, "oracle": {1: [150]}})
    cfg = tmp_path / "wide_gain" / "oracle" / "seed_1" / "config.yaml"
    cfg.write_text(yaml.safe_dump({"randomization": DEFAULT}))              # trained on the narrow range
    with pytest.raises(SystemExit):
        hs.main(["--root", str(tmp_path), "--settings", "wide_gain"])
