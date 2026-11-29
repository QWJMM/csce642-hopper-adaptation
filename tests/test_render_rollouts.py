"""scripts/report/render_rollouts.py: rendering leaves the trajectory unchanged, the fixed selection rules, frame
timing, and the comic-strip frames / step labels (synthetic policies and data; the last test needs runs/)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dr_adapt.algos.normalization import ObsNormalizer
from dr_adapt.algos.ppo import Agent
from dr_adapt.envs.factory import make_env
from dr_adapt.envs.randomization import DynParams, RandomizationConfig

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "runs" / "headroom_2m" / "wide_gain_mass"
WIDE_CFG = {"gain_range": [0.1, 1.5], "mass_range": [0.5, 1.5], "friction_range": [0.5, 1.5]}


def _rr():
    spec = importlib.util.spec_from_file_location("render_rollouts", ROOT / "scripts" / "report" / "render_rollouts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_rollouts"] = mod          # dataclasses look the module up while the class is created
    spec.loader.exec_module(mod)
    return mod


def _random_policy(seed=0):
    torch.manual_seed(seed)
    agent = Agent(11, 3)
    with torch.no_grad():                       # larger output weights so the hopper actually moves
        agent.actor_mean[-1].weight.mul_(100)
    norm = ObsNormalizer(11)
    norm.rms.mean[:] = np.random.default_rng(seed).normal(0, 0.1, 11)
    meta = {"env_id": "Hopper-v5", "method": "dr", "randomization": WIDE_CFG}
    return agent, norm, meta


# ------------------------------------------------------------------------------------ rendering
def test_make_env_default_does_not_render():
    env = make_env("Hopper-v5", "dr", RandomizationConfig.from_dict(WIDE_CFG), mode="fixed",
                   fixed_params=DynParams.nominal(3))
    assert env.render_mode is None
    env2 = make_env("Hopper-v5", "dr", RandomizationConfig.from_dict(WIDE_CFG), mode="fixed",
                    fixed_params=DynParams.nominal(3), render_mode="rgb_array", render_size=(64, 48))
    env2.reset(seed=0)
    assert env2.render().shape == (48, 64, 3)


@pytest.mark.parametrize("change", [None, {"change_at_step": 20, "change_actuator": 1, "change_value": 0.3}])
def test_rendering_does_not_change_the_trajectory(change):
    rr = _rr()
    agent, norm, meta = _random_policy()
    params = DynParams(np.array([1.2, 0.4, 0.9]), mass_scale=0.8, friction_scale=1.3)
    plain = rr.run_episode(agent, norm, meta, "dr", 1, params, 123, change=change, max_steps=80)
    rend = rr.run_episode(agent, norm, meta, "dr", 1, params, 123, render_steps="all", size=64, change=change,
                          max_steps=80)
    assert plain.length == rend.length > 10 and not plain.frames and len(rend.frames) == rend.length + 1
    assert all(np.array_equal(a, b) for a, b in zip(plain.obs, rend.obs))           # bit for bit
    assert plain.rewards == rend.rewards and plain.ret == rend.ret
    assert rr.same_trajectory(plain, rend)
    other = rr.run_episode(agent, norm, meta, "dr", 1, params, 124, max_steps=80)   # different episode seed
    assert not rr.same_trajectory(plain, other)


def test_episode_return_matches_eval_accumulation():
    rr = _rr()
    agent, norm, meta = _random_policy(1)
    ep = rr.run_episode(agent, norm, meta, "dr", 1, DynParams.nominal(3), 5)
    from dr_adapt.eval.evaluate import run_episode as eval_run_episode
    env = make_env("Hopper-v5", "dr", RandomizationConfig.from_dict(WIDE_CFG), mode="fixed",
                   fixed_params=DynParams.nominal(3))
    ret, length = eval_run_episode(env, agent, norm, seed=5)
    assert ep.ret == ret and ep.length == length                                    # exactly, not approximately
    assert ep.cumret(ep.length) == ret and ep.cumret(0) == 0.0


# ------------------------------------------------------------------------------------ selection rules
def test_select_seed_rank_and_ties():
    rr = _rr()
    means = {s: v for s, v in zip(range(1, 11), [50, 10, 90, 30, 70, 20, 80, 40, 60, 100])}
    assert rr.select_seed(means) == 1                                               # value 50 = 5th of 10
    assert rr.select_seed({3: 1.0, 1: 1.0, 2: 1.0, 4: 1.0}) == 2                    # ties -> by seed: 1,2,3,4 -> 2nd
    assert rr.select_seed({7: 5.0, 2: 9.0, 5: 1.0}) == 7                            # odd n: the median


def test_select_param_sets():
    rr = _rr()
    gap = np.array([5.0, 40.0, 10.0, 300.0, -2.0, 20.0, 1.0])
    infeasible = np.array([False, False, True, False, False, True, False])
    best = np.array([900, 800, 450, 1500, 700, 300, 600.0])
    s = rr.select_param_sets(gap, infeasible, best)
    # feasible gaps: idx0 5, idx1 40, idx3 300, idx4 -2, idx6 1 -> sorted -2,1,5,40,300 -> median 5 (idx 0)
    assert s == {"typical": 0, "largest_gap": 3, "failure": 5}
    # even number of feasible sets -> LOWER median; ties in the gap -> smaller param_idx
    s2 = rr.select_param_sets(np.array([1.0, 3.0, 3.0, 2.0, 9.0]), np.array([0, 0, 0, 0, 1], bool),
                              np.array([600, 600, 600, 600, 100.0]))
    assert s2["typical"] == 3 and s2["largest_gap"] == 4 and s2["failure"] == 4      # sorted 1,2,3,3 -> 2 (idx 3)
    s3 = rr.select_param_sets(np.array([1.0, 3.0, 3.0, 0.0]), np.array([0, 0, 0, 1], bool), np.array([600] * 4))
    assert s3["largest_gap"] == 1                                                    # tie on the max -> smaller idx
    with pytest.raises(ValueError):
        rr.select_param_sets(np.ones(3), np.zeros(3, bool), np.ones(3))


def _fake_root(tmp_path, n_params=4, n_seeds=10):
    """dr / oracle / rma eval CSVs: return = base(method, param) + 10 * seed (both episodes equal)."""
    root = tmp_path / "root"
    base = {"dr": [600, 300, 700, 1000], "oracle": [650, 320, 900, 1300], "rma": [610, 310, 800, 1100]}
    for m, b in base.items():
        for s in range(1, n_seeds + 1):
            d = root / m / f"seed_{s}"
            d.mkdir(parents=True)
            rows = [{"param_idx": p, "episode": e, "return": b[p] + 10 * s + (5 if m == "rma" and s == 4 else 0),
                     "length": 100} for p in range(n_params) for e in range(2)]
            pd.DataFrame(rows).to_csv(d / "eval_train_range.csv", index=False)
    return root


def test_selections_on_synthetic_evaluation(tmp_path):
    rr = _rr()
    root = _fake_root(tmp_path)
    # best per param over all runs: p0 750, p1 420 (<500 -> infeasible), p2 1000, p3 1400
    inf = tmp_path / "inf.csv"
    pd.DataFrame({"param_idx": [1]}).to_csv(inf, index=False)
    sel = rr.selections(root, 1000, inf)
    assert np.flatnonzero(sel["infeasible"]).tolist() == [1]
    assert sel["seeds"] == {"dr": 5, "rma": 5, "oracle": 5}       # seed means increase with seed -> 5th = seed 5
    # gap = oracle - dr: p0 50, p2 200, p3 300 (feasible) -> lower median 200 (p2); largest 300 (p3); failure p1
    assert sel["sets"] == {"typical": 2, "largest_gap": 3, "failure": 1}
    assert sel["gap"][1] == pytest.approx(20.0)
    pd.DataFrame({"param_idx": [1, 2]}).to_csv(inf, index=False)
    with pytest.raises(SystemExit):                               # disagrees with the evaluation CSVs
        rr.selections(root, 1000, inf)


# ------------------------------------------------------------------------------------ frames and strips
def test_frame_skip_close_to_real_time():
    rr = _rr()
    assert rr.frame_skip(0.008) == (4, 31.25)                     # Hopper-v5: dt = 0.008 s
    assert rr.frame_skip(0.05) == (1, 20.0)


def test_strip_steps():
    rr = _rr()
    assert rr.strip_steps(1000) == [0, 200, 400, 600, 800, 1000]
    assert rr.strip_steps(137) == [0, 27, 55, 82, 110, 137]
    assert len(rr.strip_steps(3)) == 6 and rr.strip_steps(3)[-1] == 3


def _fake_episode(rr, length, fell, size=32):
    ep = rr.Episode("dr", 3, 10, DynParams.nominal(3))
    ep.rewards = [1.5] * length
    ep.terminated, ep.truncated = fell, not fell
    ep.frames = {t: np.full((size, size, 3), t % 255, np.uint8) for t in range(length + 1)}
    return ep


def test_comic_strip_frames_and_labels(tmp_path):
    rr = _rr()
    a, b = _fake_episode(rr, 137, True), _fake_episode(rr, 1000, False)
    labels = rr.save_strip(tmp_path / "strip", [("DR", a, rr.strip_steps(a.length)),
                                                ("Oracle", b, rr.strip_steps(b.length))], "title")
    assert (tmp_path / "strip.png").exists() and (tmp_path / "strip.pdf").exists()
    assert len(labels) == 12
    row_a = [x for x in labels if x["row"] == "DR"]
    assert [x["step"] for x in row_a] == [0, 27, 55, 82, 110, 137]
    assert row_a[-1]["label"] == "t = 137 (fell)" and row_a[0]["label"] == "t = 0"
    assert [x["step"] for x in labels if x["row"] == "Oracle"] == [0, 200, 400, 600, 800, 1000]
    from PIL import Image
    assert Image.open(tmp_path / "strip.png").info["dpi"][0] == pytest.approx(300, abs=1)
    # change strip: requested steps after the end show the held last frame, labelled as such
    labels = rr.save_strip(tmp_path / "s2", [("RMA", a, [100, 150, 200, 300, a.length])], "t")
    assert [x["step"] for x in labels] == [100, 137, 137, 137, 137]
    assert labels[2]["label"] == "t = 200: ended at 137" and labels[4]["label"] == "t = 137 (fell)"


def test_panel_holds_last_frame_and_marks_the_fall():
    rr = _rr()
    ep = _fake_episode(rr, 50, True, size=96)
    before = rr.panel_image(ep, 48, "DR")
    at_end, after = rr.panel_image(ep, 50, "DR"), rr.panel_image(ep, 70, "DR")
    assert np.array_equal(at_end, after) and not np.array_equal(before, at_end)
    assert ep.cumret(50) == pytest.approx(75.0)
    frames = list(rr.side_by_side_frames([ep, _fake_episode(rr, 20, True, size=96)], ["A", "B"], "h", 4, 31.25))
    assert len(frames) == len(range(0, 50, 4)) + 1 + int(round(rr.HOLD_S * 31.25))
    head = rr.header_image(192, "h")
    assert frames[0].shape == (head.shape[0] + 96, 192, 3)


# ------------------------------------------------------------------------------------ revision 2
def test_frames_are_stored_compressed_and_restored_exactly():
    rr = _rr()
    a = np.random.default_rng(0).integers(0, 255, (40, 30, 3), dtype=np.uint8)
    ep = rr.Episode("dr", 1, 1, DynParams.nominal(3))
    ep.frames[0] = rr.pack(a)
    assert isinstance(ep.frames[0], tuple) and np.array_equal(rr.get_frame(ep, 0), a)


def test_freeze_and_slow_motion_frame_schedule():
    rr = _rr()
    sched = rr.video_steps_with_hold(400, 4, 31.25, freeze=(150, 1.0, "x"))
    steps = [t for t, _ in sched]
    frozen = [t for t, f in sched if f]
    assert 150 in steps and frozen == [150] * 31                  # 150 is not a multiple of 4 but is shown
    assert steps.index(150) < len(steps) - 1 and steps[steps.index(150) + 32] == 152      # then play resumes
    assert steps[-1] == 400 and steps.count(400) == 1 + int(round(rr.HOLD_S * 31.25))
    slow = rr.video_steps_with_hold(400, 1, 31.25, freeze=(150, 1.0, "x"))
    assert [t for t, f in slow if not f][:401] == list(range(401))  # every step: 0.25x at the same fps
    assert rr.frame_skip(0.008)[0] * rr.SLOW == 1                   # slow version = 1 step per frame


def test_freeze_banner_only_on_frozen_frames():
    rr = _rr()
    ep = _fake_episode(rr, 200, True, size=96)
    frames = list(rr.side_by_side_frames([ep], ["A"], "h", 4, 31.25, freeze=(150, 1.0, "leg motor weakened")))
    sched = rr.video_steps_with_hold(200, 4, 31.25, freeze=(150, 1.0, "x"))
    i_plain = [k for k, (t, f) in enumerate(sched) if t == 150 and not f][0]
    i_frozen = i_plain + 1
    assert not np.array_equal(frames[i_plain], frames[i_frozen])     # banner drawn
    assert np.array_equal(frames[i_frozen], frames[i_frozen + 5])    # held


def test_title_bar_wraps_with_margins():
    rr = _rr()
    long = "Typical case: parameter set #15, Oracle − DR = +74.3 (mean of 10 seeds)\n" + "gains: thigh 1.379 " * 8
    bar = rr.header_image(1152, long)
    assert bar.shape[0] > rr.header_image(1152, "short").shape[0]   # two or more lines
    dark = np.array([25, 25, 25])
    assert (bar[:, : rr.MARGIN - 2] == dark).all() and (bar[:, -(rr.MARGIN - 2):] == dark).all()   # margins empty
    from PIL import ImageDraw, Image
    lines = rr.wrap_text(ImageDraw.Draw(Image.new("RGB", (1, 1))), long, 1152 - 2 * rr.MARGIN, 15)
    assert len(lines) >= 2 and lines[0].startswith("Typical case")


def test_captions_follow_the_episode_facts():
    rr = _rr()

    def ep(m, length, fell, ret):
        e = rr.Episode(m, 1, 1, DynParams.nominal(3))
        e.rewards = [ret / length] * length
        e.terminated, e.truncated = fell, not fell
        return e

    means = {"dr": 1260.2, "rma": 1519.6, "oracle": 1334.6}
    row = [ep("dr", 598, True, 1933.3), ep("rma", 320, True, 1030.3), ep("oracle", 364, True, 1188.7)]
    cap = rr.clip_caption("typical", row, means, 74.3, 3000.0)
    assert "Single episode" in cap and "+74.3" in cap and "the reverse of" in cap
    assert "DR 1260.2, RMA 1519.6, Oracle 1334.6" in cap
    assert rr.order_phrase({"a": 3, "b": 2}, {"a": 30, "b": 20}) == "the same as"
    assert rr.order_phrase({"a": 3, "b": 2, "c": 1}, {"a": 1, "b": 3, "c": 2}) == "different from"
    row2 = [ep("dr", 262, True, 716.4), ep("rma", 1000, False, 2515.9), ep("oracle", 331, True, 915.5)]
    cap2 = rr.clip_caption("largest_gap", row2, means, 767.9, 3000.0)
    assert "Oracle seed falls at t = 331" in cap2 and "RMA lasts until the time limit" in cap2
    assert "+767.9" in cap2 and "Do not use this single episode to compare RMA with Oracle" in cap2
    e = ep("rma", 328, True, 1085.9)
    assert rr.change_fall_clause(e, {"control_fell": True, "control_length": 328}).startswith(
        "The fall at t = 328 also happens without the change")
    assert "falls at t = 340" in rr.change_fall_clause(e, {"control_fell": True, "control_length": 340})


# ------------------------------------------------------------------------------------ real runs
@pytest.mark.skipif(not (WIDE / "rma" / "seed_1" / "model.pt").exists(), reason="needs the local runs/")
def test_real_rma_episode_matches_main_evaluation_and_renders_identically():
    rr = _rr()
    pset = json.loads((WIDE / "eval_params.json").read_text())
    agent, norm, meta = rr.load_policy(WIDE, "rma", 1)
    params = DynParams.from_dict(pset["params"][9])
    plain = rr.run_episode(agent, norm, meta, "rma", 1, params, pset["seed"] + 1000 * 9)
    exp = rr.eval_record(WIDE, "rma", 1, 9)
    assert abs(plain.ret - exp["return"]) <= 1e-6 and plain.length == exp["length"]
    rend = rr.run_episode(agent, norm, meta, "rma", 1, params, pset["seed"] + 1000 * 9, render_steps="all", size=64)
    assert rr.same_trajectory(plain, rend) and len(plain.zhat) == plain.length


def test_rise_note_only_describes_and_is_checked_against_the_curve():
    rr = _rr()
    assert "we have not tested the cause" in rr.RISE_NOTE
    assert not any(w in rr.RISE_NOTE for w in ("caused by", "does not indicate", "posture"))
    est = np.full(328, 0.3)
    est[280:291] = 0.19
    est[327] = 0.536
    rr.check_rise_note(est)                                        # matches the description
    est[327] = 0.3
    with pytest.raises(SystemExit):
        rr.check_rise_note(est)
