"""Render trained policies as videos (mp4 + small GIF) and comic strips (PNG 300 dpi + PDF). No training.

Single episode (smoke tests, ad-hoc clips):
    .venv/Scripts/python.exe scripts/report/render_rollouts.py single --root runs/headroom_2m/wide_gain_mass \
        --method dr --seed 4 --param-idx 0 --max-steps 100 --out smoke.mp4
    (--params G1 G2 G3 MASS FRICTION instead of --param-idx; --episode-seed; --change-at T --change-joint leg_joint
     --change-value 0.3 for a mid-episode gain change; methods rma_true_z / rma_const_z = RMA with z = mu(e) /
     z = mu(e_nominal))

All report clips, with the FIXED selection rules below (they only read the evaluation CSVs, never the frames):
    .venv/Scripts/python.exe scripts/report/render_rollouts.py all --root runs/headroom_2m/wide_gain_mass \
        --infeasible results_wide/infeasible_sets.csv --out results_wide/videos

Selection rules (select_seed / select_param_sets):
  * seed: per method, the seed whose mean return over the 50 parameter sets ranks 5th from the bottom of the 10
    (lower median; ties broken by the smaller seed number);
  * episode seed: the first episode seed of that parameter set in the main evaluation
    (eval_seed + 1000 * param_idx, see dr_adapt.eval.evaluate.evaluate_policy);
  * "typical": among the feasible sets, the set whose Oracle - DR (each averaged over all 10 seeds) is the lower
    median (ties: smaller param_idx); "largest gap": the set with the largest Oracle - DR over all 50 sets;
    "failure": among the infeasible sets, the one whose best return over all methods and seeds is lowest.
Infeasible = best return of ANY method/seed < 500 (scripts/analyze_gap.py rule); the list is recomputed here from
the evaluation CSVs and must equal --infeasible.

The policy is run exactly as in the main evaluation (deterministic mean action, frozen observation normalization,
same env construction and episode seed). Every rendered episode is run twice -- once without rendering and once
with render_mode="rgb_array" -- and the two must agree bit for bit (observations and rewards); for the clips taken
from the evaluation set the return and length must also equal the row of eval_train_range*.csv (tolerance 1e-6),
otherwise nothing is written.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import json  # noqa: E402
import shlex  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from dr_adapt.algos.ppo import load_checkpoint  # noqa: E402
from dr_adapt.envs.factory import make_env  # noqa: E402
from dr_adapt.envs.randomization import DynParams, RandomizationConfig, param_bounds  # noqa: E402
from dr_adapt.eval.diagnostics import actuator_names, per_param_survival  # noqa: E402
from dr_adapt.eval.evaluate import load_param_set  # noqa: E402
from dr_adapt.eval.report import color, label, seed_dirs  # noqa: E402
from dr_adapt.eval.zdiag import fit_linear_probe  # noqa: E402

# evaluation variant -> (run directory, CSV suffix, RMA z_source)
VARIANTS = {"rma": ("rma", "", "hat"), "rma_true_z": ("rma", "_true_z", "true"),
            "rma_const_z": ("rma", "_const_z", "const"), "hmlp_frozen": ("history_mlp_frozen", "", None)}
CLIP_METHODS = ["dr", "rma", "oracle"]
FEASIBLE_THRESHOLD = 500.0
PANEL = 384          # panel size in pixels (multiple of 16 for H.264)
TARGET_FPS = 30.0
HOLD_S = 1.5         # the final frame is held this long at the end of every video
GIF_WIDTH = 480
GIF_STEP = 3         # GIF keeps every 3rd video frame (~10 fps, same real-time speed)
STRIP_N = 6
CHANGE_STRIP_STEPS = (100, 150, 200, 300)
FONT = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))


def font(size: int):
    return ImageFont.truetype(FONT, size)


# ============================================================================== selection rules
def lower_median_index(values, keys) -> int:
    """Position (into values) of the lower median after sorting by (value, key)."""
    order = sorted(range(len(values)), key=lambda i: (values[i], keys[i]))
    return order[(len(order) - 1) // 2]


def select_seed(seed_means: dict[int, float]) -> int:
    """The seed whose mean return ranks (n-1)//2 from the bottom, i.e. 5th of 10 (lower median)."""
    seeds = sorted(seed_means)
    return seeds[lower_median_index([seed_means[s] for s in seeds], seeds)]


def select_param_sets(gap: np.ndarray, infeasible: np.ndarray, best: np.ndarray) -> dict:
    """gap[p] = mean_seeds Oracle(p) - mean_seeds DR(p); infeasible[p] bool; best[p] = best return over all runs."""
    gap, infeasible, best = np.asarray(gap, float), np.asarray(infeasible, bool), np.asarray(best, float)
    feas = np.flatnonzero(~infeasible)
    bad = np.flatnonzero(infeasible)
    if not len(feas) or not len(bad):
        raise ValueError("need at least one feasible and one infeasible parameter set")
    typical = int(feas[lower_median_index(gap[feas].tolist(), feas.tolist())])
    largest = int(min(np.flatnonzero(gap == gap.max())))
    failure = int(min(bad[best[bad] == best[bad].min()]))
    return {"typical": typical, "largest_gap": largest, "failure": failure}


def per_param_returns(run_dir: Path, suffix: str, max_steps: int) -> pd.DataFrame:
    """seed x param_idx matrix of the per-parameter-set mean return (as in analyze_gap.py / report.load_eval)."""
    rows = {}
    for sd in seed_dirs(run_dir):
        f = sd / f"eval_train_range{suffix}.csv"
        if f.exists():
            rows[int(sd.name.split("_")[1])] = per_param_survival(pd.read_csv(f), max_steps)["return"]
    return pd.DataFrame(rows).T.sort_index()


def selections(root: Path, max_steps: int, infeasible_csv: Path | None) -> dict:
    mats = {m: per_param_returns(root / VARIANTS.get(m, (m,))[0], VARIANTS.get(m, (m, ""))[1], max_steps)
            for m in ["nominal", "dr", "oracle", "history_mlp", "hmlp_frozen", "rma", "rma_true_z", "rma_const_z"]
            if (root / VARIANTS.get(m, (m,))[0]).exists()}
    mats = {m: v for m, v in mats.items() if len(v)}     # e.g. an RMA variant that was not evaluated
    best = np.max(np.concatenate([m.to_numpy() for m in mats.values()], axis=0), axis=0)
    infeasible = best < FEASIBLE_THRESHOLD
    if infeasible_csv is not None:
        listed = sorted(pd.read_csv(infeasible_csv)["param_idx"].astype(int))
        if listed != np.flatnonzero(infeasible).tolist():
            raise SystemExit(f"infeasible sets recomputed from the eval CSVs {np.flatnonzero(infeasible).tolist()} "
                             f"differ from {infeasible_csv} {listed}")
    gap = mats["oracle"].mean(axis=0).to_numpy() - mats["dr"].mean(axis=0).to_numpy()
    sets = select_param_sets(gap, infeasible, best)
    seeds = {m: select_seed(mats[m].mean(axis=1).to_dict()) for m in CLIP_METHODS}
    return {"seeds": seeds, "sets": sets, "gap": gap, "best": best, "infeasible": infeasible,
            "seed_means": {m: mats[m].mean(axis=1).to_dict() for m in CLIP_METHODS},
            "param_means": {m: mats[m].mean(axis=0).to_numpy() for m in CLIP_METHODS},   # 10-seed mean per set
            "methods_for_feasibility": list(mats)}


# ============================================================================== rollouts
@dataclass
class Episode:
    method: str
    seed: int
    episode_seed: int
    params: DynParams
    obs: list = field(default_factory=list)          # observation BEFORE each step, plus the final one
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    zhat: list = field(default_factory=list)         # RMA: z_hat = phi(history) at each step
    ztrue: list = field(default_factory=list)        # RMA: z = mu(e) at each step (diagnostics only)
    frames: dict = field(default_factory=dict)       # step t -> RGB frame of the state after t steps
    terminated: bool = False
    truncated: bool = False
    change: dict | None = None

    @property
    def length(self) -> int:
        return len(self.rewards)

    @property
    def ret(self) -> float:
        total = 0.0
        for r in self.rewards:      # same accumulation order as dr_adapt.eval.evaluate.run_episode
            total += r
        return total

    def cumret(self, t: int) -> float:
        total = 0.0
        for r in self.rewards[:t]:
            total += r
        return total

    @property
    def fell(self) -> bool:
        return self.terminated


def load_policy(root: Path, method: str, seed: int):
    run_dir, _, z_source = VARIANTS.get(method, (method, "", None))
    agent, norm, meta = load_checkpoint(Path(root) / run_dir / f"seed_{seed}" / "model.pt")
    if z_source is not None:
        agent.z_source = z_source
    return agent, norm, meta


def run_episode(agent, norm, meta: dict, method: str, seed: int, params: DynParams, episode_seed: int,
                render_steps=None, size: int = PANEL, change: dict | None = None,
                max_steps: int | None = None) -> Episode:
    """Deterministic episode exactly as dr_adapt.eval.evaluate.run_episode; with render_steps (a set of step
    indices, or "all") the env is built with render_mode="rgb_array" and frames are taken at those steps."""
    rand_cfg = RandomizationConfig.from_dict(meta["randomization"])
    render = render_steps is not None
    env = make_env(meta["env_id"], meta["method"], rand_cfg, mode="fixed", fixed_params=params,
                   history_len=int(meta.get("history_len", 50)), render_mode="rgb_array" if render else None,
                   render_size=(size, size), **(change or {}))
    want = (lambda t: True) if render_steps == "all" else (lambda t: render and t in render_steps)
    ep = Episode(method, seed, episode_seed, params, change=change)
    is_rma = hasattr(agent, "z_source")
    obs, _ = env.reset(seed=episode_seed)
    if want(0):
        ep.frames[0] = pack(env.render())
    done = False
    while not done:
        ep.obs.append(np.array(obs, copy=True))
        x = torch.as_tensor(norm(obs[None], update=False))  # frozen statistics
        if is_rma:
            zh, zt = agent.z_pair(x)
            ep.zhat.append(zh[0].numpy())
            ep.ztrue.append(zt[0].numpy())
        action = agent.act_deterministic(x)[0].numpy()
        obs, reward, terminated, truncated, _ = env.step(action)
        ep.actions.append(np.array(action, copy=True))
        ep.rewards.append(float(reward))
        ep.terminated, ep.truncated = bool(terminated), bool(truncated)
        done = terminated or truncated or (max_steps is not None and len(ep.rewards) >= max_steps)
        if want(len(ep.rewards)):
            ep.frames[len(ep.rewards)] = pack(env.render())
    ep.obs.append(np.array(obs, copy=True))
    env.close()
    return ep


def pack(frame: np.ndarray) -> tuple:
    """Frames are kept zlib-compressed (every step is rendered for the slow-motion videos)."""
    return (frame.shape, zlib.compress(np.ascontiguousarray(frame).tobytes(), 1))


def get_frame(ep: Episode, t: int) -> np.ndarray:
    f = ep.frames[t]
    if isinstance(f, np.ndarray):
        return f
    shape, data = f
    return np.frombuffer(zlib.decompress(data), np.uint8).reshape(shape)


def step_table(ep: Episode) -> pd.DataFrame:
    """One row per step: action, reward, cumulative return, fell flag (last step), and z_hat for RMA."""
    T = ep.length
    cum = np.array([ep.cumret(t + 1) for t in range(T)])
    df = pd.DataFrame({"t": np.arange(T), "reward": ep.rewards, "cum_return": cum,
                       "fell": [ep.fell and t == T - 1 for t in range(T)]})
    acts = np.asarray(ep.actions)
    for k in range(acts.shape[1]):
        df[f"action_{k}"] = acts[:, k]
    if ep.zhat:
        zh = np.asarray(ep.zhat)
        for k in range(zh.shape[1]):
            df[f"zhat_{k}"] = zh[:, k]
    return df


def same_trajectory(a: Episode, b: Episode) -> bool:
    """Bit-for-bit identical observations, actions and rewards."""
    return (a.length == b.length and a.terminated == b.terminated
            and all(np.array_equal(x, y) for x, y in zip(a.obs, b.obs))
            and all(np.array_equal(x, y) for x, y in zip(a.actions, b.actions))
            and a.rewards == b.rewards)


def eval_record(root: Path, method: str, seed: int, param_idx: int, episode: int = 0) -> dict:
    run_dir, suffix, _ = VARIANTS.get(method, (method, "", None))
    df = pd.read_csv(Path(root) / run_dir / f"seed_{seed}" / f"eval_train_range{suffix}.csv")
    r = df[(df.param_idx == param_idx) & (df.episode == episode)].iloc[0]
    return {"return": float(r["return"]), "length": int(r["length"])}


def frame_skip(dt: float, fps: float = TARGET_FPS) -> tuple[int, float]:
    """Steps per video frame so that the video runs close to real time, and the resulting fps."""
    skip = max(1, int(round(1.0 / (dt * fps))))
    return skip, 1.0 / (dt * skip)


def strip_steps(length: int, n: int = STRIP_N) -> list[int]:
    """n equally spaced steps from 0 to the last frame (= episode length), rounded to integers."""
    return [int(round(v)) for v in np.linspace(0, length, n)]


# ============================================================================== drawing
def _box_text(draw, xy, lines, size=15, fill=(255, 255, 255), bg=(0, 0, 0, 150)):
    f = font(size)
    x, y = xy
    w = max(draw.textlength(s, font=f) for s in lines) + 10
    h = len(lines) * (size + 4) + 6
    draw.rectangle([x, y, x + w, y + h], fill=bg)
    for i, s in enumerate(lines):
        draw.text((x + 5, y + 3 + i * (size + 4)), s, font=f, fill=fill)


def panel_image(ep: Episode, t: int, title: str) -> np.ndarray:
    """Frame of `ep` at step min(t, length), annotated; after the end the last frame is held."""
    tt = min(t, ep.length)
    img = Image.fromarray(get_frame(ep, tt)).convert("RGBA")
    s = max(15, img.size[0] // 26)
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    _box_text(d, (6, 6), [title, f"seed {ep.seed}", f"t = {tt}", f"return = {ep.cumret(tt):.1f}"], size=s)
    if t >= ep.length and ep.fell:
        _box_text(d, (6, img.size[1] - 2 * s - 6), [f"fell at t = {ep.length}"], size=s + 3, fill=(255, 90, 90))
    elif t >= ep.length and ep.truncated:
        _box_text(d, (6, img.size[1] - 2 * s - 6), [f"time limit, t = {ep.length}"], size=s + 3,
                  fill=(150, 255, 150))
    return np.asarray(Image.alpha_composite(img, over).convert("RGB"))


MARGIN = 16  # left / right margin of title and caption bars


def wrap_text(draw, text: str, width: int, size: int) -> list[str]:
    """Greedy word wrap of each explicit line (\\n) to `width` pixels at font `size`."""
    out = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            trial = f"{cur} {w}".strip()
            if cur and draw.textlength(trial, font=font(size)) > width:
                out.append(cur)
                cur = w
            else:
                cur = trial
        out.append(cur)
    return out


def text_bar(width: int, text: str, size: int = 15, fg=(255, 255, 255), bg=(25, 25, 25)) -> np.ndarray:
    """Dark bar with `text` wrapped to the width minus MARGIN on both sides."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = wrap_text(d, text, width - 2 * MARGIN, size)
    step = int(round(size * 1.35))
    img = Image.new("RGB", (width, step * len(lines) + 12), bg)
    d = ImageDraw.Draw(img)
    for i, s in enumerate(lines):
        d.text((MARGIN, 6 + i * step), s, font=font(size), fill=fg)
    return np.asarray(img)


def header_image(width: int, text: str) -> np.ndarray:
    return text_bar(width, text, size=15)


def caption_image(width: int, text: str) -> np.ndarray:
    return text_bar(width, text, size=13, fg=(215, 215, 215), bg=(40, 40, 40))


def banner(img: np.ndarray, text: str) -> np.ndarray:
    """Centered red-on-dark banner over a video frame (used while the abrupt-change frame is frozen)."""
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    size = max(18, im.size[0] // 28)
    while size > 12 and d.textlength(text, font=font(size)) > im.size[0] - 4 * MARGIN:
        size -= 1
    w = d.textlength(text, font=font(size))
    x, y = (im.size[0] - w) / 2, im.size[1] * 0.42
    d.rectangle([x - 14, y - 10, x + w + 14, y + size + 14], fill=(0, 0, 0, 190))
    d.text((x, y), text, font=font(size), fill=(255, 110, 110))
    return np.asarray(Image.alpha_composite(im, over).convert("RGB"))


def pad16(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    H, W = -(-h // 16) * 16, -(-w // 16) * 16
    if (H, W) == (h, w):
        return a
    out = np.full((H, W, 3), 25, np.uint8)
    out[:h, :w] = a
    return out


class GainCurve:
    """Leg-gain panel under the abrupt-change video: true gain, the probe decode of z_hat and of the true z
    (probe floor), and the change time; the lines are drawn up to step t."""

    def __init__(self, width: int, height: int, t_max: int, t_change: int, true_gain: np.ndarray,
                 est: np.ndarray, floor: np.ndarray, joint: str):
        self.t_change = t_change
        self.series = [(true_gain, (0, 0, 0), "true"), (floor, (150, 150, 150), "floor"),
                       (est, tuple(int(255 * c) for c in plt.matplotlib.colors.to_rgb(color("rma"))), "est")]
        dpi = 100
        fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
        vals = np.concatenate([true_gain, est, floor])
        ax.set_xlim(0, t_max)
        ax.set_ylim(np.nanmin(vals) - 0.08, np.nanmax(vals) + 0.08)
        ax.axvline(t_change, color="r", ls="--", lw=1)
        ax.set_xlabel("step t", fontsize=8)
        ax.set_ylabel(f"{joint} gain", fontsize=8)
        ax.tick_params(labelsize=7)
        from matplotlib.lines import Line2D
        ncol = 4 if width >= 900 else 2
        ax.legend(handles=[Line2D([], [], color="k", label="true gain"),
                           Line2D([], [], color=color("rma"), label="decoded from online ẑ (linear probe)"),
                           Line2D([], [], color="0.6", label="decoded from true z (probe floor)"),
                           Line2D([], [], color="r", ls="--", label=f"change at t = {t_change}")],
                  fontsize=7, loc="lower left", ncol=ncol, bbox_to_anchor=(0, 1.0), frameon=False)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.86 if ncol == 4 else 0.78, bottom=0.18)
        fig.canvas.draw()
        self.bg = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        self.to_px = lambda x, y: ax.transData.transform(np.c_[x, y])
        self.h = self.bg.shape[0]
        plt.close(fig)

    def image(self, t: int) -> np.ndarray:
        img = Image.fromarray(self.bg)
        d = ImageDraw.Draw(img)
        for y, col, _ in self.series:
            n = min(t, len(y))
            if n >= 2:
                px = self.to_px(np.arange(n), y[:n])
                d.line([(float(a), float(self.h - b)) for a, b in px], fill=col, width=2)
        cx = self.to_px([min(t, len(self.series[0][0]))], [0])[0][0]
        d.line([(cx, 0), (cx, self.h)], fill=(120, 120, 255), width=1)
        return np.asarray(img)


# ============================================================================== writers
def _resize(fr: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return fr
    w, h = int(round(fr.shape[1] * scale)), int(round(fr.shape[0] * scale))
    return np.asarray(Image.fromarray(fr).resize((w, h), Image.LANCZOS))


def write_mp4(frames_iter, mp4: Path, fps: float, scale: float = 1.0) -> None:
    import imageio.v2 as imageio
    with imageio.get_writer(mp4, fps=fps, codec="libx264", quality=6, macro_block_size=16,
                            ffmpeg_log_level="error") as w:
        for fr in frames_iter:
            w.append_data(pad16(_resize(fr, scale)))


def write_mp4_within(make_frames, mp4: Path, fps: float, max_mb: float = 5.0,
                     scales=(1.0, 0.75, 0.5)) -> float:
    """Write the mp4, reducing the resolution until it is <= max_mb; returns the scale used (the last one is kept
    even if it is still too large -- the README then marks the file as not committed)."""
    for s in scales:
        write_mp4(make_frames(), mp4, fps, s)
        if mp4.stat().st_size / 2**20 <= max_mb:
            break
    return s


def write_gif(frames_iter, gif: Path, fps: float, width: int = GIF_WIDTH, max_mb: float = 3.0) -> dict:
    """GIF at `width` px keeping every GIF_STEP-th video frame (same real-time speed); if larger than max_mb,
    retried with fewer frames / colours. Returns the settings used."""
    frames = [Image.fromarray(fr).resize((width, int(round(fr.shape[0] * width / fr.shape[1]))), Image.LANCZOS)
              for k, fr in enumerate(frames_iter) if k % GIF_STEP == 0]       # downscaled while collecting
    for sub_step, colors in [(1, 128), (2, 96), (2, 64)]:
        pal = [im.convert("P", palette=Image.ADAPTIVE, colors=colors) for im in frames[::sub_step]]
        pal[0].save(gif, save_all=True, append_images=pal[1:], duration=int(round(1000 * GIF_STEP * sub_step / fps)),
                    loop=0, optimize=True)
        if gif.stat().st_size / 2**20 <= max_mb:
            break
    return {"frame_step": GIF_STEP * sub_step, "colors": colors, "width": width}


def video_steps_with_hold(t_end: int, skip: int, fps: float, freeze: tuple | None = None) -> list[tuple[int, bool]]:
    """(step, frozen?) per video frame: every skip-th step, the last step, the freeze step (held for freeze[1]
    seconds, flagged True) and the final hold of HOLD_S seconds."""
    steps = sorted(set(range(0, t_end, skip)) | {t_end} | ({freeze[0]} if freeze and freeze[0] <= t_end else set()))
    out = []
    for t in steps:
        out.append((t, False))
        if freeze and t == freeze[0]:
            out += [(t, True)] * int(round(freeze[1] * fps))
    return out + [(t_end, False)] * int(round(HOLD_S * fps))


def side_by_side_frames(episodes: list[Episode], titles: list[str], header: str, skip: int, fps: float,
                        curve: GainCurve | None = None, caption: str | None = None, freeze: tuple | None = None):
    """freeze = (step, seconds, banner text): the frame at that step is held with the banner, then play resumes."""
    t_end = max(e.length for e in episodes)
    width = sum(get_frame(e, 0).shape[1] for e in episodes)
    head = header_image(width, header)
    foot = caption_image(width, caption) if caption else None
    for t, frozen in video_steps_with_hold(t_end, skip, fps, freeze):
        row = np.concatenate([panel_image(e, t, ttl) for e, ttl in zip(episodes, titles)], axis=1)
        if frozen:
            row = banner(row, freeze[2])
        parts = [head, row]
        if curve is not None:
            parts.append(curve.image(t))
        if foot is not None:
            parts.append(foot)
        yield np.concatenate(parts, axis=0)


def save_strip(path_stem: Path, rows: list[tuple[str, Episode, list[int]]], title: str, curve_fn=None,
               caption: str | None = None) -> list[dict]:
    """Rows of frames with the step under each frame (+ optional curve and caption below); returns the labels."""
    ncol = max(len(s) for _, _, s in rows)
    extra = 1 if curve_fn else 0
    fig = plt.figure(figsize=(1.25 * ncol + 0.9, 1.45 * len(rows) + 1.6 * extra + 0.4))
    gs = fig.add_gridspec(len(rows) + extra, ncol, height_ratios=[1.0] * len(rows) + [1.1] * extra,
                          hspace=0.35, wspace=0.04)
    labels = []
    for i, (name, ep, steps) in enumerate(rows):
        for j, t in enumerate(steps):
            ax = fig.add_subplot(gs[i, j])
            tt = min(t, ep.length)
            ax.imshow(get_frame(ep, tt))
            ax.set_xticks([])
            ax.set_yticks([])
            if t > ep.length:
                txt = f"t = {t}: ended at {ep.length}"
            elif tt == ep.length and ep.fell:
                txt = f"t = {tt} (fell)"
            else:
                txt = f"t = {tt}"
            ax.set_xlabel(txt, fontsize=6.5, labelpad=2)
            labels.append({"row": name, "col": j, "step": tt, "label": txt})
            if j == 0:
                ax.set_ylabel(f"{name}\nseed {ep.seed}\nreturn {ep.ret:.1f}", fontsize=6.5, rotation=0, ha="right",
                              va="center", labelpad=4)
    if curve_fn:
        curve_fn(fig.add_subplot(gs[len(rows), :]))
    fig.suptitle(title, fontsize=8, y=0.995)
    if caption:
        fig.text(0.02, 0.0, caption, fontsize=6.5, va="top", ha="left", wrap=True)
    fig.savefig(path_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return labels


# ============================================================================== clips
def params_text(p: DynParams, names: list[str]) -> str:
    g = ", ".join(f"{n.replace('_joint', '')} {v:.3f}" for n, v in zip(names, p.gains))
    return f"gains: {g}; mass {p.mass_scale:.3f}; friction {p.friction_scale:.3f}"


def order_phrase(ep_ret: dict, mean_ret: dict) -> str:
    """Compare the ranking of the methods (by return, high to low) in one episode with the 10-seed means."""
    a = sorted(ep_ret, key=lambda m: -ep_ret[m])
    b = sorted(mean_ret, key=lambda m: -mean_ret[m])
    return "the same as" if a == b else ("the reverse of" if a == b[::-1] else "different from")


def means_text(means: dict) -> str:
    return ", ".join(f"{label(m)} {means[m]:.1f}" for m in CLIP_METHODS)


RISE_NOTE = ("The estimate rises again (from about 0.2 at t≈285 to about 0.54 at t=327) in the last ~40 steps before "
             "the fall; we have not tested the cause.")


def check_rise_note(est: np.ndarray) -> None:
    """RISE_NOTE is fixed text describing this episode's curve; stop if the curve no longer matches it."""
    ok = (len(est) == 328 and abs(est[327] - 0.54) < 0.01
          and abs(est[280:291].mean() - 0.2) < 0.05 and est[280:291].max() < est[327] - 0.25)
    if not ok:
        raise SystemExit("the decoded leg-gain curve no longer matches RISE_NOTE; update the caption text")


def clip_caption(key: str, row: list[Episode], means: dict, gap: float, best: float) -> str:
    ep = {e.method: e for e in row}
    if key == "typical":
        return (f"Single episode. On this parameter set the 10-seed mean returns are {means_text(means)} "
                f"(Oracle − DR = {gap:+.1f}); the ranking of the methods in this episode is "
                f"{order_phrase({m: e.ret for m, e in ep.items()}, means)} the 10-seed average.")
    if key == "largest_gap":
        o, r = ep["oracle"], ep["rma"]
        o_txt = f"falls at t = {o.length}" if o.fell else f"reaches t = {o.length}"
        r_txt = ("lasts until the time limit" if r.truncated and not r.fell else f"falls at t = {r.length}")
        return (f"Single episode. The selected Oracle seed {o_txt}; RMA {r_txt} in this episode. On this parameter "
                f"set the 10-seed mean returns are {means_text(means)} (Oracle − DR = {gap:+.1f}). Do not use this "
                "single episode to compare RMA with Oracle.")
    return (f"Single episode on an infeasible parameter set (best return of any method and seed: {best:.1f} < "
            f"{FEASIBLE_THRESHOLD:g}). 10-seed mean returns on this set: {means_text(means)}.")


def change_fall_clause(ep: Episode, control: dict) -> str:
    if ep.fell and control["control_fell"] and control["control_length"] == ep.length:
        return f"The fall at t = {ep.length} also happens without the change (same model, same episode seed)"
    end = (f"falls at t = {control['control_length']}" if control["control_fell"]
           else "reaches the time limit")
    return f"Without the change, the same model and episode seed {end}"


def render_verified(root, method, seed, params, episode_seed, render_steps, change=None, expect=None, tol=1e-6,
                    size: int = PANEL):
    """Run without and with rendering; both must agree bit for bit (and match `expect` from the eval CSVs)."""
    agent, norm, meta = load_policy(root, method, seed)
    plain = run_episode(agent, norm, meta, method, seed, params, episode_seed, change=change)
    if expect is not None and (abs(plain.ret - expect["return"]) > tol or plain.length != expect["length"]):
        raise SystemExit(f"MISMATCH {method} seed {seed} episode seed {episode_seed}: rendered return "
                         f"{plain.ret!r} / length {plain.length} vs evaluation {expect}")
    steps = set(render_steps(plain.length))
    rend = run_episode(agent, norm, meta, method, seed, params, episode_seed, render_steps=steps, change=change,
                       size=size)
    if not same_trajectory(plain, rend):
        raise SystemExit(f"rendering changed the trajectory of {method} seed {seed} -- aborting")
    return rend, agent, meta


SLOW = 0.25           # slow-motion factor of the *_slow.mp4 versions
FREEZE_S = 1.0        # abrupt change: the frame at the change step is held this long
SINGLE_PANEL = 720    # single-panel abrupt-change video


def write_clip(out: Path, stem: str, make_frames, fps: float, gif_width: int | None, info: dict) -> None:
    """<stem>.mp4 (real time), <stem>_slow.mp4 (SLOW x speed: every step at the same fps) and optionally a GIF."""
    write_mp4(make_frames(None), out / f"{stem}.mp4", fps)
    if gif_width:
        info["gif"] = write_gif(make_frames(None), out / f"{stem}.gif", fps, width=gif_width)
    info["slow_scale"] = write_mp4_within(lambda: make_frames(1), out / f"{stem}_slow.mp4", fps)


def make_all(root: Path, out: Path, infeasible_csv: Path | None, eval_seed: int | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pset = load_param_set(root / "eval_params.json")
    env_id = pset["env_id"]
    base = gym.make(env_id)
    max_steps = base.spec.max_episode_steps
    names = actuator_names(base.unwrapped.model)
    skip, fps = frame_skip(base.unwrapped.dt)
    slow_skip = skip * SLOW
    if slow_skip != int(slow_skip) or slow_skip < 1:
        raise SystemExit(f"slow factor {SLOW} needs frame skip {skip} * {SLOW} to be a whole number of steps")
    slow_skip = int(slow_skip)
    eval_seed = int(pset["seed"]) if eval_seed is None else eval_seed
    sel = selections(root, max_steps, infeasible_csv)
    seeds = sel["seeds"]
    manifest = {"root": str(root), "env_id": env_id, "eval_seed": eval_seed, "frame_skip": skip, "fps": fps,
                "slow_factor": SLOW, "slow_frame_skip": slow_skip,
                "seeds": seeds, "seed_means": sel["seed_means"], "sets": sel["sets"],
                "infeasible": np.flatnonzero(sel["infeasible"]).tolist(),
                "feasibility_methods": sel["methods_for_feasibility"], "clips": {}}

    def all_steps(length):
        return range(length + 1)                 # every step is rendered (needed for the slow-motion versions)

    # ---- 1. verify every (method, seed, set, episode seed) of clips 1, 2, 4 BEFORE writing anything
    clips = [("typical", "typical_dr_rma_oracle", "Typical case"),
             ("largest_gap", "largest_gap_dr_rma_oracle", "Largest-gap case"),
             ("failure", "failure_dr_rma_oracle", "Failure case")]
    checks = []
    for key, stem, _ in clips:
        idx = sel["sets"][key]
        params = DynParams.from_dict(pset["params"][idx])
        ep_seed = eval_seed + 1000 * idx
        for m in CLIP_METHODS:
            exp = eval_record(root, m, seeds[m], idx)
            agent, norm, meta = load_policy(root, m, seeds[m])
            plain = run_episode(agent, norm, meta, m, seeds[m], params, ep_seed)
            ok = abs(plain.ret - exp["return"]) <= 1e-6 and plain.length == exp["length"]
            checks.append({"clip": stem, "method": m, "seed": seeds[m], "param_idx": idx, "episode_seed": ep_seed,
                           "rendered_return": plain.ret, "eval_return": exp["return"],
                           "abs_diff": abs(plain.ret - exp["return"]), "rendered_length": plain.length,
                           "eval_length": exp["length"], "match": bool(ok)})
    pd.DataFrame(checks).to_csv(out / "return_check.csv", index=False)
    if not all(c["match"] for c in checks):
        bad = [c for c in checks if not c["match"]]
        raise SystemExit(f"rendered returns differ from the main evaluation for {len(bad)} episodes (see "
                         f"{out / 'return_check.csv'}); no videos written")
    print(f"return check: {len(checks)} / {len(checks)} episodes equal the main evaluation (tol 1e-6)")

    # ---- 2. clips 1, 2, 4
    for key, stem, kind in clips:
        idx = sel["sets"][key]
        params = DynParams.from_dict(pset["params"][idx])
        ep_seed = eval_seed + 1000 * idx
        row = []
        for m in CLIP_METHODS:
            ep, _, _ = render_verified(root, m, seeds[m], params, ep_seed, all_steps,
                                       expect=eval_record(root, m, seeds[m], idx))
            row.append(ep)
            save_steps(ep, out, stem)
        gap = sel["gap"][idx]
        means = {m: float(sel["param_means"][m][idx]) for m in CLIP_METHODS}
        header = (f"{kind}: parameter set #{idx}, Oracle − DR = {gap:+.1f} (mean of 10 seeds)\n"
                  f"{params_text(params, names)}")
        caption = clip_caption(key, row, means, gap, float(sel["best"][idx]))
        titles = [label(m) for m in CLIP_METHODS]
        info = {}
        write_clip(out, stem, lambda k: side_by_side_frames(row, titles, header, k or skip, fps, caption=caption),
                   fps, GIF_WIDTH, info)
        strip_labels = save_strip(out / f"{stem}_strip", [(label(e.method), e, strip_steps(e.length)) for e in row],
                                  header, caption=caption)
        manifest["clips"][stem] = {
            "kind": key, "param_idx": idx, "params": params.to_dict(), "episode_seed": ep_seed,
            "oracle_minus_dr_mean": float(gap), "best_return_all_runs": float(sel["best"][idx]),
            "infeasible": bool(sel["infeasible"][idx]), "ten_seed_means": means, "caption": caption, **info,
            "episodes": [{"method": e.method, "seed": e.seed, "return": e.ret, "length": e.length, "fell": e.fell}
                         for e in row], "strip": strip_labels}
        print(f"wrote {stem}")

    # ---- 3. abrupt change (RMA with z_hat vs the same model with the nominal z)
    nu = len(names)
    joint = "leg_joint"
    j = names.index(joint)
    t0, value = 150, 0.3
    change = {"change_at_step": t0, "change_actuator": j, "change_value": value}
    freeze = (t0, FREEZE_S, f"{joint.replace('_joint', '')} motor weakened: gain 1.0 → {value}")
    nominal = DynParams.nominal(nu)
    ep_seed = eval_seed + 7          # first episode seed of the main NOMINAL evaluation (scripts/evaluate.py)
    s = seeds["rma"]
    pair, controls = [], []
    for m, nom_csv in [("rma", "eval_nominal.csv"), ("rma_const_z", "eval_nominal_const_z.csv")]:
        ep, agent, meta = render_verified(root, m, s, nominal, ep_seed, all_steps, change=change)
        # control: same model and seed WITHOUT the change must reproduce the main nominal evaluation (episode 0)
        a2, n2, m2 = load_policy(root, m, s)
        ctrl = run_episode(a2, n2, m2, m, s, nominal, ep_seed)
        ref = pd.read_csv(root / "rma" / f"seed_{s}" / nom_csv).iloc[0]
        n_pre = min(t0, ep.length, ctrl.length)
        controls.append({"method": m, "control_return": ctrl.ret, "eval_nominal_return": float(ref["return"]),
                         "control_length": ctrl.length, "control_fell": ctrl.fell,
                         "eval_nominal_length": int(ref["length"]),
                         "match": bool(abs(ctrl.ret - float(ref["return"])) <= 1e-6
                                       and ctrl.length == int(ref["length"])),
                         "identical_before_change": bool(ep.rewards[:n_pre] == ctrl.rewards[:n_pre])})
        pair.append(ep)
        save_steps(ep, out, "abrupt_change_rma")
    if not all(c["match"] and c["identical_before_change"] for c in controls):
        raise SystemExit(f"abrupt-change control check failed: {controls}")
    rma_ep = pair[0]
    single_ep, _, _ = render_verified(root, "rma", s, nominal, ep_seed, all_steps, change=change, size=SINGLE_PANEL)
    if not same_trajectory(single_ep, rma_ep):
        raise SystemExit("the single-panel RMA episode differs from the two-panel one")
    probe = fit_linear_probe(agent, seed=0)                # same probe as scripts/evaluate.py (zprobe.csv)
    rand_cfg = RandomizationConfig.from_dict(meta["randomization"])
    lo, hi = param_bounds(rand_cfg, nu)

    def decode(z):
        e = torch.as_tensor(np.asarray(z)) @ probe["A"] + probe["b"]
        return (lo[j] + (e[:, j].numpy() + 1.0) / 2.0 * (hi[j] - lo[j]))

    est, floor = decode(rma_ep.zhat), decode(rma_ep.ztrue)
    true_gain = np.where(np.arange(rma_ep.length) < t0, 1.0, value)
    short = joint.replace("_joint", "")
    check_rise_note(est)
    fall_clause = change_fall_clause(rma_ep, controls[0])
    cap_pair = (f"{fall_clause}; this clip only shows how the estimate changes. The fall times of the two panels come "
                f"from single episodes and cannot be used to compare methods. {RISE_NOTE}")
    cap_single = f"{fall_clause}; this clip only shows how the estimate changes. {RISE_NOTE}"
    header = (f"Abrupt change: nominal parameters, {short} gain 1.0 → {value} at t = {t0}; same RMA model "
              f"(seed {s}), same episode seed")

    def strip_curve_for(t_max, cols):
        def strip_curve(ax):
            x = np.arange(rma_ep.length)
            ax.plot(x, true_gain, color="k", lw=1, label="true gain")
            ax.plot(x, est, color=color("rma"), lw=1, label="decoded from online ẑ (RMA run)")
            ax.plot(x, floor, color="0.6", lw=0.8, label="decoded from true z (probe floor)")
            ax.axvline(t0, color="r", ls="--", lw=0.8, label=f"change at t = {t0}")
            for t in cols:
                if t < rma_ep.length:
                    ax.plot(t, est[t], "o", ms=2.5, color=color("rma"))
            ax.set_xlim(0, t_max)
            ax.set_xlabel("step t", fontsize=6.5)
            ax.set_ylabel(f"{short} gain", fontsize=6.5)
            ax.tick_params(labelsize=6)
            ax.legend(fontsize=5.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
        return strip_curve

    def change_cols(e):
        return [t for t in CHANGE_STRIP_STEPS if t < e.length] + [e.length]

    variants = [
        ("abrupt_change_rma", pair, ["RMA (online ẑ)", "RMA (fixed nominal z)"], PANEL * 2, 220, cap_pair, GIF_WIDTH),
        ("abrupt_change_rma_single", [single_ep], ["RMA (online ẑ)"], SINGLE_PANEL, 256, cap_single, 720)]
    for stem, eps, titles, width, curve_h, cap, gif_w in variants:
        t_max = max(e.length for e in eps)
        curve = GainCurve(width, curve_h, t_max, t0, true_gain, est, floor, short)
        info = {}
        write_clip(out, stem, lambda k: side_by_side_frames(eps, titles, header, k or skip, fps, curve, cap, freeze),
                   fps, gif_w, info)
        strip_labels = save_strip(out / f"{stem}_strip", [(ttl, e, change_cols(e)) for ttl, e in zip(titles, eps)],
                                  header, curve_fn=strip_curve_for(t_max, change_cols(eps[0])), caption=cap)
        manifest["clips"][stem] = {
            "kind": "abrupt_change" if len(eps) > 1 else "abrupt_change_single", "params": nominal.to_dict(),
            "change": {"t": t0, "joint": joint, "value": value, "freeze_s": FREEZE_S, "banner": freeze[2]},
            "episode_seed": ep_seed, "seed": s, "probe_r2_leg": float(probe["r2"][j]), "caption": cap, **info,
            "episodes": [{"method": e.method, "seed": e.seed, "return": e.ret, "length": e.length, "fell": e.fell}
                         for e in eps], "controls_without_change": controls[:len(eps)], "strip": strip_labels,
            "leg_gain_estimate_at": {str(t): float(est[t]) for t in (t0 - 1, t0 + 50, t0 + 150) if t < len(est)}}
        print(f"wrote {stem}")
    pd.DataFrame({"t": np.arange(rma_ep.length), "true_leg_gain": true_gain, "zhat_decoded_leg_gain": est,
                  "ztrue_decoded_leg_gain": floor}).to_csv(out / "abrupt_change_rma_gain_curve.csv", index=False)
    manifest["command"] = "PYTHON=.venv/Scripts/python.exe bash scripts/report/make_videos.sh"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float) + "\n", encoding="utf-8")
    write_readme(out, manifest, names)
    return manifest


def save_steps(ep: Episode, out: Path, stem: str) -> None:
    (out / "steps").mkdir(exist_ok=True)
    step_table(ep).to_csv(out / "steps" / f"{stem}__{ep.method}.csv", index=False, float_format="%.8g")


MAX_MB = {".mp4": 5.0, ".gif": 3.0}


def committed(path: Path) -> bool:
    """Size rule for git: mp4 <= 5 MB, GIF <= 3 MB (everything else is small)."""
    return path.stat().st_size / 2**20 <= MAX_MB.get(path.suffix, 50.0)


def write_readme(out: Path, man: dict, names: list[str]) -> None:
    def md(rows, cols):
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                         + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])

    def mp4_links(stem):
        c = man["clips"][stem]
        slow = (f"[0.25x slow motion](./{stem}_slow.mp4)" + (f" (resolution x{c['slow_scale']:g})"
                                                              if c.get("slow_scale", 1.0) != 1.0 else ""))
        return f"Video: [{stem}.mp4](./{stem}.mp4) (real time) · {slow}"

    files = []
    for f in sorted(p for p in out.iterdir() if p.is_file() and p.name != "README.md"):
        files.append({"File": f"`{f.name}`", "Size": f"{f.stat().st_size / 2**20:.2f} MB",
                      "In git": "yes" if committed(f) else "**no** (too large; regenerate with make_videos.sh)"})
    steps_mb = sum(p.stat().st_size for p in (out / "steps").glob("*.csv")) / 2**20
    files.append({"File": "`steps/<clip>__<method>.csv`", "Size": f"{steps_mb:.2f} MB total", "In git": "yes"})
    titles = {"typical": "Typical case", "largest_gap": "Largest-gap case (largest Oracle − DR)",
              "failure": "Failure case (infeasible parameter set)"}
    clip_rows, ep_rows, sections = [], [], []
    for stem, c in man["clips"].items():
        p = DynParams.from_dict(c["params"])
        if c["kind"] != "abrupt_change_single":
            clip_rows.append({"Clip": f"`{stem}`", "Parameter set": (f"#{c['param_idx']}" if "param_idx" in c
                                                                     else "nominal (all 1.0)"),
                              "Parameters": params_text(p, names), "Episode seed": c["episode_seed"],
                              "Oracle − DR (10-seed mean)": (f"{c['oracle_minus_dr_mean']:+.1f}"
                                                             if "oracle_minus_dr_mean" in c else "–"),
                              "10-seed mean returns": (means_text(c["ten_seed_means"]) if "ten_seed_means" in c
                                                       else "–")})
            for e in c["episodes"]:
                ep_rows.append({"Clip": f"`{stem}`", "Method": label(e["method"]), "Seed": e["seed"],
                                "Return": f"{e['return']:.1f}", "Length": e["length"],
                                "Fell": "yes" if e["fell"] else "no (time limit)"})
        if c["kind"] in titles:
            sections += [f"### {titles[c['kind']]}", "", f"![{stem}](./{stem}_strip.png)", "", mp4_links(stem), "",
                         f"*{c['caption']}*", ""]
    single, dual = man["clips"]["abrupt_change_rma_single"], man["clips"]["abrupt_change_rma"]
    sections += ["### Abrupt change (leg gain 1.0 → 0.3 at t = 150)", "",
                 "![abrupt_change_rma_single](./abrupt_change_rma_single.gif)", "",
                 mp4_links("abrupt_change_rma_single") + " · comic strip: "
                 "[abrupt_change_rma_single_strip.png](./abrupt_change_rma_single_strip.png)", "",
                 f"*{single['caption']}*", "",
                 "Two-panel version (same RMA model with online ẑ vs. with the fixed nominal z, same episode seed):", "",
                 "![abrupt_change_rma](./abrupt_change_rma_strip.png)", "", mp4_links("abrupt_change_rma"), "",
                 f"*{dual['caption']}*", ""]
    seed_rows = [{"Method": label(m), "Seed used": s,
                  "Seed means over the 50 sets (sorted ascending)": ", ".join(
                      f"{k}: {v:.1f}" for k, v in sorted(man["seed_means"][m].items(), key=lambda kv: kv[1]))}
                 for m, s in man["seeds"].items()]
    lines = [
        "# results_wide/videos/ -- rendered rollouts", "",
        "Trained policies in the wide-range setting (Hopper-v5, gains [0.1, 1.5], mass [0.5, 1.5], friction "
        f"[0.5, 1.5], 2M steps), read from `{man['root']}`; nothing was trained. Each clip is a **single episode** "
        "chosen by the fixed rules below; the captions say how it relates to the 10-seed averages.", "",
        *sections,
        "## Selection rules (fixed in advance, applied to the evaluation CSVs, never to the frames)", "",
        "- **Seed**: per method, the seed whose mean return over the 50 parameter sets is the 5th lowest of 10 (lower "
        "median; ties -> smaller seed number). The RMA clips use RMA's deployed z_hat evaluation.",
        "- **Episode seed**: the first episode seed of that parameter set in the main evaluation, "
        f"`eval_seed + 1000 * param_idx` with eval_seed = {man['eval_seed']}. Abrupt change: the first episode seed of "
        f"the main nominal evaluation, `eval_seed + 7` = {man['eval_seed'] + 7}.",
        "- **Typical**: among the feasible parameter sets, the one whose Oracle − DR (each method averaged over its "
        "10 seeds) is the lower median (ties -> smaller index).",
        "- **Largest gap**: the parameter set with the largest Oracle − DR over all 50 sets (titled \"Largest-gap "
        "case\").",
        "- **Failure**: among the infeasible sets, the one whose best return over all methods and seeds is lowest.",
        f"- Infeasible = best return of any method and seed < 500 (scripts/analyze_gap.py rule), recomputed from the "
        f"evaluation CSVs of {', '.join(man['feasibility_methods'])}: sets {man['infeasible']} "
        "(identical to `results_wide/infeasible_sets.csv`, checked).",
        "- Abrupt change: nominal parameters (gains, mass, friction = 1.0); at t = 150 the leg actuator gain drops to "
        "0.3 (applied before the action of step 150). The two-panel version uses the same RMA model and episode seed "
        "for both panels; the single-panel version is the same RMA (online ẑ) episode rendered larger.", "",
        "## Seeds used", "", md(seed_rows, list(seed_rows[0])), "",
        "## Clips", "", md(clip_rows, list(clip_rows[0])), "",
        "Episodes shown (return and length of the rendered episode itself):", "", md(ep_rows, list(ep_rows[0])), "",
        "## Checks", "",
        "- `return_check.csv`: for every (method, seed, parameter set, episode seed) of the typical, largest-gap and "
        "failure clips the rendered episode's return equals the main evaluation (`eval_train_range*.csv`, episode 0) "
        "within 1e-6 and the length is identical; the script stops before writing any video otherwise.",
        "- Every rendered episode is also run without rendering; observations, actions and rewards must be bit-for-bit "
        "identical (rendering does not change the trajectory). The single-panel abrupt-change episode is also "
        "identical to the two-panel one.",
        "- Abrupt change: without the change, the same model and episode seed reproduce episode 0 of the main nominal "
        "evaluation (`eval_nominal.csv` / `eval_nominal_const_z.csv`), and the change episode is identical to it "
        "before t = 150 (`manifest.json`, `controls_without_change`).", "",
        "## What the frames show", "",
        f"- Camera: Hopper-v5's default tracking camera, identical for every method; {PANEL}x{PANEL} px per panel "
        f"({SINGLE_PANEL}x{SINGLE_PANEL} in the single-panel abrupt-change video).",
        f"- Real-time videos: one frame every {man['frame_skip']} simulation steps (dt = 0.008 s) at "
        f"{man['fps']:.2f} fps. `*_slow.mp4`: every simulation step at the same fps, i.e. {man['slow_factor']:g}x "
        "speed (reduced resolution only if a file would exceed ~5 MB; see the links above).",
        "- Corner text: method, seed, step t and the return accumulated so far in this episode. When an episode ends "
        "by falling, its last frame is held and marked \"fell at t = ...\"; an episode that reaches the 1000-step "
        f"limit is marked \"time limit\". Every video ends with the last frame held for {HOLD_S} s. Abrupt-change "
        f"videos: the frame at t = 150 is held for {FREEZE_S:g} s with the banner \"{single['change']['banner']}\", "
        "then playback continues. The caption under each video is the same as in this README.",
        "- Comic strips: typical / largest-gap / failure: 6 equally spaced frames from t = 0 to the episode's last "
        "frame (rounded to whole steps), step under each frame. Abrupt change: t = 100, 150, 200, 300 and the last "
        "frame, with the leg-gain curve below.",
        f"- Leg-gain curve: z_hat (and, as a reference, the true z = mu(e), \"probe floor\") decoded to the leg gain "
        f"with the linear probe of `dr_adapt/eval/zdiag.py` (the same probe as `zprobe.csv`; held-out R² for the leg "
        f"gain {single['probe_r2_leg']:.3f}). Values: `abrupt_change_rma_gain_curve.csv`.",
        "- GIFs: the three-panel and two-panel GIFs (480 px wide) are kept as files but not shown here; the "
        "single-panel abrupt-change GIF is 720 px wide.",
        "- `steps/<clip>__<method>.csv`: per step action, reward, cumulative return, fell flag and (RMA) z_hat.", "",
        "## Regenerate", "",
        f"`{man['command']}` (needs `pip install -e \".[video]\"`; a few minutes on the development laptop). Single "
        "episodes: `render_rollouts.py single --help`.", "",
        "## Files", "", md(files, ["File", "Size", "In git"]), ""]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("single", help="render one episode")
    s1.add_argument("--root", required=True)
    s1.add_argument("--method", required=True, help="dr, oracle, rma, rma_true_z, rma_const_z, ...")
    s1.add_argument("--seed", type=int, required=True)
    g = s1.add_mutually_exclusive_group(required=True)
    g.add_argument("--param-idx", type=int)
    g.add_argument("--params", type=float, nargs="+", metavar="V", help="gains..., mass, friction")
    s1.add_argument("--episode-seed", type=int, default=None,
                    help="default: first episode seed of --param-idx in the main evaluation")
    s1.add_argument("--change-at", type=int, default=None)
    s1.add_argument("--change-joint", default="leg_joint")
    s1.add_argument("--change-value", type=float, default=None)
    s1.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    s1.add_argument("--out", required=True, help="output .mp4 (a .gif is written next to it)")
    s2 = sub.add_parser("all", help="all report clips with the fixed selection rules")
    s2.add_argument("--root", default="runs/headroom_2m/wide_gain_mass")
    s2.add_argument("--infeasible", default="results_wide/infeasible_sets.csv")
    s2.add_argument("--out", default="results_wide/videos")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    root = Path(args.root)
    if args.cmd == "all":
        return make_all(root, Path(args.out), Path(args.infeasible) if args.infeasible else None)

    pset = load_param_set(root / "eval_params.json")
    base = gym.make(pset["env_id"])
    names = actuator_names(base.unwrapped.model)
    skip, fps = frame_skip(base.unwrapped.dt)
    params = (DynParams.from_dict(pset["params"][args.param_idx]) if args.param_idx is not None
              else DynParams.from_vector(args.params))
    ep_seed = args.episode_seed if args.episode_seed is not None else int(pset["seed"]) + 1000 * (args.param_idx or 0)
    change = None
    if args.change_at is not None:
        change = {"change_at_step": args.change_at, "change_actuator": names.index(args.change_joint),
                  "change_value": args.change_value}
    agent, norm, meta = load_policy(root, args.method, args.seed)
    ep = run_episode(agent, norm, meta, args.method, args.seed, params, ep_seed, render_steps="all", change=change,
                     max_steps=args.max_steps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = f"{label(args.method)}, seed {args.seed}, episode seed {ep_seed}; {params_text(params, names)}"
    write_mp4(side_by_side_frames([ep], [label(args.method)], header, skip, fps), out, fps)
    write_gif(side_by_side_frames([ep], [label(args.method)], header, skip, fps), out.with_suffix(".gif"), fps)
    print(f"{out}: {ep.length} steps, return {ep.ret:.3f}, fell {ep.fell}, frames every {skip} steps at {fps:.2f} fps; "
          f"command: {' '.join(shlex.quote(a) for a in (argv or sys.argv[1:]))}")
    return ep


if __name__ == "__main__":
    main()
