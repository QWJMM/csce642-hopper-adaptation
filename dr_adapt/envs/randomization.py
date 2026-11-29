"""Dynamics randomization for Gymnasium MuJoCo (v5) environments.

The dynamics parameter vector is

    e = [gain_1, ..., gain_nu, mass_scale, friction_scale]

- gain_i        scales row i of `model.actuator_gear` (actuator i's force = gear * ctrl)
- mass_scale    scales every body's `body_mass` AND `body_inertia` by the same factor
- friction_scale scales column 0 (sliding friction) of `model.geom_friction`

Key design rules:
- Every change is computed from a saved copy of the *nominal* model values, never from the
  current (possibly already modified) values, so repeated resets cannot drift/accumulate.
- Mass/inertia changes leave derived constants (e.g. body_subtreemass) stale, so we call
  `mujoco.mj_setConst`. That call overwrites `data.qpos`, so we apply parameters BEFORE the
  inner env.reset().
- The mid-episode perturbation (`change_at_step`) only edits actuator_gear. Gear is read
  directly by the simulator at every step, so no recompute call is needed -- and calling
  mj_setConst there would corrupt the current state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np

MODES = ("nominal", "train", "fixed")


@dataclass
class RandomizationConfig:
    gain_range: tuple[float, float] = (0.3, 1.3)
    mass_range: tuple[float, float] = (0.7, 1.3)
    friction_range: tuple[float, float] = (0.5, 1.5)

    @classmethod
    def from_dict(cls, d: dict | None) -> "RandomizationConfig":
        d = d or {}
        return cls(**{k: tuple(v) for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {k: list(getattr(self, k)) for k in self.__dataclass_fields__}


@dataclass
class DynParams:
    """Raw (un-normalized) dynamics parameters. All entries are scales; nominal = 1."""

    gains: np.ndarray
    mass_scale: float = 1.0
    friction_scale: float = 1.0

    @classmethod
    def nominal(cls, nu: int) -> "DynParams":
        return cls(gains=np.ones(nu))

    def to_vector(self) -> np.ndarray:
        return np.concatenate([np.asarray(self.gains, dtype=np.float64),
                               [self.mass_scale, self.friction_scale]])

    @classmethod
    def from_vector(cls, v) -> "DynParams":
        v = np.asarray(v, dtype=np.float64)
        return cls(gains=v[:-2].copy(), mass_scale=float(v[-2]), friction_scale=float(v[-1]))

    def to_dict(self) -> dict:
        return {"gains": [float(g) for g in self.gains],
                "mass_scale": float(self.mass_scale),
                "friction_scale": float(self.friction_scale)}

    @classmethod
    def from_dict(cls, d: dict) -> "DynParams":
        return cls(gains=np.asarray(d["gains"], dtype=np.float64),
                   mass_scale=float(d["mass_scale"]), friction_scale=float(d["friction_scale"]))


def param_bounds(cfg: RandomizationConfig, nu: int) -> tuple[np.ndarray, np.ndarray]:
    """Lower/upper training bounds for the flat vector e (length nu + 2)."""
    lo = np.array([cfg.gain_range[0]] * nu + [cfg.mass_range[0], cfg.friction_range[0]])
    hi = np.array([cfg.gain_range[1]] * nu + [cfg.mass_range[1], cfg.friction_range[1]])
    return lo, hi


def normalize_params(vec: np.ndarray, cfg: RandomizationConfig) -> np.ndarray:
    """Map raw e to [-1, 1] using the TRAINING ranges.

    Values outside the training range (extrapolation tests) map outside [-1, 1] on purpose,
    so the Oracle/RMA see how far out of distribution they are.
    """
    lo, hi = param_bounds(cfg, len(vec) - 2)
    return (2.0 * (np.asarray(vec) - lo) / (hi - lo) - 1.0).astype(np.float32)


def sample_params(rng: np.random.Generator, cfg: RandomizationConfig, nu: int) -> DynParams:
    return DynParams(
        gains=rng.uniform(*cfg.gain_range, size=nu),
        mass_scale=float(rng.uniform(*cfg.mass_range)),
        friction_scale=float(rng.uniform(*cfg.friction_range)),
    )


class DynamicsRandomizationWrapper(gym.Wrapper):
    """Resample (or fix) MuJoCo dynamics parameters at every reset.

    Args:
        env: a Gymnasium MuJoCo env (e.g. gym.make("Hopper-v5")).
        cfg: training ranges.
        mode: "nominal" (never randomize), "train" (sample from cfg), "fixed" (use fixed_params).
        fixed_params: DynParams used in "fixed" mode.
        change_at_step: if set, at this step index of every episode (0-based, applied before
            executing that step's action) actuator `change_actuator` gets gain `change_value`.
    """

    def __init__(self, env: gym.Env, cfg: RandomizationConfig, mode: str = "train",
                 fixed_params: DynParams | None = None, change_at_step: int | None = None,
                 change_actuator: int = 0, change_value: float | None = None):
        super().__init__(env)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "fixed" and fixed_params is None:
            raise ValueError("mode='fixed' requires fixed_params")
        if change_at_step is not None and change_value is None:
            raise ValueError("change_at_step requires change_value")
        self.cfg = cfg
        self.mode = mode
        self.fixed_params = fixed_params
        self.change_at_step = change_at_step
        self.change_actuator = change_actuator
        self.change_value = change_value

        model = self.unwrapped.model
        self.nu = int(model.nu)
        # Saved nominal values. Every modification is computed from these copies.
        self._nominal = {
            "actuator_gear": model.actuator_gear.copy(),
            "body_mass": model.body_mass.copy(),
            "body_inertia": model.body_inertia.copy(),
            "geom_friction": model.geom_friction.copy(),
        }
        self._rng = np.random.default_rng()  # replaced when reset() receives a seed
        self.current = DynParams.nominal(self.nu)
        self._t = 0

    # --- parameter handling -------------------------------------------------------------
    @property
    def param_dim(self) -> int:
        return self.nu + 2

    def _apply(self, p: DynParams, recompute: bool = True) -> None:
        m = self.unwrapped.model
        nom = self._nominal
        m.actuator_gear[:] = nom["actuator_gear"] * np.asarray(p.gains)[:, None]
        m.body_mass[:] = nom["body_mass"] * p.mass_scale
        m.body_inertia[:] = nom["body_inertia"] * p.mass_scale  # same ratio as mass
        m.geom_friction[:] = nom["geom_friction"]
        m.geom_friction[:, 0] = nom["geom_friction"][:, 0] * p.friction_scale
        if recompute:
            # Refresh derived constants (body_subtreemass, dof_M0, ...). NOTE: overwrites qpos,
            # which is fine here because the caller resets the simulation state afterwards.
            mujoco.mj_setConst(m, self.unwrapped.data)
        self.current = DynParams(gains=np.array(p.gains, dtype=np.float64),
                                 mass_scale=p.mass_scale, friction_scale=p.friction_scale)

    def _choose_params(self) -> DynParams:
        if self.mode == "nominal":
            return DynParams.nominal(self.nu)
        if self.mode == "fixed":
            return self.fixed_params
        return sample_params(self._rng, self.cfg, self.nu)

    def _info(self, info: dict) -> dict:
        raw = self.current.to_vector()
        info["dyn_params"] = normalize_params(raw, self.cfg)
        info["dyn_params_raw"] = raw
        return info

    # --- gym API ------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            # Separate stream from the env's own np_random, derived deterministically from seed.
            self._rng = np.random.default_rng([seed, 0x5EED])
        self._apply(self._choose_params())  # BEFORE env.reset: mj_setConst clobbers qpos
        self._t = 0
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, self._info(info)

    def step(self, action):
        if self.change_at_step is not None and self._t == self.change_at_step:
            gains = self.current.gains.copy()
            gains[self.change_actuator] = self.change_value
            changed = DynParams(gains, self.current.mass_scale, self.current.friction_scale)
            self._apply(changed, recompute=False)  # gear only; mj_setConst would clobber qpos
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        return obs, reward, terminated, truncated, self._info(info)
