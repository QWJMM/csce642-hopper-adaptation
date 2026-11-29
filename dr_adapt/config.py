"""Tiny config helper: load the YAML defaults and apply overrides.

We keep configs as plain nested dicts (not a framework) so they are easy to read,
dump to `config.yaml` next to every run, and reload for evaluation.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict, override: dict) -> dict:
    """Return a copy of `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def default_config() -> dict:
    """Merge all default YAML files into one config dict."""
    cfg: dict = {}
    for name in ["ppo_mujoco.yaml", "randomization.yaml", "methods.yaml"]:
        cfg = deep_update(cfg, load_yaml(CONFIG_DIR / name))
    return cfg


def save_yaml(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
