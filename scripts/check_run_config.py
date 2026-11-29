"""Verify that an existing run directory was trained with the settings requested now.

Used by run_one.sh before reusing a finished run (resume / adding seeds). Accepts the same override
flags as train.py, builds the config train.py WOULD use, and compares the fields that define the
experiment. Exits non-zero with a readable message on any mismatch.

    python scripts/check_run_config.py --run-dir runs/x/dr/seed_1 --method dr --env-id Hopper-v5 \
        --total-steps 2000000 --num-envs 1
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

# (section, key) pairs that must match for two runs to belong to the same experiment
FIELDS = [("run", "env_id"), ("run", "method"), ("run", "total_steps"), ("run", "num_envs"),
          ("ppo", "num_steps"), ("ppo", "target_kl"), ("randomization", "gain_range"),
          ("randomization", "mass_range"), ("randomization", "friction_range")]


def load_train_module():
    spec = importlib.util.spec_from_file_location("train", HERE / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Only compared for the methods that use them, so Phase-1 runs (whose config.yaml predates these
# sections) can still be reused.
_HIST = [("history", k) for k in ("length", "latent_dim", "embed_dim", "channels", "conv_impl")]
METHOD_FIELDS = {
    "history_mlp": _HIST + [("history", "encoder_lr")],
    "history_mlp_frozen": _HIST,
    "rma": [("history", k) for k in ("length", "latent_dim", "embed_dim", "channels", "conv_impl")]
           + [("rma", k) for k in ("mu_hidden", "phase1_env_steps", "phase2_env_steps", "phase2_batch_steps",
                                   "phase2_epochs", "phase2_minibatch", "phase2_lr", "phase2_action",
                                   "phase2_buffer_rounds")],
}


# Keys added after some runs were made: a missing key means the run used this (then implicit) default.
LEGACY_DEFAULTS = {("history", "encoder_lr"): None}


def mismatches(existing: dict, requested: dict) -> list[str]:
    out = []
    method = requested.get("run", {}).get("method")
    for sec, key in FIELDS + METHOD_FIELDS.get(method, []):
        a = existing.get(sec, {}).get(key, LEGACY_DEFAULTS.get((sec, key)))
        b = requested.get(sec, {}).get(key)
        if a != b:
            out.append(f"{sec}.{key}: existing={a!r} requested={b!r}")
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--run-dir", required=True)
    known, rest = p.parse_known_args(argv)
    train = load_train_module()
    requested = train.build_config(train.parse_args(rest))
    existing = yaml.safe_load((Path(known.run_dir) / "config.yaml").read_text())
    bad = mismatches(existing, requested)
    if bad:
        print(f"ERROR: {known.run_dir} was trained with different settings; refusing to reuse it:", file=sys.stderr)
        for line in bad:
            print("  " + line, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
