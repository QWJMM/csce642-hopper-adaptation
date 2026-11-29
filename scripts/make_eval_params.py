"""Generate the fixed evaluation parameter set shared by all methods.

    python scripts/make_eval_params.py --env-id Hopper-v5 --out runs/screen_hopper/eval_params.json
"""

import argparse

from dr_adapt.config import default_config
from dr_adapt.envs.randomization import RandomizationConfig
from dr_adapt.eval.evaluate import make_eval_param_set, save_param_set


def main(argv=None):
    cfg = default_config()
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default=cfg["run"]["env_id"])
    p.add_argument("--n", type=int, default=cfg["eval"]["n_params"])
    p.add_argument("--seed", type=int, default=cfg["eval"]["eval_seed"])
    p.add_argument("--gain-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--mass-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.gain_range is not None:
        cfg["randomization"]["gain_range"] = list(args.gain_range)
    if args.mass_range is not None:
        cfg["randomization"]["mass_range"] = list(args.mass_range)
    rand_cfg = RandomizationConfig.from_dict(cfg["randomization"])
    save_param_set(make_eval_param_set(args.env_id, rand_cfg, args.n, args.seed), args.out)
    print(f"wrote {args.n} parameter sets to {args.out}")


if __name__ == "__main__":
    main()
