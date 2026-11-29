"""Completeness and consistency check of a finished experiment root (no training, no evaluation).

    .venv/Scripts/python.exe scripts/report/check_completeness.py --root runs/headroom_2m/wide_gain_mass \
        --out results_wide/completeness.md

For every (method, seed):
  * training finished: model.pt exists and the last logged global_step of progress.csv is within one rollout
    (num_steps x num_envs) of run.total_steps; RMA: progress.csv reaches rma.phase1_env_steps and
    progress_phase2.csv reaches rma.phase2_env_steps (the two phases of the same 2M-step budget);
  * evaluation complete: eval_train_range*.csv contains every param_idx of eval_params.json with
    eval.episodes_per_param episodes each and is not older than model.pt, eval_nominal*.csv exists (RMA: also
    the _true_z / _const_z variants);
  * config consistent: every run's randomization ranges equal the ranges in eval_params.json, and env_id,
    total_steps, target_kl, num_envs and eval.eval_seed / n_params are identical across runs (and match
    eval_params.json where it records them).
Exits with status 1 if anything is missing or inconsistent.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

RANGE_KEYS = ["gain_range", "mass_range", "friction_range"]
SHARED = [("run", "env_id"), ("run", "total_steps"), ("run", "num_envs"), ("ppo", "num_steps"), ("ppo", "target_kl"),
          ("eval", "eval_seed"), ("eval", "n_params"), ("eval", "episodes_per_param")]
EVAL_VARIANTS = {"rma": ["", "_true_z", "_const_z"]}


def _last_step(path: Path, col: str = "global_step") -> int | None:
    if not path.exists():
        return None
    d = pd.read_csv(path, usecols=[col])
    return int(d[col].iloc[-1]) if len(d) else None


def check_training(seed_dir: Path, cfg: dict) -> list[str]:
    problems = []
    if not (seed_dir / "model.pt").exists():
        problems.append("model.pt missing")
    total = int(cfg["run"]["total_steps"])
    rollout = int(cfg["ppo"]["num_steps"]) * int(cfg["run"].get("num_envs", 1))
    last = _last_step(seed_dir / "progress.csv")
    if cfg["run"]["method"] == "rma":
        p1, p2 = int(cfg["rma"]["phase1_env_steps"]), int(cfg["rma"]["phase2_env_steps"])
        if last is None or last < p1:
            problems.append(f"phase 1 incomplete: progress.csv last global_step {last} < phase1_env_steps {p1}")
        last2 = _last_step(seed_dir / "progress_phase2.csv", "phase2_steps")
        if last2 is None or last2 < p2:
            problems.append(f"phase 2 incomplete: progress_phase2.csv last phase2_steps {last2} < {p2}")
    elif last is None or last < total - rollout:
        problems.append(f"training incomplete: progress.csv last global_step {last} < {total} - {rollout}")
    return problems


def check_eval(seed_dir: Path, method: str, n_params: int, episodes: int) -> list[str]:
    problems = []
    for suf in EVAL_VARIANTS.get(method, [""]):
        f = seed_dir / f"eval_train_range{suf}.csv"
        if not f.exists():
            problems.append(f"{f.name} missing")
        else:
            counts = pd.read_csv(f, usecols=["param_idx"])["param_idx"].value_counts()
            missing = sorted(set(range(n_params)) - set(counts.index))
            short = sorted(int(i) for i, c in counts.items() if c < episodes)
            if missing:
                problems.append(f"{f.name}: param_idx missing {missing}")
            if short:
                problems.append(f"{f.name}: fewer than {episodes} episodes for param_idx {short}")
        if not (seed_dir / f"eval_nominal{suf}.csv").exists():
            problems.append(f"eval_nominal{suf}.csv missing")
        model = seed_dir / "model.pt"
        if f.exists() and model.exists() and f.stat().st_mtime < model.stat().st_mtime:
            problems.append(f"{f.name} is older than model.pt (stale evaluation?)")
    return problems


def check_root(root: Path, methods: list[str], seeds: list[int]) -> tuple[pd.DataFrame, list[str]]:
    """Per-run table (method, seed, ok, problems) and a list of cross-run consistency problems."""
    params = json.loads((root / "eval_params.json").read_text(encoding="utf-8"))
    n_params = len(params["params"])
    rows, configs, global_problems = [], {}, []
    for m in methods:
        for s in seeds:
            sd = root / m / f"seed_{s}"
            if not (sd / "config.yaml").exists():
                rows.append({"method": m, "seed": s, "ok": False, "problems": "run directory / config.yaml missing"})
                continue
            cfg = yaml.safe_load((sd / "config.yaml").read_text(encoding="utf-8"))
            configs[(m, s)] = cfg
            pr = []
            if cfg["run"]["method"] != m or int(cfg["run"]["seed"]) != s:
                pr.append(f"config says method={cfg['run']['method']} seed={cfg['run']['seed']}")
            for k in RANGE_KEYS:
                if list(cfg["randomization"][k]) != list(params["ranges"][k]):
                    pr.append(f"randomization.{k} {cfg['randomization'][k]} != eval_params {params['ranges'][k]}")
            pr += check_training(sd, cfg)
            pr += check_eval(sd, m, n_params, int(cfg["eval"]["episodes_per_param"]))
            rows.append({"method": m, "seed": s, "ok": not pr, "problems": "; ".join(pr)})
    for sec, key in SHARED:
        vals = {repr(c.get(sec, {}).get(key)) for c in configs.values()}
        if len(vals) > 1:
            global_problems.append(f"{sec}.{key} differs across runs: {sorted(vals)}")
    if configs:
        c0 = next(iter(configs.values()))
        if c0["run"]["env_id"] != params.get("env_id", c0["run"]["env_id"]):
            global_problems.append(f"env_id {c0['run']['env_id']} != eval_params {params['env_id']}")
        if "seed" in params and int(c0["eval"]["eval_seed"]) != int(params["seed"]):
            global_problems.append(f"eval.eval_seed {c0['eval']['eval_seed']} != eval_params seed {params['seed']}")
        if int(c0["eval"]["n_params"]) != n_params:
            global_problems.append(f"eval.n_params {c0['eval']['n_params']} != {n_params} sets in eval_params.json")
    return pd.DataFrame(rows), global_problems


def write_report(table: pd.DataFrame, global_problems: list[str], root: Path, path: Path) -> None:
    params = json.loads((root / "eval_params.json").read_text(encoding="utf-8"))
    ok = bool(table["ok"].all()) and not global_problems
    bad = table[~table["ok"]]
    counts = table.groupby("method", sort=False)["ok"].agg(["sum", "count"]).reset_index()
    lines = [f"# Completeness check: `{root.as_posix()}`", "",
             f"Result: **{'PASS' if ok else 'FAIL'}** -- {int(table['ok'].sum())} / {len(table)} runs complete; "
             f"{len(global_problems)} cross-run inconsistencies.", "",
             f"Evaluation set: {len(params['params'])} parameter sets, ranges "
             + ", ".join(f"{k} = {params['ranges'][k]}" for k in RANGE_KEYS) + f", eval seed {params.get('seed')}.", "",
             "| Method | Complete runs |", "|---|---|",
             *[f"| {r.method} | {int(r['sum'])} / {int(r['count'])} |" for _, r in counts.iterrows()], "",
             "Checks per run: model.pt present; progress.csv reaches total_steps (within one rollout) -- RMA: phase 1 "
             "reaches phase1_env_steps and progress_phase2.csv reaches phase2_env_steps; eval_train_range*.csv covers "
             "every param_idx with episodes_per_param episodes (RMA: also _true_z / _const_z) and is not older than "
             "model.pt; eval_nominal*.csv present; config ranges equal eval_params.json. Across runs: env_id, total_steps, num_envs, num_steps, "
             "target_kl, eval seed / n_params / episodes_per_param identical.", ""]
    if len(bad):
        lines += ["## Problems", "", "| Method | Seed | Problems |", "|---|---|---|",
                  *[f"| {r.method} | {r.seed} | {r.problems} |" for r in bad.itertuples()], ""]
    if global_problems:
        lines += ["## Cross-run inconsistencies", "", *[f"- {p}" for p in global_problems], ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--methods", nargs="+",
                    default=["nominal", "dr", "oracle", "rma", "history_mlp", "history_mlp_frozen"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    ap.add_argument("--out", default=None, help="markdown report (optional)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    table, gp = check_root(root, args.methods, args.seeds)
    if args.out:
        write_report(table, gp, root, Path(args.out))
    bad = table[~table["ok"]]
    for r in bad.itertuples():
        print(f"INCOMPLETE {r.method} seed {r.seed}: {r.problems}")
    for p in gp:
        print(f"INCONSISTENT: {p}")
    print(f"{int(table['ok'].sum())} / {len(table)} runs complete, {len(gp)} cross-run inconsistencies")
    return 0 if bad.empty and not gp else 1


if __name__ == "__main__":
    sys.exit(main())
