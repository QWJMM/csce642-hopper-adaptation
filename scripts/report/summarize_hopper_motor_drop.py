"""Summarize matched DR and motor-drop-trained DR seeds."""

import argparse
import csv
import json
from pathlib import Path
import statistics

from scipy.stats import t


METRICS = (
    "static_return",
    "reached",
    "changed_return",
    "changed_survival",
    "control_return",
    "control_survival",
    "return_effect",
    "survival_effect",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("provide at least two distinct training seeds")

    runs = [(seed, json.loads((args.runs / f"seed_{seed}" / "metrics.json").read_text()))
            for seed in args.seeds]
    args.out.mkdir(parents=True, exist_ok=True)
    with ((args.out / "seed_differences.csv").open("w", newline="") as detail,
          (args.out / "paired_summary.csv").open("w", newline="") as summary):
        detail_writer, summary_writer = csv.writer(detail), csv.writer(summary)
        detail_writer.writerow(["seed", "metric", "baseline", "motor_drop_training", "difference"])
        summary_writer.writerow(["metric", "n_seeds", "baseline_mean", "motor_drop_training_mean",
                                 "difference", "ci95_low", "ci95_high"])
        for metric in METRICS:
            baseline = [run["baseline"][metric] for _, run in runs]
            trained = [run["trained"][metric] for _, run in runs]
            differences = [new - old for old, new in zip(baseline, trained)]
            for (seed, _), old, new, diff in zip(runs, baseline, trained, differences):
                detail_writer.writerow([seed, metric, old, new, diff])
            n = len(differences)
            mean = statistics.mean(differences)
            half = t.ppf(0.975, n - 1) * statistics.stdev(differences) / n**0.5
            summary_writer.writerow([metric, n, statistics.mean(baseline), statistics.mean(trained),
                                     mean, mean - half, mean + half])
            print(f"{metric}: {mean:+.3f} [{mean-half:+.3f}, {mean+half:+.3f}] (n={n})")


if __name__ == "__main__":
    main()
