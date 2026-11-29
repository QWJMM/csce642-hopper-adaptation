"""Draw the Hopper report figures from the evaluation CSVs (Times New Roman)."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.stats import sem, t


METHODS = {
    "nominal": "Nominal",
    "dr": "DR",
    "history_mlp": "History-MLP",
    "history_mlp_frozen": "History-MLP (frozen)",
    "rma": "RMA",
    "oracle": "Oracle",
}
BLUE = "#285b78"
GRAY = "#657783"


def read_seed(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    episodes = {(int(row["param_idx"]), int(row["episode"])): float(row["return"]) for row in rows}
    expected = {(parameter, episode) for parameter in range(50) for episode in range(2)}
    if episodes.keys() != expected or len(rows) != len(expected):
        raise ValueError(f"Expected exactly 50 parameter sets and two episodes per set: {path}")
    if not np.isfinite(list(episodes.values())).all():
        raise ValueError(f"Non-finite return in {path}")
    return np.mean(list(episodes.values()))


def seed_means(root, method, filename="eval_train_range.csv"):
    return np.array([read_seed(root / method / f"seed_{seed}" / filename) for seed in range(1, 11)])


def mean_ci(values):
    return np.mean(values), t.ppf(0.975, len(values) - 1) * sem(values)


def mean_marker(ax, x, values, color=BLUE):
    mean, half_width = mean_ci(values)
    ax.errorbar(x, mean, yerr=half_width, fmt="D", ms=5, capsize=4,
                color=color, linewidth=1.6, zorder=4)


def save(fig, destination):
    fig.savefig(destination, dpi=350, facecolor="white")
    plt.close(fig)


def main_figure(data, destination):
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    offsets = np.linspace(-0.20, -0.06, 10)
    for x, (method, values) in enumerate(data.items()):
        color = BLUE if method in {"dr", "rma", "oracle"} else GRAY
        ax.scatter(x + offsets, values, s=16, color=color, alpha=0.55, zorder=3)
        mean_marker(ax, x + 0.13, values, color)
    labels = [label.replace(" (frozen)", "\n(frozen)") for label in METHODS.values()]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.48, len(labels) - 0.55)
    ax.set_ylabel("Mean episodic return per seed")
    save(fig, destination)


def paired_figure(fixed, online, destination):
    differences = online - fixed
    mean, half_width = mean_ci(differences)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.8), layout="constrained")
    for nominal, estimated in zip(fixed, online):
        color = BLUE if estimated >= nominal else GRAY
        left.plot([0, 1], [nominal, estimated], "o-", color=color, alpha=0.62, ms=3.7)
    left.set_xticks([0, 1], ["Fixed nominal latent", "Online latent"])
    left.set_xlim(-0.22, 1.22)
    left.set_ylabel("Mean episodic return per seed")
    left.set_title("(a) Same policy, different latents", loc="left", fontweight="bold")
    right.axhline(0, color=GRAY, ls="--", lw=1)
    right.scatter(np.linspace(-0.20, -0.06, len(differences)), differences,
                  s=22, color=BLUE, alpha=0.65, zorder=3)
    mean_marker(right, 0.13, differences)
    right.set_xticks([-0.13, 0.13], ["Seed pairs", "Mean and 95% CI"])
    right.set_xlim(-0.37, 0.37)
    right.set_ylabel("Return difference (online minus fixed)")
    right.set_title("(b) Paired return differences", loc="left", fontweight="bold")
    right.text(0.98, 0.97, f"{mean:+.1f} [{mean-half_width:.1f}, {mean+half_width:.1f}]",
               transform=right.transAxes, ha="right", va="top", fontsize=10)
    right.margins(y=0.18)
    save(fig, destination)


def abrupt_change_figure(summary, destination):
    """Plot the change-minus-control estimates and the paired RMA contrast."""
    with summary.open(newline="", encoding="utf-8") as stream:
        rows = {(row["method"], row["metric"]): row for row in csv.DictReader(stream)}
    labels = ["DR", "RMA online", "RMA fixed", "Online minus fixed"]
    methods = [*labels[:3], "RMA online minus fixed"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True, layout="constrained")
    panels = [("return_effect", "200-step return difference", 1),
              ("survival_effect", "200-step survival difference (pp)", 100)]
    for ax, (metric, title, scale) in zip(axes, panels):
        ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True)
        for y, method in enumerate(methods):
            row = rows[method, metric]
            mean, low, high = (float(row[key]) * scale for key in ("mean", "ci_low", "ci_high"))
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="D", ms=5,
                        capsize=4, color=BLUE if y == 3 else GRAY)
        ax.set_xlabel(title)
        ax.set_ylim(3.55, -0.55)
    axes[0].set_yticks(range(len(labels)), labels)
    fig.suptitle("Leg-motor gain drop at step 150: change vs. matched control", fontweight="bold")
    save(fig, destination)


def drop_screen_figure(screen_csv, feasibility_csv, destination):
    """Left: drop minus matched control (DR, Oracle) per drop setting. Right: survival when the
    post-drop gain is in place from the first step (static-trained DR, Oracle)."""
    with screen_csv.open(newline="", encoding="utf-8") as stream:
        screen = {(r["actuator"], float(r["multiplier"])): r for r in csv.DictReader(stream)}
    with feasibility_csv.open(newline="", encoding="utf-8") as stream:
        feas = {(r["actuator"], float(r["multiplier"]), r["method"]): r for r in csv.DictReader(stream)
                if r["recipe"] == "static"}
    settings = [(a, m) for a in ("thigh_joint", "leg_joint", "foot_joint") for m in (0.3, 0.1, 0.0)]
    labels = [f"{a.split('_')[0].capitalize()} gain {m:.1f}" for a, m in settings]
    styles = {"dr": ("DR", GRAY, "o", -0.14), "oracle": ("Oracle", BLUE, "D", 0.14)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 4.5), sharey=True, layout="constrained",
                                      gridspec_kw={"width_ratios": [1.45, 1]})
    for ax in (left, right):
        ax.yaxis.grid(False)
        ax.xaxis.grid(True)
        for y in (2.5, 5.5):
            ax.axhline(y, color="#c9ced3", lw=0.8)
        ax.axhspan(-0.5 + settings.index(("leg_joint", 0.3)) + 0.02, 0.5 + settings.index(("leg_joint", 0.3)) - 0.02,
                   color="#f1e6c8", zorder=0)
    left.axvline(0, color=GRAY, ls="--", lw=1)
    for method, (name, color, marker, dy) in styles.items():
        for y, key in enumerate(settings):
            row = screen[key]
            mean, low, high = (float(row[f"{method}_drop_effect{s}"]) for s in ("", "_lo", "_hi"))
            left.errorbar(mean, y + dy, xerr=[[mean - low], [high - mean]], fmt=marker, ms=4.5, capsize=3,
                          color=color, lw=1.4, label=name if y == 0 else None)
            f = feas[(*key, method)]
            surv, lo, hi = (100 * float(f[k]) for k in ("survived", "survived_lo", "survived_hi"))
            lo, hi = max(lo, 0.0), min(hi, 100.0)
            right.errorbar(surv, y + dy, xerr=[[surv - lo], [hi - surv]], fmt=marker, ms=4.5, capsize=3,
                           color=color, lw=1.4)
        base = 100 * float(feas[("none", 1.0, method)]["survived"])
        right.axvline(base, color=color, ls=":", lw=1.2, label=f"{name}, no drop")
    left.set_yticks(range(len(labels)), labels)
    left.set_ylim(len(labels) - 0.5, -0.5)
    left.set_xlabel("Return change from the drop (drop minus no-drop control)")
    left.set_title("(a) Cost of a drop at action 150", loc="left", fontweight="bold")
    right.set_xlim(-4, 104)
    right.set_xlabel("Episodes alive after 350 actions (%)")
    right.set_title("(b) Post-drop gain from step 0", loc="left", fontweight="bold")
    handles = [h for ax in (left, right) for h in ax.get_legend_handles_labels()[0]]
    names = [n for ax in (left, right) for n in ax.get_legend_handles_labels()[1]]
    fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    save(fig, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Path to csce642-dr-adapt")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "report" / "report_plots")
    parser.add_argument("--abrupt-summary", type=Path, help="Optional summary from evaluate_hopper_motor_drop.py")
    parser.add_argument("--screen-summary", type=Path, default=Path("results_motor_drop/drop_screen/summary.csv"))
    parser.add_argument("--feasibility-summary", type=Path,
                        default=Path("results_motor_drop/drop_feasibility/summary.csv"))
    args = parser.parse_args()
    font = font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y",
                         "axes.axisbelow": True, "grid.color": "#e5e8eb",
                         "axes.unicode_minus": False})
    root = args.repo / "runs" / "headroom_2m" / "wide_gain_mass"
    data = {method: seed_means(root, method) for method in METHODS}
    fixed = seed_means(root, "rma", "eval_train_range_const_z.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    main_figure(data, args.out / "hopper_wide_returns.png")
    paired_figure(fixed, data["rma"], args.out / "rma_paired_latents.png")
    drop_screen_figure(args.repo / args.screen_summary, args.repo / args.feasibility_summary,
                       args.out / "drop_screen.png")
    if args.abrupt_summary:
        abrupt_change_figure(args.abrupt_summary, args.out / "hopper_abrupt_change.png")
    print(f"Font: {font}")
    for label, values in [*data.items(), ("RMA paired difference", data["rma"] - fixed)]:
        mean, width = mean_ci(values)
        print(f"{label}: {mean:.1f} [{mean-width:.1f}, {mean+width:.1f}] (n={len(values)})")


if __name__ == "__main__":
    main()
