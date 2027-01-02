"""Draw the two figures of the README from results/comparison.json.

uv run --with matplotlib python scripts/plot_results.py results/comparison.json docs
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
NAMES = {"before": "Before (SFT, step 2,250)", "rejection": "Copy own right answers",
         "grpo": "GRPO", "grpo_no_std": "GRPO, no division by spread",
         "step_grpo": "GRPO, every line checked (RLVF)", "ppo": "PPO", "dpo": "DPO", "rlaif": "DPO, pairs from an AI judge (RLAIF)",
         "orpo": "ORPO", "gold": "SFT on worked solutions", "full_sft": "Full SFT, similar GPU time"}
COLOURS = {"grpo": "#257de0", "rejection": "#f47230", "gold": "#00b894", "grpo_no_std": "#f2a600"}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True})


def clean(ax):
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def by_score(methods):
    """Names of the methods, the best one on totals and audits first."""
    return sorted(methods, key=lambda n: -methods[n]["scores"]["test"]["sums"]["accuracy"])


def draw_scores(methods, path):
    """One row per method: mean with its 95% interval, and the single seeds as rings below it."""
    names = by_score(methods)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.5 * len(names) + 1.5), sharey=True)
    panels = (("sums", "Totals and audits (800 test questions)"), ("find", "Find an item (400 test questions)"))
    for ax, (group, title) in zip(axes, panels):
        for y, name in enumerate(names):
            s = methods[name]["scores"]["test"][group]
            low, high = (100 * x for x in s["ci95"])
            ax.plot([low, high], [y, y], color="#257de0", lw=2, solid_capstyle="round", zorder=2)
            if len(s["seeds"]) > 1:
                ax.scatter([100 * x for x in s["seeds"]], [y + 0.24] * len(s["seeds"]), s=22, zorder=3,
                           facecolor="white", edgecolor=MUTED, linewidth=1.1)
            ax.scatter(100 * s["accuracy"], y, s=70, color="#257de0", edgecolor="white", linewidth=2, zorder=4)
            ax.annotate(f"{100 * s['accuracy']:.1f}%", (100 * s["accuracy"], y), (0, 9),
                        textcoords="offset points", ha="center", fontsize=9.5)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(55, 101)
        ax.set_xticks(range(60, 101, 10), [f"{x}%" for x in range(60, 101, 10)])
        ax.grid(axis="y", visible=False)
        clean(ax)
    axes[0].set_yticks(range(len(names)), [NAMES[n] for n in names])
    axes[0].set_ylim(len(names) - 0.5, -0.7)
    fig.text(0.99, 0.02, "dot: mean, line: 95% interval over questions, rings: single seeds",
             ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.5)
    fig.savefig(path, dpi=180, facecolor="white")


def draw_curves(methods, start, path):
    """Validation score during training, averaged over seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
    for ax, kinds, title in ((axes[0], ("compute", "audit"), "Totals and audits (256 validation questions)"),
                             (axes[1], ("find",), "Find an item (128 validation questions)")):
        for name, colour in COLOURS.items():
            if name not in methods:
                continue
            runs = [[start, *v] for v in methods[name]["val"]]
            steps = [row["step"] for row in runs[0]]
            mean = [100 * sum(run[i][k] for run in runs for k in kinds) / len(runs) / len(kinds)
                    for i in range(len(steps))]
            ax.plot(steps, mean, color=colour, lw=2, marker="o", ms=6, mec="white", mew=1.2,
                    label=NAMES[name], solid_capstyle="round")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("training step (16 bills each)")
        ax.set_xticks(steps)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
        ax.grid(axis="x", visible=False)
        clean(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    fig.savefig(path, dpi=180, facecolor="white")


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    methods = json.loads(source.read_text())["methods"]
    # All methods start from step 2,250 of the second SFT run, which was scored on the same bills.
    sft = json.loads((source.parent / "sft_run2.json").read_text())["val"]
    start = {**next(v for v in sft if v["step"] == 2250), "step": 0}
    draw_scores(methods, out / "comparison.png")
    draw_curves(methods, start, out / "training_curves.png")
