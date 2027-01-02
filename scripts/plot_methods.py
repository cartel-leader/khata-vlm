"""Draw the figures of the method comparison from results/methods.json.

uv run --with matplotlib python scripts/plot_methods.py results/methods.json docs
"""
import json
import sys
from pathlib import Path

from matplotlib.patheffects import withStroke
from plot_results import GRID, INK, MUTED, NAMES, by_score, clean, draw_scores, plt

BLUE, ORANGE = "#257de0", "#f47230"
SHORT = {"step_grpo": "GRPO, line checks (RLVF)", "rlaif": "DPO, AI judge (RLAIF)"}  # for the small panels


def draw_cost(methods, path):
    """Accuracy against all the GPU time a method needs: sampling, judging and training."""
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    start = 100 * methods["before"]["scores"]["test"]["sums"]["accuracy"]
    ax.axhline(start, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate("before training", (0, start), (4, 5), textcoords="offset points", fontsize=9, color=MUTED)
    for name, m in methods.items():
        if not m["train_minutes"]:
            continue
        x = sum(m["train_minutes"]) / len(m["train_minutes"]) + m.get("minutes_before_training", 0)
        s = m["scores"]["test"]["sums"]
        ax.plot([x, x], [100 * v for v in s["ci95"]], color="#b9d6f6", lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(x, 100 * s["accuracy"], s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        # The white edge keeps a name readable where it crosses the line of another method.
        # Two names have no room on the right, because the next method is too close.
        place, align = {"grpo": ((-8, -3), "right"), "rejection": ((0, -16), "center")}.get(name, ((8, -3), "left"))
        ax.annotate(NAMES[name], (x, 100 * s["accuracy"]), place, textcoords="offset points", ha=align, fontsize=9.5,
                    path_effects=[withStroke(linewidth=3, foreground="white")], zorder=4)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.45)
    ax.set_xlabel("GPU minutes on one T4, for one seed")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
    ax.set_title("Totals and audits (800 test questions)", loc="left", fontsize=10.5, color=INK)
    clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")


def draw_changes(methods, path):
    """How many wrong answers did training fix, and how many right ones did it break?"""
    names = [n for n in by_score(methods) if "changes" in methods[n]]
    kinds = (("compute", "Totals"), ("audit", "Audits"), ("find", "Find an item"))
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 0.42 * len(names) + 1.5), sharey=True, sharex=True)
    for ax, (kind, title) in zip(axes, kinds):
        for y, name in enumerate(names):
            c = methods[name]["changes"]["test"][kind]
            ax.barh(y, c["fixed"], height=0.52, color=BLUE, zorder=2)
            ax.barh(y, -c["broken"], height=0.52, color=ORANGE, zorder=2)
            ax.annotate(f"{c['fixed']:g}", (c["fixed"], y), (4, 0), textcoords="offset points",
                        va="center", fontsize=9)
            ax.annotate(f"{c['broken']:g}", (-c["broken"], y), (-4, 0), textcoords="offset points",
                        va="center", ha="right", fontsize=9)
        ax.axvline(0, color=INK, lw=0.8, zorder=3)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):.0f}")
        clean(ax)
    axes[0].margins(x=0.18)
    axes[0].set_yticks(range(len(names)), [NAMES[n] for n in names])
    axes[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE)],
               ["right before, wrong now", "wrong before, right now"], loc="lower center", ncol=2,
               frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    fig.savefig(path, dpi=180, facecolor="white")


def draw_learning(methods, start, path):
    """Validation score during training: one panel per method, the others in grey behind it."""
    names = [n for n in by_score(methods) if methods[n]["val"][0]]
    curves = {}
    for name in names:
        runs = [[start, *v] for v in methods[name]["val"]]
        curves[name] = ([row["step"] for row in runs[0]],
                        [[50 * (row["compute"] + row["audit"]) for row in run] for run in runs])
    columns = 4
    lines = -(-len(names) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(9.5, 2.3 * lines + 0.5), sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names):
        for other, (steps, runs) in curves.items():
            mean = [sum(p) / len(p) for p in zip(*runs)]
            ax.plot(steps, mean, color=BLUE if other == name else GRID, lw=2 if other == name else 1.3,
                    zorder=3 if other == name else 1, solid_capstyle="round")
        for run in curves[name][1]:
            ax.scatter(curves[name][0], run, s=9, color=MUTED, zorder=2, linewidth=0)
        ax.set_title(SHORT.get(name, NAMES[name]), loc="left", fontsize=9.5, color=INK)
        ax.set_xticks([0, 50, 100, 150])
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
        clean(ax)
    fig.text(0.99, 0.01, "training step. Totals and audits, 256 validation questions. Line: mean, dots: single seeds",
             ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=180, facecolor="white")


def draw_dpo(tries, start, path):
    """DPO only asks for a gap between the two answers. With large steps it gets one by making both unlikely."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), width_ratios=(1.15, 1, 1))
    rates = tries["dpo_learning_rate"]
    axes[0].axhline(50 * (start["compute"] + start["audit"]), color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    axes[0].annotate("before training", (3, 50 * (start["compute"] + start["audit"])), (0, 5),
                     textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    axes[0].plot(range(len(rates)), [100 * sum(v) / len(v) for v in rates.values()], color=BLUE, lw=2, zorder=2)
    for x, scores in enumerate(rates.values()):
        axes[0].scatter([x] * len(scores), [100 * v for v in scores], s=45, color=BLUE, edgecolor="white", zorder=3)
    axes[0].set_xticks(range(len(rates)), rates)
    axes[0].set_xlabel("learning rate")
    axes[0].set_ylim(0, 85)
    axes[0].yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
    axes[0].set_title("Totals and audits, validation", loc="left", fontsize=10.5, color=INK)
    moves = tries["dpo_log_probability_against_start"]
    for ax, (rate, rows) in zip(axes[1:], moves.items()):
        ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for key, color in (("better", BLUE), ("worse", ORANGE)):
            ax.plot([0] + [r["step"] for r in rows], [0] + [r[key] for r in rows], color=color, lw=2, zorder=2,
                    label=f"{key} answer")
        ax.set_ylim(min(r["worse"] for rows in moves.values() for r in rows) * 1.1, 1.5)
        ax.set_xlabel("training step")
        ax.set_title(f"Log-probability, rate {rate}", loc="left", fontsize=10.5, color=INK)
    axes[1].legend(loc="lower left", frameon=False, fontsize=9.5)
    for ax in axes:
        clean(ax)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path, dpi=180, facecolor="white")


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    methods = json.loads(source.read_text())["methods"]
    sft = json.loads((source.parent / "sft_run2.json").read_text())["val"]
    start = {**next(v for v in sft if v["step"] == 2250), "step": 0}
    draw_scores(methods, out / "methods.png")
    draw_cost(methods, out / "methods_cost.png")
    draw_changes(methods, out / "methods_changes.png")
    draw_learning(methods, start, out / "methods_learning.png")
    draw_dpo(json.loads((source.parent / "methods_tries.json").read_text()), start, out / "methods_dpo.png")
