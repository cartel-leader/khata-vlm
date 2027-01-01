"""Show how the share of right totals and audits changes with the length of a bill and of its prices.

python scripts/plot_limits.py results/wide_limits.json first=runs/first wide=runs/wide   counts and saves
uv run --with matplotlib python scripts/plot_limits.py results/wide_limits.json docs/limits.png   draws
"""
import json
import sys
from pathlib import Path

from khata.data.dataset import make_example
from khata.eval.compare import load_hits

GROUPS = {"items": ["2-4", "5-6", "7-8", "9-10", "11-12", "13", "14"], "digits": ["2", "3", "4", "5", "6"]}
# The last group that each model saw in training.
SEEN = {"first": {"items": "7-8", "digits": "3"}, "wide": {"items": "11-12", "digits": "5"}}


def group_of(value, groups):
    return next(g for g in groups if int(g.split("-")[0]) <= value <= int(g.split("-")[-1]))


def count(folder):
    """{"items": {group: [right, asked]}, "digits": ...}. test_wide plus the set that goes beyond it."""
    counts = {what: {g: [0, 0] for g in groups} for what, groups in GROUPS.items()}
    for split in ("test_wide", "far_length", "far_prices"):
        for (kind, name), hit in load_hits(folder, split).items():
            if kind not in ("compute", "audit"):
                continue
            # The same bill can be made again from its number.
            items = make_example(split, int(name.split("-")[-1]), kind, with_image=False)["bill"].items
            sizes = {"items": len(items), "digits": max(len(str(i.rate // 100)) for i in items)}
            for what, value in sizes.items():
                if split in ("test_wide", {"items": "far_length", "digits": "far_prices"}[what]):
                    cell = counts[what][group_of(value, GROUPS[what])]
                    cell[0] += int(hit)
                    cell[1] += 1
    return counts


def interval(right, asked, z=1.96):
    """95% Wilson interval of a share. It also works when every answer is wrong."""
    p, d = right / asked, 1 + z * z / asked
    middle, half = p + z * z / asked / 2, z * (p * (1 - p) / asked + z * z / asked**2 / 4) ** 0.5
    return (middle - half) / d, (middle + half) / d


def draw(counts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    looks = {"first": ("#f47230", "First model"), "wide": ("#257de0", "Trained on wider bills")}
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": ink, "ytick.color": muted,
                         "axes.edgecolor": grid, "grid.color": grid, "axes.axisbelow": True})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True, width_ratios=[7, 5])
    titles = {"items": "By number of items on the bill", "digits": "By digits in the longest price"}
    for ax, what in zip(axes, GROUPS):
        for name, (colour, label) in looks.items():
            cells = counts[name][what]
            shares = [100 * right / asked for right, asked in cells.values()]
            for x, cell in enumerate(cells.values()):
                ax.plot([x, x], [100 * v for v in interval(*cell)], color=colour, lw=1.2, alpha=0.45, zorder=2)
            ax.plot(shares, color=colour, lw=2, marker="o", ms=7, mec="white", mew=1.4, label=label, zorder=3)
            end = GROUPS[what].index(SEEN[name][what]) + 0.5
            ax.axvline(end, color=colour, lw=1.2, ls=(0, (4, 3)), zorder=1)
            ax.annotate("longest it saw\nin training", (end, 121), (-4, 0), textcoords="offset points",
                        ha="right", va="top", fontsize=8, color=muted)
        ax.set_title(titles[what], loc="left", fontsize=10.5)
        ax.set_xticks(range(len(GROUPS[what])), GROUPS[what])
        ax.set_ylim(-3, 122)
        ax.set_yticks(range(0, 101, 25), [f"{y}%" for y in range(0, 101, 25)])
        ax.grid(axis="y")
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.99, 0.035, "right totals and audits, thin lines: 95% interval", ha="right", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2)
    fig.savefig(path, dpi=180, facecolor="white")


if __name__ == "__main__":
    source, rest = Path(sys.argv[1]), sys.argv[2:]
    if "=" in rest[0]:
        folders = dict(a.split("=", 1) for a in rest)
        source.write_text(json.dumps({name: count(folder) for name, folder in folders.items()}, indent=1))
    else:
        draw(json.loads(source.read_text()), rest[0])
