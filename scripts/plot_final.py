"""Draw the scores of the final model next to an earlier model and SmolVLM.

uv run --with matplotlib python scripts/plot_final.py results docs/final_model.png
"""
import json
import sys
from pathlib import Path

from plot_results import GRID, INK, MUTED, clean, plt

BLUE, GREY, ORANGE = "#257de0", "#a9a9a9", "#f47230"
BILLS = {"test": "Familiar bills", "ood_length": "9 to 10 items", "ood_values": "New names, 4-digit prices",
         "ood_layout": "One held-out layout", "test_wide": "Wide mix", "far_names": "Names never seen",
         "far_layout": "New fonts and columns", "far_length": "13 to 14 items", "far_prices": "6-digit prices"}
PHOTOS = {"all_photos": "All photos", "sroie": "Malaysia (SROIE)", "cord": "Indonesia (CORD)",
          "pharmacy": "Indian pharmacy", "india": "Indian shop", "india2": "Indian, second set"}


def draw(ax, rows, other, final, kind, colour, title):
    """One line per test set: from the other model to the final one."""
    for y, name in enumerate(rows):
        a, b = 100 * other[name][kind]["accuracy"], 100 * final[name][kind]["accuracy"]
        ax.plot([a, b], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter(a, y, s=64, color=colour, edgecolor="white", linewidth=1.6, zorder=2)
        ax.scatter(b, y, s=64, color=BLUE, edgecolor="white", linewidth=1.6, zorder=3)
        for x, left, ink in ((a, a < b, MUTED), (b, b < a, INK)):
            ax.annotate(f"{x + 1e-6:.0f}", (x, y), (-8 if left else 8, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=9, color=ink)
    ax.set_yticks(range(len(rows)), [f"{label} ({final[s][kind]['n']})" for s, label in rows.items()])
    ax.invert_yaxis()
    ax.set_xlim(-9, 109)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    clean(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")


def main():
    results, path = Path(sys.argv[1]), sys.argv[2]
    models = {f: json.loads((results / f"{f}.json").read_text())["methods"]
              for f in ("wide_bills", "final_model", "final_model_smolvlm")}
    first, final = models["wide_bills"]["first"]["scores"], models["final_model"]["final"]["scores"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), width_ratios=[1, 1])
    draw(axes[0], BILLS, first, final, "sums", GREY, "Generated bills: right totals and audits")
    draw(axes[1], PHOTOS, models["final_model_smolvlm"]["smolvlm"]["scores"], final, "read", ORANGE,
         "Real photos: final total read right")
    dots = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c) for c in (GREY, ORANGE, BLUE)]
    fig.legend(dots, ["first model", "SmolVLM-256M, as published", "final model"], loc="lower center",
               ncol=3, frameon=False, fontsize=9.5)
    fig.text(0.99, 0.965, "in brackets: number of questions", ha="right", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97), w_pad=2)
    fig.savefig(path, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
