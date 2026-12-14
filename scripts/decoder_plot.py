"""Plot relative changes for the frozen decoder panel."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path("reports/efficient_decoder/full")


def plot(root):
    with (root/"comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.4), sharey=True)
    fig.subplots_adjust(left=.16, right=.97, top=.80, bottom=.15, wspace=.12)
    fig.text(.05, .93, "Frozen Efficient MoE   /   Test MAE reduction", fontsize=17,
             weight="bold", color="#162c42")
    fig.text(.05, .875, "Positive values favor the decoder. Each mesh was fitted separately at K = 32, seed 4540.",
             color="#4c6072", fontsize=11)
    limit = max(abs(float(r["mae_gain_pct_vs_"+b])) for r in rows for b in ("pe", "m2"))
    for ax, key, label in zip(axes, ("pe", "m2"), ("vs. PE-MLP refit", "vs. M2")):
        vals = [float(r["mae_gain_pct_vs_"+key]) for r in rows]
        ax.set_title(label, fontsize=12, weight="bold", color="#162c42")
        ax.axvline(0, color="#8290a0", lw=1)
        for i, value in enumerate(vals):
            color = "#06796e" if value >= 0 else "#bd4d27"
            ax.barh(i, value, color=color, height=.57)
            ax.annotate(f"{value:+.1f}%", (value, i), xytext=(4 if value >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if value >= 0 else "right",
                        fontsize=9, color=color)
        ax.set_xlim(-1.37*limit, 1.37*limit)
        ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
        ax.set_ylim(len(rows)-.4, -.6)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(length=0, colors="#334c60", pad=6)
        for y in (1.5, 3.5):
            ax.axhline(y, color="#c1cbd1", lw=.8)
        ax.spines[:].set_visible(False)
    fig.text(.05, .04, "Rows 1–2   Development       |       3–4   Initial check       |       5–12   Additional eight meshes",
             fontsize=10, color="#4c6072")
    fig.savefig(root/"mae.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(ROOT)
