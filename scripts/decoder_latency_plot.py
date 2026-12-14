"""Plot cached query scaling separately from cache preparation."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path("reports/efficient_decoder/latency_k")


def plot():
    with (ROOT/"summary.csv").open() as f:
        data = list(csv.DictReader(f))
    ks = [int(row["k"]) for row in data]
    def series(key):
        return [float(row[key]) for row in data]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(left=.09, right=.97, bottom=.135, top=.79, wspace=.24, hspace=.45)
    fig.text(.035,.94,"Inference latency as the expert count grows",fontsize=19,
             weight="bold",color="#172f46")
    fig.text(.035,.892,"Clip and Chair   /   CPU, FP32, four threads   /   256 random features   /   Random weights",
             color="#486074",fontsize=11)
    for ax, n in zip(axes.flat, (8192, 128, 1, 0)):
        if n:
            ax.plot(ks, series(f"M2_{n}_ms"), "o-", lw=2.2, color="#bc5127", label="Full MoE (M2)")
            ax.plot(ks, series(f"cached_{n}_ms"), "s-", lw=2.2, color="#00776d", label="Efficient MoE, cached")
            title = "1 query" if n==1 else f"{n:,} queries"
            if n > 1:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(ScalarFormatter())
                title += "   ·   log scale"
            else:
                ax.set_ylim(bottom=0)
        else:
            ax.plot(ks, series("build_ms"), "D-", lw=2.2, color="#5863a5")
            ax.set_ylim(bottom=0)
            title = "Efficient MoE   ·   one cache build"
        ax.set_title(title, loc="left", color="#172f46", fontsize=12, weight="bold", pad=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, ks)
        ax.set_ylabel("Time (ms)")
        ax.grid(axis="y", color="#d5dfe6", alpha=.7, which="both")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#405969", length=0, pad=5)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.026,.88), ncol=2, frameon=False)
    fig.text(.035,.043,"Horizontal axis: number of experts (K). Query times exclude setup. The 8,192-point workload uses chunks of 256.",
             fontsize=10,color="#486074")
    fig.savefig(ROOT/"latency.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
