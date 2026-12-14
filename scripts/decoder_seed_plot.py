"""Plot paired test-MAE gains over two baselines across seeds."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

ROOT = Path("reports/efficient_decoder/seeds")


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def plot():
    pairs = read("pairs.csv")
    meshes = read("by_mesh.csv")
    scores = {r["group"]:r for r in read("summary.csv") if r["metric"] == "mae"}
    seeds = ["4540", "4541", "4542"]
    lookup = {(r["mesh"],r["seed"]):r for r in pairs}
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.6), sharey=True)
    fig.subplots_adjust(left=.14, right=.97, top=.81, bottom=.12, wspace=.10)
    fig.text(.035, .94, "Frozen Efficient MoE   /   Test MAE reduction", weight="bold",
             fontsize=18, color="#142f48")
    fig.text(.035, .89, "Positive values favor the decoder. Pooled values compare mean errors across matched fits.",
             color="#43566a", fontsize=11)
    cmap = LinearSegmentedColormap.from_list("gain", ["#9f391c", "#ffdfcd", "#f6f7f9", "#b4e7da", "#006659"])
    for ax, model, label in zip(axes, ["pe","m2"], ["vs. PE-MLP", "vs. M2"]):
        key = "gain_pct_vs_"+model
        values = [[float(lookup[r["group"], s][key]) for s in seeds]+[float(r[key])] for r in meshes]
        values.append([float(scores[s][key]) for s in seeds+["all"]])
        mat = np.array(values)
        norm = TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20)
        ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        for (i, j), val in np.ndenumerate(mat):
            ax.text(j, i, f"{val:+.1f}%" if abs(val)>=.05 else "≈0%",
                    va="center", ha="center", weight="bold" if i==12 or j==3 else "normal",
                    color="white" if abs(val)>16 else "#152b40", fontsize=10)
        ax.set_yticks(range(13), [r["name"] for r in meshes]+["All 12"])
        ax.set_xticks(range(4), seeds+["Pooled"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, colors="#344d64", pad=6)
        ax.set_title(label, pad=28, fontsize=12, weight="bold", color="#142f48")
        ax.axhline(11.5, color="#344d64", lw=1)
        ax.axvline(2.5, color="white", lw=2)
        ax.spines[:].set_visible(False)
    fig.text(.035, .05, "K = 32   /   4,261 parameters   /   PE-MLP uses refitted checkpoints for seed 4540.",
             color="#43566a", fontsize=10)
    fig.savefig(ROOT/"mae.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
