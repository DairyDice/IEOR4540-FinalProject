"""Rebuild the four pilot contours in the preliminary report from the aggregated CSV."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
import trimesh
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdf.data import labels
from sdf.models import make_model, EfficientMoE


def main():
    with Path("reports/clip_pilot.csv").open() as f:
        rows = {r["model"]: r for r in csv.DictReader(f) if r["mesh"] == "thingi-40443" and int(r["k"]) in (0,32)}
    names = {"pe":"PE-MLP", "ordinary":"Ordinary MoE", "modulated":"Distance-modulated", "efficient":"FAVOR+ prototype"}
    grid = np.linspace(-1,1,49,dtype="f")
    xx, yy = np.meshgrid(grid,grid,indexing="ij")
    coords = np.stack([xx, yy, np.zeros_like(xx)],axis=-1).reshape(-1,3)
    fig, axes = plt.subplots(1,4,figsize=(8,2.45),layout="constrained")
    for ax,(kind,title) in zip(axes,names.items()):
        row = rows[kind]
        out = Path(row["artifact"])
        cache = Path("data/cache") / ("thingi-40443-study-"+row["data_id"][:12]+".npz")
        with np.load(cache) as d:
            ref = trimesh.Trimesh(d["vertices"],d["faces"],process=False)
            idx = np.load(out/"anchor_indices.npy")
            points, normals = torch.tensor(d["pool"][idx]), torch.tensor(d["normals"][idx])
            model = (EfficientMoE(points,normals,int(row["seed"]),contextual=False)
                     if kind=="efficient" and int(row["parameters"])==2977
                     else make_model(kind,points,normals,int(row["seed"])))
        model.load_state_dict(torch.load(out/"checkpoint.pt",map_location="cpu",weights_only=True)["best_weights"])
        model.eval()
        with torch.inference_mode():
            pred = model(torch.tensor(coords)).numpy().reshape(49,49)
        truth = labels(ref,coords).reshape(49,49)
        ax.contour(xx, yy, truth, [0], colors=["#161c26"], linewidths=1.5)
        ax.contour(xx, yy, pred, [0], colors=["#c54b26"], linewidths=1.35)
        ax.set(aspect="equal",xlim=(-.94,.94),ylim=(-.94,.94),title=title)
        ax.set_axis_off()
    fig.savefig("reports/clip_section.png",dpi=190,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
