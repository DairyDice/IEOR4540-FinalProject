"""Show matched holdout errors relative to the global PE-MLP."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

root = Path("reports/architecture")
with (root/"holdout.csv").open() as f:
    fits = {(r["mesh"],r["variant"]):r for r in csv.DictReader(f)}
fig,axes = plt.subplots(1,2,figsize=(11,4.9))
colors = LinearSegmentedColormap.from_list("delta",["#007361","#f7faf8","#c25320"])
for ax,mesh,title in zip(axes,["thingi-36069","shapenet-vessel"],["Tube","Vessel"]):
    fields = ["mae","near_mae","off_mae","chamfer"]
    ref = fits[mesh,"PE-MLP"]
    models = ["M0","M1","M2","M3","M4"]
    matrix = np.array([[100*(float(fits[mesh,v][k])/float(ref[k])-1) for k in fields] for v in models])
    norm = TwoSlopeNorm(0,-25,25)
    ax.imshow(matrix,cmap=colors,norm=norm,aspect="auto")
    for (i,j),value in np.ndenumerate(matrix):
        ax.text(j,i,f"{value:+.1f}%",ha="center",va="center",
                color="white" if abs(value)>18 else "#112337",weight="bold" if j==0 else "normal")
    ax.set_xticks(range(4),["Overall","Near","Off","Chamfer"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(5),[v+(" *" if fits[mesh,v]["selected"]=="True" else "") for v in models])
    ax.tick_params(length=0,pad=7)
    ax.set_title(title,weight="bold",pad=12)
    ax.spines[:].set_visible(False)
fig.suptitle("Test error relative to PE-MLP",x=.03,ha="left",weight="bold",fontsize=16)
fig.text(.03,.05,"Negative = lower error than PE-MLP     /     * Selected on validation     /     K = 32, FPS, seed 4540")
fig.tight_layout(rect=(.015,.09,.99,.97))
fig.savefig(root/"comparison.png",dpi=145)
