"""Plot per-mesh relative MAE reductions. Run from the project root."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

report = Path("reports/m2_seeds")
with (report/"by_mesh.csv").open() as f:
    rows = sorted(csv.DictReader(f),key=lambda r:(r["mesh"].split("-")[0],-float(r["gain_pct"])))
with (report/"summary.csv").open() as f:
    overall = {r["seeds"]:float(r["gain_pct"]) for r in csv.DictReader(f)
               if r["group"]=="all" and r["metric"]=="mae"}
fig,ax = plt.subplots(figsize=(10,7.4))
y = np.arange(len(rows))
for j in range(0,len(rows),2):
    ax.axhspan(j-.5,j+.5,color="#f4f7fa",zorder=-2)
ax.axvline(0,color="#566579",lw=1.2)
ax.axhline(5.5,color="#9cabb7",ls="--",lw=1)
for i,row in enumerate(rows):
    v = [float(row[f"gain_{s}"]) for s in range(4540,4543)]
    ax.hlines(i,min(v),max(v),color="#acb8c4",lw=1.2)
for seed,marker,color,offset in [(4540,"o","#64748b",-.15),(4541,"s","#007d6b",0),(4542,"D","#b95214",.15)]:
    ax.scatter([float(r[f"gain_{seed}"]) for r in rows],y+offset,
               color=color,label=str(seed),marker=marker,s=35,zorder=3)
for i,r in enumerate(rows):
    ax.text(1.025,i,f"{float(r['gain_pct']):+.2f}%",va="center",ha="left",transform=ax.get_yaxis_transform())
    ax.text(1.19,i,r["wins"]+"/3",va="center",ha="center",transform=ax.get_yaxis_transform())
for x,head in [(1.07,"Pooled"),(1.19,"Wins")]:
    ax.text(x,1.015,head,ha="center",transform=ax.transAxes,weight="bold")
ax.set_yticks(y,[r["name"] for r in rows])
ax.set_ylim(11.55,-.55)
ax.set_xlabel("Overall test MAE reduction relative to PE-MLP (%)     /     Positive favors M2",labelpad=9)
ax.tick_params(length=0,pad=7)
ax.spines[:].set_visible(False)
fig.subplots_adjust(left=.13,right=.81,bottom=.12,top=.815)
fig.suptitle("Does M2 retain its advantage across seeds?",x=.035,ha="left",weight="bold",fontsize=17)
fig.text(.035,.9,"12-mesh reduction   "+"     ".join(f"{s}   {overall[s]:+.2f}%" for s in ("4540","4541","4542","pooled")))
ax.legend(loc="lower left",bbox_to_anchor=(0,1.0),ncol=3,frameon=False)
fig.text(.035,.025,"Upper six: ShapeNet     /     Lower six: Thingi10K     /     Pooled gains use the ratio of mean errors.")
fig.savefig(report/"stability.png",dpi=160)
