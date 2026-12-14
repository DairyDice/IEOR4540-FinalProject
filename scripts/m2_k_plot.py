"""Plot primary accuracy and the gap to the fixed baseline."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

root = Path("reports/m2_k")
with (root/"comparison.csv").open() as file:
    records = list(csv.DictReader(file))
fig,axes = plt.subplots(1,2,figsize=(11.6,5.5),sharey=True)
x = np.arange(4)
for ax,name in zip(axes,["Clip","Chair"]):
    rows = sorted((r for r in records if r["name"]==name),key=lambda r:int(r["k"]))
    assert [int(r["k"]) for r in rows]==[16,32,64,128]
    err = np.array([float(r["m2_mae"]) for r in rows])
    baseline, = set(float(r["pe_mae"]) for r in rows)
    ax.set_title(name,fontsize=13,weight="bold",pad=9)
    ax.axhline(baseline,color="#9a4f13",ls="--",lw=1.8,label="PE-MLP")
    ax.plot(x,err,"o-",color="#006e6b",lw=2.4,ms=7,label="M2")
    for i,r in enumerate(rows):
        pct = float(r["mae_gain_pct"])
        ax.annotate(f"{pct:+.2f}%",(i,err[i]),xytext=(0,-19 if pct>=0 else 10),
                    textcoords="offset points",ha="center",fontsize=10,
                    color="#005c55" if pct>=0 else "#a84414",weight="bold")
    ax.set_xticks(x,labels=[f"{r['k']}\n{int(r['parameters']):,}" for r in rows])
    ax.set_xlim(-.38,3.38)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.tick_params(length=0,pad=7)
    ax.grid(axis="y",color="#e3e8ed")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
axes[0].margins(y=.23)
axes[0].set_ylabel("Overall test MAE   /   lower is better",labelpad=8)
fig.suptitle("M2 test error by expert count",x=.03,ha="left",fontsize=17,weight="bold")
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc="upper right")
fig.text(.03,.87,"Labels show MAE reduction relative to PE-MLP. Positive values favor M2.",fontsize=11)
fig.text(.03,.035,"Top row of ticks = experts (K)     /     Bottom row = M2 parameters     /     PE-MLP has 4,265 parameters     /     Seed 4540",fontsize=10)
fig.tight_layout(rect=(.015,.075,.99,.86))
fig.savefig(root/"accuracy.png",dpi=150)
