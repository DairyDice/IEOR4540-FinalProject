"""Summarize the original screening pair, the checks, and the full fixed M2 panel."""
from statistics import mean
import math

from phase1 import archived, save_csv
from m2_panel import OUTPUT, NEW, CHECK, arch, PROTOCOL

METRICS = ("mae","near_mae","off_mae","chamfer")
NAMES = {"thingi-34785":"Gear", "thingi-36069":"Tube", "thingi-39572":"Bracket",
         "thingi-39573":"Plate", "thingi-40443":"Clip", "thingi-45009":"Knob"}


def collect():
    records = []
    local = {r["mesh"]:r for r in arch.rows("reports/local_pe_panel/comparison.csv")}
    for group, meshes, folder in [("screen",arch.MESHES,arch.REPORT),
                                   ("check",CHECK,arch.REPORT/"gear_bench"),
                                   ("new",NEW,OUTPUT)]:
        holdout = arch.rows(folder/"holdout.csv")
        for m in meshes:
            ref, = [r for r in archived(m) if r["model"]=="pe" and int(r["seed"])==arch.SEED]
            pe, = [r for r in holdout if r["mesh"]==m and r["variant"]=="PE-MLP"]
            m2, = [r for r in holdout if r["mesh"]==m and r["variant"]=="M2"]
            assert int(m2["parameters"])==4188 and int(pe["parameters"])==4265
            assert ref["data_id"]==local[m]["data_id"]
            r = dict(mesh=m,name=NAMES.get(m,m.removeprefix("shapenet-").title()),
                     stage=group,seed=arch.SEED,k=32)
            frac = int(ref["near_count"])/8192
            for metric in METRICS:
                if metric!="off_mae":
                    assert float(pe[metric])==float(ref[metric])
                    m0 = float(local[m]["local_"+metric])
                else:
                    m0 = (r["m0_mae"]-frac*r["m0_near_mae"])/(1-frac)
                r["m0_"+metric] = m0
                r["pe_"+metric] = float(pe[metric])
                r["m2_"+metric] = float(m2[metric])
                r["change_pct_"+metric] = 100*(float(m2[metric])/float(pe[metric])-1)
            for prefix in ("m2","pe"):
                assert math.isclose(r[prefix+"_mae"],frac*r[prefix+"_near_mae"]+
                                    (1-frac)*r[prefix+"_off_mae"],rel_tol=1e-6)
            records.append(r)
    assert len(records)==12 and {r["mesh"] for r in records}==set(PROTOCOL["meshes"])
    return records


def summarize(records):
    for group,subset in [("all",records),("new", [r for r in records if r["stage"]=="new"]),
                         ("outside_screen",[r for r in records if r["stage"]!="screen"]),
                         ("Thingi10K",[r for r in records if r["mesh"].startswith("thingi")]),
                         ("ShapeNet",[r for r in records if r["mesh"].startswith("shapenet")])]:
        for metric in METRICS:
            avg = {k:mean(r[k+"_"+metric] for r in subset) for k in ("pe","m0","m2")}
            out = dict(group=group,n=len(subset),metric=metric,**avg)
            for base in ("pe","m0"):
                out["wins_vs_"+base] = sum(r["m2_"+metric]<r[base+"_"+metric] for r in subset)
                out["change_pct_vs_"+base] = 100*(avg["m2"]/avg[base]-1)
            yield out


def plot(records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1,4,figsize=(12.6,6.6),sharex=True,sharey=True)
    extent = max(abs(r["change_pct_"+k]) for k in METRICS for r in records)
    for ax,metric,title in zip(axes,METRICS,("Overall MAE","Near-surface MAE","Off-surface MAE","Chamfer")):
        ax.set_title(title,fontsize=11,weight="bold",pad=10)
        ax.axvline(0,color="#acbccc",lw=1)
        for i,r in enumerate(records):
            x = r["change_pct_"+metric]
            color = "#007562" if x<0 else "#b74b1c"
            ax.hlines(i,0,x,color=color,lw=2)
            ax.scatter(x,i,color=color,s=22,zorder=3)
            ax.annotate(f"{x:+.2f}%" if abs(x)<.1 else f"{x:+.1f}%",(x,i),xytext=(6 if x>=0 else -6,0),
                        textcoords="offset points",ha="right" if x<0 else "left",va="center",
                        color=color,fontsize=9)
        for j in (1.5,3.5):
            ax.axhline(j,color="#c4cdd7",ls="--",lw=1)
        ax.set_xlim(-extent*1.65,extent*1.65)
        ax.set_ylim(11.6,-.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.set_xticks([])
    axes[0].set_yticks(range(12),[r["name"] for r in records])
    fig.suptitle("M2 test error relative to PE-MLP",x=.035,ha="left",weight="bold",fontsize=16)
    fig.text(.035,.04,"Green = lower error     /     Orange = higher error     /     Groups: screening pair, first checks, eight new meshes     /     Seed 4540")
    fig.tight_layout(rect=(.02,.065,.99,.965))
    fig.savefig(OUTPUT/"comparison.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    panel = collect()
    save_csv(OUTPUT/"comparison.csv",panel)
    save_csv(OUTPUT/"summary.csv",list(summarize(panel)))
    plot(panel)
