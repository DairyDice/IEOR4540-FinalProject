"""Aggregate matched CPU timings from CSVs without timing again."""
import csv
from pathlib import Path
from statistics import mean, median
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("reports/m2_cost")


def rows(name):
    with (ROOT/name).open(newline="") as f:
        return list(csv.DictReader(f))


def write(name,data):
    with (ROOT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def aggregate():
    times = {}
    for r in rows("blocks.csv"):
        key = (r["mesh"],int(r["seed"]),int(r["k"]),int(r["queries"]))
        t = times.setdefault(key,{"pe":{},"M2":{}})
        assert float(r["ms"])>0 and int(r["block"]) not in t[r["model"]]
        t[r["model"]][int(r["block"])] = float(r["ms"])
    assert len(times)==42*3
    paired = []
    for (mesh,seed,k,n),t in sorted(times.items()):
        assert set(t["pe"])==set(t["M2"])==set(range(11))
        pe,m2 = (median(t[model].values()) for model in ("pe","M2"))
        paired.append(dict(mesh=mesh,seed=seed,k=k,queries=n,pe_ms=pe,m2_ms=m2,
                           ratio=m2/pe,extra_ms=m2-pe))
    return paired


def summarize(paired):
    groups = {"main":[r for r in paired if r["k"]==32],
              "original_pairs":[r for r in paired if r["k"]==32 and r["seed"]!=4540]}
    for k in (16,32,64,128):
        groups[f"sweep_{k}"] = [r for r in paired if r["k"]==k and r["seed"]==4540 and
                                r["mesh"] in ("thingi-40443","shapenet-chair")]
    result = []
    for label,group in groups.items():
        for n in (1,128,8192):
            subset = [r for r in group if r["queries"]==n]
            pe,m2 = (median(r[m] for r in subset) for m in ("pe_ms","m2_ms"))
            lo,mid,hi = np.quantile([r["ratio"] for r in subset],[.25,.5,.75])
            result.append(dict(group=label,pairs=len(subset),queries=n,pe_ms=pe,m2_ms=m2,
                         pe_qps=1000*n/pe,m2_qps=1000*n/m2,ratio=mid,p25=lo,p75=hi,
                         extra_ms=median(r["extra_ms"] for r in subset)))
    return result


def costs():
    models = rows("models.csv")
    assert len(models)==84
    fields = ("parameters","buffer_bytes","model_bytes","dense_macs","attention_macs",
              "tangent_macs","mix_macs","dot_macs")
    data = {}
    for row in models:
        k = int(row["k"]) if row["model"]=="M2" else 0
        val = dict(model=row["model"],k=k,**{name:int(row[name]) for name in fields})
        assert val==data.setdefault(k,val)
        assert val["dot_macs"]==(912+2642*k if k else 4160)
        assert val["parameters"]==(3676+16*k if k else 4265)
    scores = []
    for name,seeds in [("timed",[4540,4541,4542]),("original_pairs",[4541,4542]),("rerun",[4540])]:
        subset = [r for r in models if int(r["k"])==32 and int(r["seed"]) in seeds]
        pe,m2 = (mean(float(r["mae"]) for r in subset if r["model"]==v) for v in ("pe","M2"))
        scores.append(dict(group=name,pairs=len(subset)//2,pe_mae=pe,m2_mae=m2,gain_pct=100*(1-m2/pe)))
    write("accuracy_check.csv",scores)
    return [data[k] for k in sorted(data)]


def plot(summary):
    fig,axes = plt.subplots(1,2,figsize=(11,4.9))
    ax = axes[0]
    data = [r for r in summary if r["group"]=="main"]
    for i,r in enumerate(data):
        ax.barh(i,r["ratio"],height=.47,color="#126f71")
        ax.plot([r["p25"],r["p75"]],[i,i],lw=2,color="#192c44",marker="|",ms=10)
        ax.text(r["p75"]+.3,i,f"{r['ratio']:.2f}×",va="center",weight="bold")
    ax.set_yticks(range(3),["1 point","128 points","8,192 points"])
    ax.invert_yaxis()
    ax.axvline(1,color="#b7510a",ls="--")
    ax.set_xlim(0,1.3*max(r["p75"] for r in data))
    ax.set_title("K = 32    /    M2 time ÷ PE-MLP time",pad=16,fontsize=12)
    ax.set_xlabel("Median paired ratio and interquartile range")
    ax = axes[1]
    krows = [r for r in summary if r["group"].startswith("sweep") and r["queries"]==128]
    for key,color,label in [("m2_ms","#126f71","M2"),("pe_ms","#b7510a","PE-MLP")]:
        vals = [r[key] for r in krows]
        ax.plot(range(4),vals,color=color,marker="o",label=label)
        for i,v in enumerate(vals):
            ax.annotate(f"{v:.2f}",(i,v),xytext=(0,10 if key=="m2_ms" else -16),textcoords="offset points",ha="center",color=color)
    ax.set_title("Clip and Chair    /    128-point latency (ms)",pad=16,fontsize=12)
    ax.set_xticks(range(4),[16,32,64,128])
    ax.set_xlim(-.25,3.25)
    ax.set_ylim(0,max(r["m2_ms"] for r in krows)*1.25)
    ax.set_xlabel("Number of experts (K)",labelpad=8)
    ax.tick_params(axis="x",pad=20)
    ax.legend(loc="upper left",frameon=False)
    for a in axes:
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
        a.set_axisbelow(True)
    fig.suptitle("CPU inference cost",x=.03,ha="left",weight="bold",fontsize=16)
    fig.text(.03,.025,"FP32   /   4 CPU threads   /   Left: 36 pairs, 12 meshes   /   Right: seed 4540, two meshes   /   8,192 points in chunks of 256")
    fig.tight_layout(rect=(.01,.08,.99,.95))
    fig.savefig(ROOT/"cost.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    paired = aggregate()
    summary = summarize(paired)
    write("paired.csv",paired)
    write("summary.csv",summary)
    write("costs.csv",costs())
    plot(summary)
