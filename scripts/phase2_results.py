"""Summarize a complete, verified 36-record paired sampling experiment."""
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2 import CFG, REPORT
from phase1 import save_csv

METHODS=CFG["methods"]
SEEDS=[CFG["historical_seed"],*CFG["new_seeds"]]
NAMES={"thingi-36069":"Tube","thingi-39573":"Servo plate","shapenet-chair":"Chair","shapenet-vessel":"Vessel"}
LABEL={"random":"Random","fps":"FPS","curvature":"Curvature FPS"}
METRICS=["mae","near_mae","chamfer","coverage_mean","coverage_max","best_val_mae","train_seconds"]


def load_results():
    data={}
    for mesh in CFG["meshes"]:
        with (REPORT/(mesh+".csv")).open() as f:
            for r in csv.DictReader(f):
                seed=int(r["seed"])
                key=(mesh,seed,r["sampling"])
                assert r["mesh"]==mesh and key not in data
                assert (r["origin"]=="V1 historical")== (seed==CFG["historical_seed"])
                assert r["data_id"]==CFG["meshes"][mesh]["data_id"]
                data[key]=r
    expected={(mesh,seed,method) for mesh in CFG["meshes"] for seed in SEEDS for method in METHODS}
    assert set(data)==expected and len({r["id"] for r in data.values()})==36
    return data


def summarize(data):
    summary=[];pairs=[];rankings=[]
    for mesh in CFG["meshes"]:
        for method in METHODS:
            rs=[data[mesh,s,method] for s in SEEDS]
            rec=dict(mesh=mesh,sampling=method,n=len(rs),reconstructed=sum(r["reconstructed"]=="True" for r in rs))
            for k in METRICS:
                values=[float(r[k]) for r in rs if r[k]!=""]
                rec[k+"_mean"]=mean(values) if values else None
                rec[k+"_sd"]=stdev(values) if len(values)>1 else None
            summary.append(rec)
        for seed in SEEDS:
            methods=sorted(METHODS,key=lambda m:float(data[mesh,seed,m]["mae"]))
            values=[float(data[mesh,seed,m]["mae"]) for m in methods]
            # Exact ties share their rank. Preserve full precision before formatting.
            rank={m:1+sum(v<val for v in values) for m,val in zip(methods,values)}
            rankings.append(dict(mesh=mesh,seed=seed,origin=data[mesh,seed,methods[0]]["origin"],
                                 **{m+"_rank":rank[m] for m in METHODS}))
            for comparator in ("fps","random"):
                cur=float(data[mesh,seed,"curvature"]["mae"])
                other=float(data[mesh,seed,comparator]["mae"])
                pairs.append(dict(mesh=mesh,seed=seed,origin=data[mesh,seed,"curvature"]["origin"],
                                  comparator=comparator,curvature_mae=cur,comparator_mae=other,
                                  delta_mae=cur-other,relative_percent=100*(cur-other)/other))
    aggregates=[]
    for mesh in CFG["meshes"]:
        for method in ("fps","random"):
            group=[r for r in pairs if r["mesh"]==mesh and r["comparator"]==method]
            d=[r["delta_mae"] for r in group]
            aggregates.append(dict(mesh=mesh,comparator=method,n=3,delta_mean=mean(d),delta_sd=stdev(d),
                                   improves=sum(v<0 for v in d),ties=sum(v==0 for v in d),worsens=sum(v>0 for v in d)))
    return summary,pairs,aggregates,rankings


def plot(data,pairs):
    fig,axes=plt.subplots(1,2,sharex=True,sharey=True,figsize=(9.3,4.2),layout="constrained")
    styles=[("o","white","#424242"),("s","#237a8e","#237a8e"),("^","#ab5425","#ab5425")]
    for ax,method in zip(axes,("fps","random")):
        ax.axvline(0,color="0.25",lw=1)
        for i,(marker,face,edge) in enumerate(styles):
            rs=[r for r in pairs if r["comparator"]==method and r["seed"]==SEEDS[i]]
            ax.scatter([r["delta_mae"] for r in rs],np.arange(len(rs))+(i-1)*.16,
                       marker=marker,facecolor=face,edgecolor=edge,s=54,zorder=3,
                       label=f"{SEEDS[i]} · "+("historical" if i==0 else "new"))
        ax.set_title("Curvature FPS minus "+LABEL[method])
        ax.set_xlabel("Paired difference in test SDF MAE")
        ax.grid(axis="y",alpha=.20)
    axes[0].set_yticks(range(4),[NAMES[m] for m in CFG["meshes"]]);axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("Negative values favor curvature-weighted FPS")
    fig.savefig(REPORT/"paired_differences.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(8.8,6.2),layout="constrained",sharex=True)
    for ax,mesh in zip(axes.flat,CFG["meshes"]):
        for i,(method,color) in enumerate(zip(METHODS,("#655a86","#28788a","#ad582a"))):
            values=[float(data[mesh,s,method]["mae"]) for s in SEEDS]
            ax.plot(np.arange(3),values,color=color,lw=1,alpha=.8,label=LABEL[method])
            ax.scatter([0],values[:1],s=45,facecolor="white",edgecolor=color,zorder=3)
            ax.scatter([1,2],values[1:],s=32,color=color,zorder=3)
        ax.set_title(NAMES[mesh]);ax.set_xticks(range(3),["4540 (V1)","4541","4542"]);ax.set_ylabel("Test SDF MAE")
        ax.grid(axis="y",alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(REPORT/"method_rankings.png",dpi=160);plt.close(fig)


def mdtable(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","|"+"|".join(["---"]*len(columns))+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def write_findings(data,summary,pairs,aggregates,rankings):
    def cell(v):return f"{v:+.5f}"
    p=lambda mesh,method:[r for r in pairs if r["mesh"]==mesh and r["comparator"]==method]
    tube=p("thingi-36069","fps")
    count=sum(r["delta_mae"]>0 for r in tube[1:])
    lines=["# Phase 2 findings · sampling robustness",
           "The comparison covers four selected objects, three placements and three seeds. Twelve measurements came from frozen V1 seed 4540; 24 new fits used seeds 4541 and 4542. Each used the original full distance-modulated MoE at K=32. The endpoint is overall MAE on the same 8,192 formal queries per mesh.",
           "## Paired differences in overall MAE",
           "Each cell subtracts the comparator MAE from curvature-weighted FPS MAE. Positive values indicate deterioration. Standard deviations are sample SDs across the three paired differences.",
           mdtable(["Mesh","Comparator","4540 · historical","4541 · new","4542 · new","Mean ± SD"],[
             [NAMES[a["mesh"]],LABEL[a["comparator"]],*[cell(r["delta_mae"]) for r in p(a["mesh"],a["comparator"])],
              f'{cell(a["delta_mean"])} ± {a["delta_sd"]:.5f}'] for a in aggregates]),
           "![Paired differences across seeds](paired_differences.png)",
           "## Tube · direction versus magnitude",
           f"The tube was chosen after its historical deterioration was observed. Relative to ordinary FPS, curvature weighting increased MAE at seed 4540 by {tube[0]['delta_mae']:.5f} ({tube[0]['relative_percent']:+.1f}%). Among the two new seeds, the deterioration direction recurred in {count}/2. For 4541 the difference was {cell(tube[1]['delta_mae'])} ({tube[1]['relative_percent']:+.1f}%), and for 4542 it was {cell(tube[2]['delta_mae'])} ({tube[2]['relative_percent']:+.1f}%). Percent differences use that seed's FPS MAE as denominator.",
           "At seed 4540, Phase 1 found 19/32 curvature-weighted anchors and 8/32 FPS anchors in the upper dispersion decile. Opposing normals occurred frequently in those neighborhoods, while the spatial correlation between coverage change and surface-error change was −0.066. Those measurements characterize the historical fit pair. The new seeds vary the entire placement-and-training pipeline, so their MAEs cannot identify a geometric cause. [Original diagnostic panels](../v2_phase1/tube_comparison.png)",
           "## Method levels and ordering",
           mdtable(["Mesh","Random MAE ± SD","FPS MAE ± SD","Curvature FPS MAE ± SD"],[
             [NAMES[mesh],*[f'{r["mae_mean"]:.5f} ± {r["mae_sd"]:.5f}' for r in summary if r["mesh"]==mesh]]
             for mesh in CFG["meshes"]]),
           mdtable(["Mesh","4540 · lowest to highest","4541","4542"],[
             [NAMES[mesh],*[" < ".join(" = ".join(LABEL[m] for m in METHODS if row[m+"_rank"]==rank)
                                      for rank in sorted({row[m+"_rank"] for m in METHODS}))
                           for row in rankings if row["mesh"]==mesh]] for mesh in CFG["meshes"]]),
           "Curvature FPS and ordinary FPS exchanged rank across seeds on every object. Relative to random sampling, curvature FPS had higher MAE on the tube in all three seeds and lower MAE on the vessel in all three. On the servo plate the absolute curvature–FPS difference stayed below 0.00015 in every seed, despite its sign changing. On the chair all three methods took first place once. The winner count and the practical size of a difference therefore convey different information.",
           "![Individual method MAEs by seed](method_rankings.png)",
           "## Verification and interpretation",
           f"All 24 new runs reached 10,000 steps and all 36 records passed checkpoint, validation-schedule and query checks. {sum(r['reconstructed']=='True' for r in data.values())}/36 had a reconstructed zero surface. New fits accumulated {sum(float(r['train_seconds']) for r in data.values() if r['origin']=='Phase 2 new')/60:.2f} training-loop minutes. Training runtime includes optimizer updates, checkpointing and validation within the measured training loop; preprocessing and reconstruction are separate recorded stages.",
           "Per-mesh data identities, original study caches, fixed holdout seed 120315, and holdout byte hashes were checked. Validation MAE, overall and near-surface holdout MAE were reproduced from the best weights. Chamfer was independently recomputed from exported surfaces with the V1 streams 4551 and 4552. Anchor indices were regenerated. Within each seed and mesh the reconstructed trainable initialization and saved final minibatch RNG state matched across all three placements; both FPS variants had the same first anchor.",
           "The historical outcome informed the tube choice. The other objects provide geometric contrast and existing study roles. Three seeds and four selected objects support descriptive comparisons within this set. Changes across seeds include placement, optimization initialization and minibatch order.",
           "The [individual records](matched_results.csv) retain checkpoint paths, provenance, runtime, metrics, coverage and reconstruction status. The [per-method means and sample SDs](method_summary.csv), [individual paired contrasts](paired_differences.csv), [paired summaries](paired_summary.csv), and [within-seed ranks](rankings.csv) use unrounded measurements. The [protocol](Protocol.md) and [reproduction guide](../../REPRODUCIBILITY.md) give the frozen settings and reproduction commands."]
    (REPORT/"Findings.md").write_text("\n\n".join(lines)+"\n")


if __name__=="__main__":
    ds=load_results()
    summary,pairs,aggregates,rankings=summarize(ds)
    save_csv(REPORT/"matched_results.csv",list(ds.values()))
    for filename,rows in [("method_summary",summary),("paired_differences",pairs),("paired_summary",aggregates),("rankings",rankings)]:
        save_csv(REPORT/(filename+".csv"),rows)
    plot(ds,pairs)
    write_findings(ds,summary,pairs,aggregates,rankings)
