"""Phase 3: compare original Local PE with archived matched K sweeps."""
import argparse
from pathlib import Path

import numpy as np
import torch

from local_pe_panel import METRICS, PROTOCOL, digest, rows
from phase1 import CPU, archived, cache_path, read, save_csv
from phase2 import CFG, verify
from sdf.data import anchors
from sdf.manifest import experiment
from sdf.train import train

REPORT = Path("reports/local_pe_k")
RUNS = Path("runs/local_pe_k")
MESHES = PROTOCOL["sweep_meshes"]
KS = PROTOCOL["budgets"]
SEED = PROTOCOL["seed"]
PINS = {
    "shapenet-chair": CFG["meshes"]["shapenet-chair"],
    "thingi-40443": dict(
        study_sha256="8795f875be692c4a543c4a4fc64615d9f23acda78d3ef5d47be04eaa22685f6b",
        holdout_sha256="85cadec92705102a46b8a8b2f24514fef5c8f144cc5e770a7a5793431b43d6c2"),
}


def load_inputs(mesh, identity):
    study = cache_path(mesh,identity)
    holdout = study.parent / f"holdout-v1-{identity}-120315.npz"
    assert digest(study) == PINS[mesh]["study_sha256"]
    assert digest(holdout) == PINS[mesh]["holdout_sha256"]
    with np.load(study) as f:
        data = dict(f)
    with np.load(holdout) as f:
        x, y = f["x"], f["y"]
    assert str(data["identity"]) == identity and x.shape == (8192,3) and y.shape == (8192,)
    return study, (data,x,y)


def collect(mesh, run):
    refs = {r["id"]:r for r in archived(mesh)}
    identity = refs[experiment(mesh,"pe",0,"none",SEED)["id"]]["data_id"]
    study, inputs = load_inputs(mesh,identity)
    data, _, y = inputs
    order = anchors(data["pool"],data["normals"],max(KS),"fps",SEED)
    table, fresh = [], []

    def add(model,k,record,origin):
        sampling = "fps" if k else "none"
        assert record["id"] == experiment(mesh,model,k,sampling,SEED)["id"]
        assert record["data_id"] == identity
        if "near_count" in record:
            assert int(record["near_count"]) == int((np.abs(y)<=.03).sum())
        table.append(dict(mesh=mesh,model=model,k=k,seed=SEED,sampling=sampling,
                          parameters=int(record["parameters"]),origin=origin,
                          **{m:float(record[m]) for m in METRICS},
                          artifact=record["artifact"],data_id=identity))

    add("pe",0,refs[experiment(mesh,"pe",0,"none",SEED)["id"]],"V1")
    for k in KS:
        for model in ("modulated","efficient"):
            ref = refs[experiment(mesh,model,k,"fps",SEED)["id"]]
            add(model,k,ref,"V1")
        spec = experiment(mesh,"modulated_pe",k,"fps",SEED)
        if k == 32:
            old, = [r for r in rows("reports/v2_phase1/new_fits.csv") if r["id"] == spec["id"]]
            add("modulated_pe",k,old,"V2 Phase 1")
            continue
        if run:
            out = train(spec,CFG["profile"],CFG["settings"],CPU,study_cache=study,runs_dir=RUNS)
        else:
            out, = [f.parent for f in (RUNS/CFG["profile"]).glob(spec["id"]+"_*/metrics.json")]
        result = verify(spec,out,inputs,False,holdout_sha256=PINS[mesh]["holdout_sha256"])
        result.update(origin="Local PE K sweep",study_sha256=PINS[mesh]["study_sha256"])
        np.testing.assert_array_equal(np.load(out/"anchor_indices.npy"),order[:k])
        for field in ("coverage_mean","coverage_max"):
            np.testing.assert_allclose(result[field],float(ref[field]),atol=1e-8)
        metrics = read(out/"metrics.json")
        assert metrics["parameters"] == 4188+16*(k-32)
        add("modulated_pe",k,dict(metrics,artifact=str(out),data_id=identity),"Phase 3")
        fresh.append(result)
        print("Verified",spec["id"],flush=True)
    return table, fresh


def index(table):
    result = {(r["mesh"],r["model"],int(r["k"])):r for r in table}
    assert len(table) == len(result) == 26
    return result


def compare(table):
    by = index(table)
    for mesh in MESHES:
        for k in KS:
            local = by[mesh,"modulated_pe",k]
            row = dict(mesh=mesh,k=k)
            for label,model,budget in [("original","modulated",k),("favor","efficient",k),
                                       ("pe","pe",0),("original128","modulated",128)]:
                for metric in METRICS:
                    ref = float(by[mesh,model,budget][metric])
                    row[f"{metric}_reduction_pct_vs_{label}"] = 100*(1-float(local[metric])/ref)
            yield row


def plot(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    by = index(table)
    fig, axes = plt.subplots(2,3,figsize=(12,6.8),sharex=True,sharey="col")
    styles = [("modulated","Original MoE","#44648a","o"),
              ("modulated_pe","Local PE-MoE","#008367","D"),
              ("efficient","FAVOR+","#965da4","s")]
    for i, mesh in enumerate(MESHES):
        for j, metric in enumerate(METRICS):
            ax = axes[i,j]
            for model,label,color,marker in styles:
                values = [float(by[mesh,model,k][metric]) for k in KS]
                ax.plot(range(len(KS)),values,color=color,label=label,marker=marker,
                        lw=2.4 if model=="modulated_pe" else 1.6,ms=5)
            ax.axhline(float(by[mesh,"pe",0][metric]),color="#bd5809",lw=1.7,ls="--",label="PE-MLP")
            ax.set_xticks(range(len(KS)),labels=KS)
            ax.set_xlim(-.17,len(KS)-.83)
            ax.set_ylim(0,1.12*max(float(r[metric]) for r in table))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y",color="#e0e6ea")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5)
            if i == 0:
                ax.set_title(("Overall MAE","Near-surface MAE","Chamfer distance")[j],pad=10)
            if j == 0:
                ax.set_ylabel({"thingi-40443":"Clip","shapenet-chair":"Chair"}[mesh],
                              weight="bold",fontsize=12)
    fig.suptitle("Test error by expert count",x=.025,y=.985,ha="left",fontsize=16,weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",frameon=False,ncol=4)
    fig.text(.03,.025,"K = number of experts   /   FPS, seed 4540   /   Lower is better   /   PE-MLP has no experts")
    fig.tight_layout(rect=(0,.055,1,.93))
    fig.savefig(REPORT/"errors.png",dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","verify","summarize"])
    args = parser.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    if args.action == "summarize":
        table = rows(REPORT/"fits.csv")
    else:
        torch.set_num_threads(4)
        table, fresh = [], []
        for mesh in MESHES:
            items, new = collect(mesh,args.action=="run")
            table.extend(items)
            fresh.extend(new)
        assert len(fresh)==6 and len({r["final_rng_sha256"] for r in fresh})==1
        index(table)
        save_csv(REPORT/"verified.csv",fresh)
        save_csv(REPORT/"fits.csv",table)
    save_csv(REPORT/"comparison.csv",list(compare(table)))
    plot(table)


if __name__=="__main__":
    main()
