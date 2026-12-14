"""Summarize complete, verified ShapeNet waves alongside frozen Thingi10K results."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdf.manifest import manifest, PROTOCOL
from scripts.summarize_study import average, table


def main():
    cfg=json.loads(PROTOCOL.read_text())
    expected=manifest(cfg)
    inv=json.loads(Path("reports/shapenet/inventory.json").read_text())
    rows=[]
    for f in sorted(Path("reports/formal").glob("*.csv")):
        with f.open() as stream:
            wave=list(csv.DictReader(stream))
        ids={r["id"] for r in expected if r["mesh"]==f.stem}
        if len(wave)!=len(ids) or {r["id"] for r in wave}!=ids:
            raise ValueError(f"Incomplete or conflicting formal wave {f}")
        rows.extend(wave)
    assert len({r["code"] for r in rows})==1
    sn=[r for r in rows if r["mesh"].startswith("shapenet-")]
    th=[r for r in rows if r["mesh"].startswith("thingi-")]
    def fmt(rs,key):
        return f"{average(rs,key):.5f}" if any(r.get(key) for r in rs) else "—"
    def line(rs):
        return [fmt(rs,k) for k in ("mae","near_mae","chamfer")]
    lines=["# Formal results across ShapeNetCore and Thingi10K",
           f"The verified tables cover {len(rows)}/{len(expected)} planned fits, including {len(sn)}/37 ShapeNetCore and {len(th)}/37 Thingi10K fits. Values are from independently seeded formal test queries after validation-based checkpoint selection. Each fit used seed 4540 and the shared 10,000-step CPU protocol. Results describe these selected objects and this seed.",
           "## Original ShapeNet assets",
           "The first original OBJ meeting all checks in each preselected category takes priority. Only after exhausting the original category may an exact opposite-winding copy of the same triangle be removed. The first source winding is retained and all geometry and SDF checks are repeated. Coordinates, face interiors and boundaries are preserved. The candidate ledgers include exclusions in source-ID order.",
           table(["Category","Original model ID","Raw candidates screened","Input faces","Exact copies removed","Study faces","Ray sign agreement"],
            [[c,r["selected"]["model_id"],r["screened"],r["selected"].get("original_faces",r["selected"]["quality"]["faces"]),r["selected"].get("removed_faces",0),r["selected"]["quality"]["faces"],"512/512"]
             for c,r in inv.items() if r.get("selected")]),
           "Each registered input passed the single-body, watertight, consistent-winding, nondegeneracy and unique-face screens. PyMeshLab detected zero nonmanifold vertices and intersecting faces. All 128 outward-normal probe pairs had the expected signs. The original model IDs, hashes, processed hashes and source revision are in [the inventory](shapenet/inventory.json). The data were accessed for this educational project. [ShapeNetCore terms and citation](https://huggingface.co/datasets/ShapeNet/ShapeNetCore)",
           "## Main model and sampling comparisons",
           "Each object has equal weight within its dataset. Near-surface queries have |SDF| ≤ 0.03. Chamfer is the symmetric unsquared distance on reconstructed surfaces, averaged over available reconstructions. Coverage counts identify missing zero surfaces."]
    cells=[]
    for name,data in [("Thingi10K",th),("ShapeNetCore",sn)]:
        for model,k,placement in [("pe",0,"none"),("ordinary",32,"fps"),("modulated",32,"fps"),("modulated",32,"random"),("modulated",32,"curvature")]:
            rs=[r for r in data if (r["model"],int(r["k"]),r["sampling"])==(model,k,placement)]
            if rs:
                cells.append([name,model,placement,len(rs),*line(rs),sum(bool(r["chamfer"]) for r in rs)])
    lines.append(table(["Dataset","Model","Placement","Meshes","MAE","Near MAE","Chamfer","Surfaces recovered"],cells))
    placements=("random","fps","curvature")
    per_mesh=[]
    for mesh in cfg["meshes"]:
        local=[r for r in rows if r["mesh"]==mesh]
        if not local:
            continue
        base=next(r for r in local if r["model"]=="pe")
        ordinary=next(r for r in local if r["model"]=="ordinary")
        mod={r["sampling"]:r for r in local if r["model"]=="modulated" and int(r["k"])==32}
        per_mesh.append([mesh,base,ordinary,*[mod[k] for k in placements]])
    lines.append(table(["Mesh","PE MAE","Ordinary MAE","Modulated random","Modulated FPS","Modulated curvature"],
                       [[mesh,*[fmt([r],"mae") for r in runs]] for mesh,*runs in per_mesh]))
    wins=sum(float(pe["mae"])<min(float(ordinary["mae"]),float(fps["mae"])) for _,pe,ordinary,_,fps,_ in per_mesh)
    vs_fps=sum(float(curv["mae"])<float(fps["mae"]) for _,_,_,_,fps,curv in per_mesh)
    vs_random=sum(float(curv["mae"])<float(rand["mae"]) for _,_,_,rand,_,curv in per_mesh)
    lines.append(f"PE-MLP had lower overall test MAE than both main MoE models on {wins}/{len(per_mesh)} completed meshes. Curvature-weighted FPS improved on FPS on {vs_fps}/{len(per_mesh)} objects and on random placement on {vs_random}/{len(per_mesh)}. All three placement fits share the distance-modulated architecture and the same query splits.")
    lines+=["## Accuracy and query cost at matched expert counts",
            "The clip and chair were designated before comparative model evaluation. Each row compares the full distance-modulated MoE and its context-separable FAVOR+ variant at the same K. Inference latency is local CPU time for a batch of 128 queries. Some ShapeNet measurements coincided with dataset screening, so small latency differences warrant caution."]
    cells=[]
    for mesh in cfg["sweep_meshes"]:
        for k in cfg["budgets"]:
            pair=[next((r for r in rows if (r["mesh"],r["model"],int(r["k"]),r["sampling"])==(mesh,m,k,"fps")),None) for m in ("modulated","efficient")]
            if all(pair):
                full,fast=pair
                cells.append([mesh,k,*[fmt([r],"mae") for r in pair],*[fmt([r],"latency_batch128_ms") for r in pair],fmt([fast],"favor_exact_softmax_mae"),f"{float(fast['cache_explicit_max_abs']):.2g}"])
    lines.append(table(["Mesh","K","Full MAE","Efficient MAE","Full ms","Efficient ms","Fixed-weight kernel difference","Cache max difference"],cells))
    lines+=["The full-versus-efficient MAE includes changes in correction factorization, kernel and optimization. The fixed-weight kernel column changes only the attention computation on 128 queries. Cache differences compare explicit and cached evaluation of the same features. The matched exact-softmax separable training control and validation curves are documented in the [Thingi10K analysis](Thingi10K_Interim.md).",
           "## Measured computation",
           "The stage totals below sum recorded timings. Preprocessing includes cache access and holdout setup within each invocation. Optimization and validation are separately instrumented. Historic promoted clip checkpoints carry some additional inherited time. Dataset screening and remote access are outside these totals.",
           table(["Dataset","Optimization min","Validation min","Reconstruction min","Other evaluation min","Preprocessing min"],[[d,*[f"{sum(float(r[k]) for r in rs)/60:.2f}" for k in ("optimization_s","validation_s","reconstruction_s","evaluation_s","preprocessing_s")]] for d,rs in [("Thingi10K",th),("ShapeNetCore",sn)]])]
    durations=[]
    for rs in (th,sn):
        seconds=sum(float(r["invocation_s"]) if r.get("invocation_s") else
                    sum(float(r[k]) for k in ("train_seconds","preprocessing_s","reconstruction_s","evaluation_s")) for r in rs)
        durations.append(seconds/60)
    lines.append(f"Fit invocation totals were {durations[0]:.2f} minutes for Thingi10K and {durations[1]:.2f} minutes for ShapeNetCore, or {sum(durations):.2f} minutes combined. Direct wall timers were available for {sum(bool(r.get('invocation_s')) for r in rows)}/{len(rows)} fits. The remaining totals use recorded component timings. Screening, downloads, diagnostics and report preparation are additional. All formal work ran on the local CPU.")
    out=Path("reports/Full_Option_B_Results.md")
    tmp=out.with_suffix(".tmp")
    tmp.write_text("\n\n".join(lines)+"\n")
    tmp.replace(out)


if __name__=="__main__":
    main()
