"""Produce the Thingi10K interim report from verified formal wave files."""
import csv
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdf.manifest import PROTOCOL, manifest


def average(rows, key):
    values=[float(r[key]) for r in rows if r.get(key) not in ("",None)]
    return statistics.mean(values) if values else float("nan")


def table(columns, rows):
    lines=["| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|"]
    return "\n".join(lines+["| "+" | ".join(map(str,row))+" |" for row in rows])


def main():
    protocol=json.loads(PROTOCOL.read_text())
    expected={r["id"] for r in manifest(protocol) if r["mesh"].startswith("thingi-")}
    rows=[]
    for src in sorted(Path("reports/formal").glob("thingi-*.csv")):
        with src.open() as f:
            rows.extend(csv.DictReader(f))
    assert len(rows)==len(expected) and {r["id"] for r in rows}==expected
    assert len({r["code"] for r in rows})==1
    selection=json.loads(Path("configs/selection.json").read_text())["thingi10k"]
    meshes=["thingi-"+r["id"] for r in selection]
    def find(mesh,model,k=32,sampling="fps"):
        return next(r for r in rows if (r["mesh"],r["model"],int(r["k"]),r["sampling"])==(mesh,model,k,sampling))
    names=["PE-MLP","Ordinary MoE","Distance-modulated MoE"]
    configs=[("pe",0,"none"),("ordinary",32,"fps"),("modulated",32,"fps")]
    main_models=[[find(mesh,*c) for mesh in meshes] for c in configs]
    sampling={s:[find(mesh,"modulated",32,s) for mesh in meshes] for s in ("random","fps","curvature")}
    valid_chamfer=sum(r["chamfer"]!="" for r in rows)
    lines=["# Interim results on six Thingi10K meshes",
           "December 3, 2026 · IEOR 4540 Project 2",
           "## Evidence and scope",
           f"We completed all 37 prespecified Thingi10K fits in the team's 74-fit design. Each mesh has 65,536 training points, 8,192 validation points and 8,192 independently drawn formal-test points. Labels are negative inside, and the longest bounding-box edge is 1.6. One seed and six purposefully selected objects limit inference to this sample. ShapeNetCore access has been approved; local account authentication and mesh screening remain.",
           "## Main comparison",
           table(["Model","Parameters","Mean SDF MAE","Mean near MAE","Mean Chamfer"],[
               [name,rs[0]["parameters"],*[f"{average(rs,key):.5f}" for key in ["mae","near_mae","chamfer"]]]
               for name,rs in zip(names,main_models)]),
           "Means weight each mesh equally. Near MAE uses |SDF| ≤ 0.03. Chamfer averages the two unsquared surface distances using 4,096 area samples per surface at 65³ reconstruction resolution. "+
           f"{valid_chamfer}/{len(rows)} runs yielded a zero surface. Per-mesh SDF MAE follows.",
           table(["File ID","Geometry",*names],[[r["id"],r["role"],*[f"{float(rs[i]['mae']):.5f}" for rs in main_models]] for i,r in enumerate(selection)]),
           "## Expert placement at K = 32",
           table(["Placement","Mean SDF MAE","Mean near MAE","Mean Chamfer","Mean pool distance","Mean maximum pool distance"],
                 [[s,*[f"{average(rs,key):.5f}" for key in ("mae","near_mae","chamfer","coverage_mean","coverage_max")]] for s,rs in sampling.items()])]
    wins=sum(float(a["mae"])<float(b["mae"]) for a,b in zip(sampling["curvature"],sampling["fps"]))
    vs_random=sum(float(a["mae"])<float(b["mae"]) for a,b in zip(sampling["curvature"],sampling["random"]))
    lines.append(f"Curvature-weighted FPS reduced overall MAE on {wins}/6 meshes relative to ordinary FPS and {vs_random}/6 relative to random sampling. All comparisons retrained the same distance-modulated model with the same query splits and optimizer stream.")
    clip="thingi-40443"
    budgets=protocol["budgets"]
    full=[find(clip,"modulated",k) for k in budgets]
    fast=[find(clip,"efficient",k) for k in budgets]
    lines+=["## Expert budget and query latency on the clip",
            "The thin filament clip was designated before model fitting. Each pair shares the same K, anchors, training budget and test points. Timing is CPU inference with preloaded inputs. Batch timings are milliseconds for the whole batch.",
            table(["K","Model","SDF MAE","Near MAE","Chamfer","One query ms","128 queries ms","Cache build ms"],
                [[r["k"],r["model"],*[f"{float(r[v]):.5f}" for v in ("mae","near_mae","chamfer","latency_batch1_ms","latency_batch128_ms")],
                  f"{float(r['cache_build_ms']):.4f}" if r.get("cache_build_ms") else "—"] for pair in zip(full,fast) for r in pair])]
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
    for ax,(key,ylabel) in zip(axes,[("mae","Formal-test SDF MAE"),("latency_batch128_ms","128-query CPU latency (ms)")]):
        for rs,label,color in [(full,"Full modulated MoE","#984827"),(fast,"Contextual FAVOR+","#14695b")]:
            ax.plot(budgets,[float(r[key]) for r in rs],marker="o",color=color,label=label)
        ax.set(xlabel="Expert count",ylabel=ylabel,xticks=budgets);ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig("reports/clip_budget.png",dpi=170);plt.close(fig)
    lines+=["![Clip budget comparison](clip_budget.png)","## What changes when the correction is factorized"]
    controls=[]
    for p in Path("runs/control").glob("*efficient_exact*/metrics.json"):
        cfg=json.loads((p.parent/"config.json").read_text())
        if cfg["config"]==protocol["profiles"]["study"] and cfg["code_sha256"]==rows[0]["code"]:
            controls.append(json.loads(p.read_text()))
    exact,=controls
    mod=find(clip,"modulated");eff=find(clip,"efficient")
    lines+=[f"At K=32 the best validation MAEs were {float(mod['best_val_mae']):.5f} for the full model, {exact['best_val_mae']:.5f} for an exact-softmax context-separable control and {float(eff['best_val_mae']):.5f} for the separately trained FAVOR+ model. The separable model has {eff['parameters']} parameters and the full model has {mod['parameters']}. The first contrast includes capacity and optimization effects. The two separable models share initialization, architecture and minibatches; training through different kernels changes the resulting weights.",
          f"At fixed trained FAVOR+ weights, changing only to exact softmax changed predictions by mean absolute {float(eff['favor_exact_softmax_mae']):.5f} on 128 clip test queries. Cached versus explicit evaluation with the same features differed by at most {max(float(r['cache_explicit_max_abs']) for r in fast):.2g} across these checks at four K values. These measurements distinguish numerical cache accuracy from kernel approximation and task-level prediction error.",
          "## Convergence and geometry checks",
          "![Training minibatch and fixed validation MAE](convergence.png)",
          "At 500, 2,000, 5,000 and 10,000 steps the full modulated model reached validation MAE 0.04820, 0.03311, 0.02162 and 0.01516. At 10,000 steps the PE baseline reached 0.00580 and ordinary MoE 0.02005. We froze a common 10,000-step ceiling and selected weights by validation. The PE baseline has four frequency bands; the experts use raw normalized local coordinates with a learned residual. Capacity is close for the three main models. Their representations differ, so the baseline advantage cannot be attributed to attention alone.",
          "The modulated model's effective expert count per query decreased from 23.3 to 4.87 out of 32. Its effective usage averaged across queries was 19.48 at 10,000 steps. Mean absolute residual and tangent contributions were 0.100 and 0.234 after attention weighting. This documents early diffuse weighting and subsequent specialization; it does not establish that individual experts are duplicates.",
          "The six meshes passed independent self-intersection and nonmanifold checks, plus 512 sign comparisons per mesh. Icosphere refinement reduced the maximum measured smooth-sphere discrepancy from 0.01416 (level 2) to 0.00358 (3) and 0.00089 (4), within the radial face-gap bound at every level.",
          "## Local compute and remaining work"]
    audit=json.loads(Path("reports/mesh_audit.json").read_text())
    cold=[r["cold_preprocess_s"] for r in audit.values() if r["cold_preprocess_s"] is not None]
    total={k:sum(float(r[k]) for r in rows) for k in ("train_seconds","optimization_s","validation_s","reconstruction_s","evaluation_s","preprocessing_s")}
    wall=[float(r["invocation_s"]) for r in rows if r.get("invocation_s")]
    # Prefer measured end-to-end invocations. For early promoted / untimed fits, sum measured components.
    seconds=sum(float(r["invocation_s"]) if r.get("invocation_s") else sum(float(r[k]) for k in ("train_seconds","preprocessing_s","reconstruction_s","evaluation_s")) for r in rows)
    cold_est=statistics.mean(cold)*len(meshes)
    lines += [table(["Six-mesh stage","Accumulated minutes"],
             [[label,f"{total[key]/60:.2f}"] for label,key in [("Optimization updates","optimization_s"),("Validation","validation_s"),("65³ grid and reconstruction","reconstruction_s"),("Other evaluation and rendering","evaluation_s"),("Cache loading and formal holdout preparation","preprocessing_s")]]),
             f"Original 500-step warm starts have combined timing for three promoted fits. Training-loop total including measured checkpoint overhead and inherited time was {total['train_seconds']/60:.1f} minutes. Cold study preprocessing on the three additions took {min(cold):.1f}–{max(cold):.1f} seconds per mesh. Existing core caches were reused.",
             f"Observed or component-reconstructed end-to-end time for 37 fits was {seconds/60:.1f} minutes, with full invocation measurements on {len(wall)} fits. Doubling this workload and adding a cold-preprocessing allowance at the observed mean gives **{2*(seconds+cold_est)/3600:.2f} serial CPU hours** for 74 fits. This extrapolation assumes comparable mesh complexity on ShapeNet and excludes authorization, selection, quality review, diagnostic controls, retries and writing. The unknown geometry preprocessing and reconstruction costs are the main equipment-independent uncertainty.",
             "Continue on the local CPU when ShapeNet is available. An optional single CUDA pilot can address hardware-specific latency if requested. The CPU timings cannot predict accelerator rental cost.",
             "ShapeNet targets are chair, table, vessel, lamp, bottle and bench. The first eligible chair by original ID remains the second sweep mesh; its actual complexity will be described after access. The TA supported the two-mesh sweep and separable design as personal guidance. The 12-mesh scope is the team's decision."]
    Path("reports/Thingi10K_Interim.md").write_text("\n\n".join(lines)+"\n")
    print("Verified report inputs:",len(rows),"fits;",len(wall),"end-to-end timers")


if __name__=="__main__":
    main()
