"""Compare all fixed-budget variants after choosing a common model on validation."""
from pathlib import Path

import numpy as np
import torch

from architecture import (BANDS, MESHES, REPORT, SEED, build, digest, errors, inputs,
                          rows, save_csv)
from phase1 import archived
from phase2 import CFG
from sdf.evaluate import evaluate
from sdf.train import atomic_save, write_json


def main():
    torch.set_num_threads(4)
    winner, = [r["variant"] for r in rows(REPORT/"selection.csv") if r["selected"]=="True"]
    fits = rows(REPORT/"validation.csv")
    evaluate_panel(MESHES,BANDS,winner,fits,REPORT)


def evaluate_panel(meshes,variants,winner,fits,output):
    assert len(fits)==len(meshes)*len(variants) and winner in variants
    result = []
    for mesh in meshes:
        row,data,idx = inputs(mesh)
        holdout = Path("data/cache") / f"holdout-v1-{row['data_id']}-120315.npz"
        assert digest(holdout)==row["holdout_sha256"]==CFG["meshes"][mesh]["holdout_sha256"]
        with np.load(holdout) as d:
            x,y = d["x"],d["y"]
        assert x.shape==(8192,3) and y.shape==(8192,)
        data.update(test_x=x,test_y=y)
        n = int((np.abs(y)<=.03).sum())
        ref, = [r for r in archived(mesh) if r["model"]=="pe" and int(r["seed"])==SEED]
        assert int(ref["near_count"])==n and ref["data_id"]==row["data_id"]
        base = float(ref["mae"])
        near = float(ref["near_mae"])
        off = (len(y)*base-n*near)/(len(y)-n)
        result.append(dict(mesh=mesh,variant="PE-MLP",parameters=int(ref["parameters"]),selected=False,
                          mae=base,near_mae=near,off_mae=off,chamfer=float(ref["chamfer"]),
                          mae_reduction_pct_vs_pe=0.,mae_reduction_pct_vs_m0=100*(1-base/float(row["local_mae"]))))
        for v in variants:
            fit, = [r for r in fits if r["mesh"]==mesh and r["variant"]==v]
            out = Path(fit["artifact"])
            state = torch.load(out/"checkpoint.pt",weights_only=True)
            model = build(data,idx,v)
            model.load_state_dict(state["best_weights"])
            model.eval()
            assert torch.equal(model.points,torch.tensor(data["pool"][idx]))
            assert torch.equal(model.normals,torch.tensor(data["normals"][idx]))
            np.testing.assert_allclose(float(fit["val_mae"]),state["best"],rtol=2e-5)
            mae,near,off = errors(model,torch.tensor(x),torch.tensor(y))
            if v=="M0":
                chamfer = float(row["local_chamfer"])
                np.testing.assert_allclose([mae,near],[float(row["local_mae"]),float(row["local_near_mae"])],rtol=2e-5)
            else:
                metrics = evaluate(model,data,out,65,SEED)
                assert metrics["near_count"]==n
                np.testing.assert_allclose([mae,near],[metrics["mae"],metrics["near_mae"]],rtol=2e-5)
                chamfer = metrics["chamfer"]
                atomic_save(out/"metrics.json",metrics,write_json)
            result.append(dict(mesh=mesh,variant=v,parameters=int(fit["parameters"]),selected=v==winner,
                              mae=mae,near_mae=near,off_mae=off,chamfer=chamfer,
                              mae_reduction_pct_vs_pe=100*(1-mae/base),
                              mae_reduction_pct_vs_m0=100*(1-mae/float(row["local_mae"]))))
            print(mesh,v,mae,flush=True)
    save_csv(output/"holdout.csv",result)


if __name__=="__main__":
    main()
