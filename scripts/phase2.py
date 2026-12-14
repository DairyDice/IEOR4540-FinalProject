"""Execute and independently verify one frozen sampling wave at a time."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from phase1 import CPU, archived, cache_path, model_at, read, reference, save_csv
from sdf.data import anchors, sample_surface
from sdf.manifest import experiment
from sdf.models import make_model, parameter_count
from sdf.train import code_version, train

CFG=read(Path("configs/v2_phase2.json"))
REPORT=Path("reports/v2_phase2")
STEPS=[*range(100,501,100),*range(750,10001,250)]


def data_for(mesh):
    frozen=CFG["meshes"][mesh]
    identity=frozen["data_id"]
    study=cache_path(mesh,identity)
    holdout=Path("data/cache")/f"holdout-v1-{identity}-120315.npz"
    for path,key in [(study,"study_sha256"),(holdout,"holdout_sha256")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen[key],path
    with np.load(study) as ar:
        data=dict(ar)
    assert str(data["identity"])==identity
    with np.load(holdout) as ar:
        x,y=ar["x"],ar["y"]
    assert x.shape==(8192,3) and y.shape==(8192,)
    return data,x,y


def tensor_digest(items):
    h=hashlib.sha256()
    for tensor in items:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def verify(row,out,inputs,historical,*,source=None,anchor_fn=anchors,holdout_sha256=None):
    spec=read(out/"config.json")
    m=read(out/"metrics.json")
    mesh=row["mesh"]
    data,x,y=inputs
    expected_cfg=CFG["settings"].copy()
    if historical:
        expected_cfg.pop("chamfer_seed")
    assert spec["config"]==expected_cfg and spec["config"]["holdout_seed"]==120315
    assert spec["row"]==row and spec["data_id"]==str(data["identity"])
    assert spec["profile"]==("study" if historical else CFG["profile"])
    assert spec["code_sha256"]==(CFG["v1_source"] if historical else (source or code_version()))
    seed=row["seed"]; kind=row["sampling"]
    assert spec["config"].get("chamfer_seed",seed)==4540
    idx=np.load(out/"anchor_indices.npy")
    assert np.array_equal(idx,anchor_fn(data["pool"],data["normals"],row["k"],kind,seed))

    state=torch.load(out/"checkpoint.pt",weights_only=True)
    assert state["step"]==10000 and [h["step"] for h in state["history"]]==STEPS
    assert state["history"]==read(out/"history.json")
    best=min(state["history"],key=lambda h:h["val_mae"])
    assert best["val_mae"]==state["best"]==m["best_val_mae"]
    model=model_at(out)
    p=torch.tensor(data["pool"][idx]); n=torch.tensor(data["normals"][idx])
    assert torch.equal(model.points,p) and torch.equal(model.normals,n)
    torch.manual_seed(seed)
    init=make_model(row["model"],p,n,seed,spec["config"]["features"])
    with torch.inference_mode():
        def errors(q,t):
            pred=torch.cat([model(v) for v in torch.from_numpy(q).split(256)]).numpy()
            return np.abs(pred-t)
        err=errors(x,y); near=np.abs(y)<=.03
        assert int(near.sum())==m["near_count"]
        np.testing.assert_allclose([err.mean(),err[near].mean(),errors(data["val_x"],data["val_y"]).mean()],
                                   [m["mae"],m["near_mae"],best["val_mae"]],rtol=2e-5,atol=2e-8)
    distances=cKDTree(data["pool"][idx]).query(data["pool"])[0]
    np.testing.assert_allclose([distances.mean(),distances.max()],[m["coverage_mean"],m["coverage_max"]])
    success=m["chamfer"] is not None
    assert (out/"surface.ply").exists()==success and (out/"section.png").is_file()
    if success:
        ref=trimesh.Trimesh(data["vertices"],data["faces"],process=False)
        surf=trimesh.load_mesh(out/"surface.ply",process=False)
        a,_=sample_surface(ref,4096,np.random.default_rng(4551))
        b,_=sample_surface(surf,4096,np.random.default_rng(4552))
        value=(cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2
        np.testing.assert_allclose(value,m["chamfer"],atol=1e-7,rtol=2e-5)
    assert m["parameters"]==parameter_count(model) and m["train_seconds"]>0 and math.isfinite(m["train_seconds"])
    return dict(**row,origin="V1 historical" if historical else "Phase 2 new",artifact=str(out),
                source=spec["code_sha256"],data_id=spec["data_id"],git_head=spec["git_head"],
                holdout_sha256=holdout_sha256 or CFG["meshes"][mesh]["holdout_sha256"],holdout_seed=120315,chamfer_seed=4540,
                init_sha256=tensor_digest(init.parameters()),final_rng_sha256=tensor_digest([state["rng"]]),
                first_anchor=int(idx[0]),best_step=best["step"],reconstructed=success,
                **{k:m[k] for k in ("mae","near_mae","chamfer","coverage_mean","coverage_max","best_val_mae","train_seconds","optimization_s","validation_s","reconstruction_s","evaluation_s","preprocessing_s")})


def wave(mesh,run,source=None):
    inputs=data_for(mesh)
    if not run and source is None:
        source=CFG["phase2_source"]
    finished=[]
    for seed in [CFG["historical_seed"],*CFG["new_seeds"]]:
        group=[]
        for placement in CFG["methods"]:
            row=experiment(mesh,CFG["model"],CFG["k"],placement,seed)
            historical=seed==CFG["historical_seed"]
            if historical:
                out=reference(mesh,"modulated",32,placement)
            elif run:
                out=train(row,CFG["profile"],CFG["settings"],CPU)
            else:
                out,=[d.parent for d in Path("runs",CFG["profile"]).glob(row["id"]+"_*/metrics.json")
                      if read(d.parent/"config.json")["code_sha256"]==source]
            result=verify(row,out,inputs,historical,source=source)
            if historical:
                entry,=[v for v in archived(mesh) if v["id"]==row["id"]]
                for key in ["mae","near_mae","best_val_mae","coverage_mean","coverage_max","train_seconds","chamfer"]:
                    assert float(entry[key])==result[key]
            group.append(result)
            print("Verified",row["id"],flush=True)
        assert len({r["init_sha256"] for r in group})==len({r["final_rng_sha256"] for r in group})==1
        starts={r["first_anchor"] for r in group if r["sampling"] in ("curvature","fps")}
        assert len(starts)==1
        finished.extend(group)
    assert len({r["id"] for r in finished})==9
    save_csv(REPORT/(mesh+".csv"),finished)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","verify","preflight"])
    parser.add_argument("mesh",choices=list(CFG["meshes"]))
    parser.add_argument("--current-source",action="store_true",help="Verify a current-source rerun instead of the archived Phase 2 wave")
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.action=="preflight":
        data=data_for(args.mesh)
        for kind in CFG["methods"]:
            row=experiment(args.mesh,"modulated",32,kind,4540)
            verify(row,reference(args.mesh,"modulated",32,kind),data,True)
        print("Validated V1 inputs and metrics",args.mesh)
    else:
        wave(args.mesh,args.action=="run",source=code_version() if args.current_source else None)
