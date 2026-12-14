"""Recheck all eight M2 snapshots, then compare against fixed PE-MLP references."""
import argparse
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from m2_k import (CFG, FROZEN, KS, MESHES, REPORT, ROOT, SEED, arch, check_reference,
                  experiment, factory, read, trainer)
from m2_seed_results import METRICS
from phase1 import archived, save_csv
from phase2 import STEPS, tensor_digest
from sdf.data import sample_surface
from sdf.models import parameter_count


@torch.inference_mode()
def rebuild(model, saved):
    # PLY rounds vertices to float32, which can change area-weighted face draws.
    grid = np.linspace(-1,1,65,dtype="f")
    xyz = np.stack(np.meshgrid(grid,grid,grid,indexing="ij"),axis=-1)
    coords = torch.from_numpy(xyz.reshape(-1,3))
    field = torch.cat([model(q) for q in coords.split(256)]).numpy().reshape(65,65,65)
    v,f,_,_ = marching_cubes(field, level=0, spacing=(2/64,)*3)
    surface = trimesh.Trimesh(vertices=v-1,faces=f,process=False)
    np.testing.assert_array_equal(surface.faces,saved.faces)
    np.testing.assert_array_equal(surface.vertices.astype("f"),saved.vertices)
    return surface


def verify_mesh(mesh,budgets=KS):
    cache,holdout,identity,old = check_reference(mesh)
    with np.load(cache) as ar:
        data = dict(ar)
    with np.load(holdout) as ar:
        x,y = torch.tensor(ar["x"]),torch.tensor(ar["y"])
    assert x.shape==(8192,3) and y.shape==(8192,)
    assert str(data["identity"])==identity
    order = arch.anchors(data["pool"],data["normals"],max(KS),"fps",SEED)
    ref_mesh = trimesh.Trimesh(data["vertices"],data["faces"],process=False)
    a,_ = sample_surface(ref_mesh,4096,np.random.default_rng(4551))
    prior, = [r for r in arch.rows(arch.REPORT/"full"/"comparison.csv") if r["mesh"]==mesh]
    pe, = [r for r in archived(mesh) if r["model"]=="pe" and int(r["seed"])==SEED]
    assert pe["data_id"]==identity and int(pe["parameters"])==4265
    n = int((y.abs()<=.03).sum())
    assert n==int(pe["near_count"])
    pe["off_mae"] = (8192*float(pe["mae"])-n*float(pe["near_mae"]))/(8192-n)
    for key in METRICS:
        np.testing.assert_allclose(float(prior["pe_"+key]),float(pe[key]),rtol=1e-6)
    for k in budgets:
        if k==32:
            out = arch.ROOT/mesh/"M2"
            state = old
        else:
            row = experiment(mesh,"M2",k,"fps",SEED)
            out, = [p.parent for p in (ROOT/CFG["profile"]).glob(row["id"]+"_*/metrics.json")]
            cfg = read(out/"config.json")
            assert cfg["row"]==row and cfg["data_id"]==identity and cfg["config"]==CFG["settings"]
            assert cfg["code_sha256"]==trainer.code_version()
            np.testing.assert_array_equal(np.load(out/"anchor_indices.npy"),order[:k])
            state = torch.load(out/"checkpoint.pt",weights_only=True)
            assert state["history"]==read(out/"history.json")
        metrics = read(out/"metrics.json")
        assert state["step"]==10000 and torch.equal(state["rng"],old["rng"])
        assert [h["step"] for h in state["history"]]==STEPS
        best = min(state["history"],key=lambda h:h["val_mae"])
        assert best["val_mae"]==state["best"]
        points,normals = (torch.tensor(data[f][order[:k]]) for f in ("pool","normals"))
        torch.manual_seed(SEED)
        model = factory("M2",points,normals,SEED)
        model.load_state_dict(state["best_weights"])
        model.eval()
        assert model.global_count==4 and parameter_count(model)==3676+16*k
        assert torch.equal(model.points,points) and torch.equal(model.normals,normals)
        torch.testing.assert_close(model.frequencies,torch.pi*2**torch.arange(4))
        val = arch.errors(model,torch.tensor(data["val_x"]),torch.tensor(data["val_y"]))[0]
        mae,near,off = arch.errors(model,x,y)
        assert metrics["near_count"]==n
        np.testing.assert_allclose([val,mae,near],[state["best"],metrics["mae"],metrics["near_mae"]],
                                   rtol=2e-5,atol=2e-8)
        surf = trimesh.load_mesh(out/"surface.ply",process=False)
        b,_ = sample_surface(surf,4096,np.random.default_rng(4552))
        chamfer = (cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2
        ply_chamfer = chamfer
        if not np.isclose(chamfer,metrics["chamfer"],rtol=2e-5,atol=1e-7):
            surface = rebuild(model,surf)
            b,_ = sample_surface(surface,4096,np.random.default_rng(4552))
            chamfer = (cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2
            print("Pre-export Chamfer",chamfer,"PLY",ply_chamfer,flush=True)
        np.testing.assert_allclose(chamfer,metrics["chamfer"],rtol=2e-5,atol=1e-7)
        result = dict(mesh=mesh,name=prior["name"],seed=SEED,k=k,parameters=parameter_count(model),
                      best_step=best["step"],val_mae=val,mae=metrics["mae"],near_mae=metrics["near_mae"],
                      off_mae=off,chamfer=metrics["chamfer"],ply_chamfer=ply_chamfer,artifact=str(out),source=FROZEN,
                      data_id=identity,rng_sha256=tensor_digest([state["rng"]]))
        for key in METRICS:
            if k==32:
                np.testing.assert_allclose(result[key],float(prior["m2_"+key]),rtol=2e-5)
            result["pe_"+key] = float(pe[key])
        print("Verified",mesh,k,mae,flush=True)
        yield result


def compare(fits):
    by = {(r["mesh"],int(r["k"])):r for r in fits}
    assert len(by)==len(fits)==8
    for mesh in MESHES:
        for k in KS:
            r = by[mesh,k]
            out = {key:r[key] for key in ("mesh","name","seed","k","parameters")}
            for metric in METRICS:
                err = float(r[metric])
                base = float(r["pe_"+metric])
                prev = float(by[mesh,32][metric])
                out["m2_"+metric] = err
                out["pe_"+metric] = base
                out[metric+"_gain_pct"] = 100*(1-err/base)
                out[metric+"_gain_change_pp"] = 100*(prev-err)/base
            yield out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("verify","summarize"))
    if parser.parse_args().action=="verify":
        torch.set_num_threads(4)
        fits = [row for m in MESHES for row in verify_mesh(m)]
        assert len({r["rng_sha256"] for r in fits})==1
        save_csv(REPORT/"verified.csv",fits)
    else:
        fits = arch.rows(REPORT/"verified.csv")
    save_csv(REPORT/"comparison.csv",list(compare(fits)))
