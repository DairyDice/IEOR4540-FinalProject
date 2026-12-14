"""Verify seed-repeat artifacts, then summarize paired test errors."""
import argparse
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from m2_seeds import (CFG, FROZEN, MESHES, MODELS, REPORT, ROOT, SEEDS, STEPS, arch,
                      factory, parameter_count, paths, read, save_csv, spec, tensor_digest, trainer)
from sdf.data import sample_surface

METRICS = ("mae","near_mae","off_mae","chamfer")
ORIGINAL = arch.REPORT/"full"/"comparison.csv"


def verify_fit(mesh,seed,kind,data,x,y,identity):
    row = spec(mesh,seed,kind)
    out, = [p.parent for p in (ROOT/CFG["profile"]).glob(row["id"]+"_*/metrics.json")]
    config, metrics = (read(out/f"{key}.json") for key in ("config","metrics"))
    assert config["row"]==row and config["data_id"]==identity
    assert config["config"]==CFG["settings"] and config["code_sha256"]==trainer.code_version()
    state = torch.load(out/"checkpoint.pt",weights_only=True)
    assert state["step"]==10000 and [r["step"] for r in state["history"]]==STEPS
    assert state["history"]==read(out/"history.json")
    best = min(state["history"],key=lambda r:r["val_mae"])
    assert best["val_mae"]==state["best"]==metrics["best_val_mae"]
    idx = np.load(out/"anchor_indices.npy")
    expected = arch.anchors(data["pool"],data["normals"],32,"fps",seed) if kind=="M2" else []
    np.testing.assert_array_equal(idx,expected)
    points,normals = (torch.tensor(data[k][idx]) for k in ("pool","normals"))
    torch.manual_seed(seed)
    model = factory(kind,points,normals,seed)
    init = tensor_digest(model.parameters())
    model.load_state_dict(state["best_weights"])
    model.eval()
    if kind=="M2":
        assert torch.equal(model.points,points) and torch.equal(model.normals,normals)
        torch.testing.assert_close(model.frequencies,torch.pi*2**torch.arange(4))
    assert parameter_count(model)==metrics["parameters"]==(4188 if kind=="M2" else 4265)
    val = arch.errors(model,torch.tensor(data["val_x"]),torch.tensor(data["val_y"]))[0]
    mae,near,off = arch.errors(model,x,y)
    assert int((y.abs()<=.03).sum())==metrics["near_count"]
    np.testing.assert_allclose([val,mae,near],[state["best"],metrics["mae"],metrics["near_mae"]],
                               rtol=2e-5,atol=2e-8)
    assert metrics["chamfer"] is not None
    ref = trimesh.Trimesh(data["vertices"],data["faces"],process=False)
    surface = trimesh.load_mesh(out/"surface.ply",process=False)
    a,_ = sample_surface(ref,4096,np.random.default_rng(4551))
    b,_ = sample_surface(surface,4096,np.random.default_rng(4552))
    chamfer = (cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2
    np.testing.assert_allclose(chamfer,metrics["chamfer"],atol=1e-7,rtol=2e-5)
    return dict(mesh=mesh,seed=seed,model=kind,parameters=metrics["parameters"],best_step=best["step"],
                val_mae=val,mae=metrics["mae"],near_mae=metrics["near_mae"],off_mae=off,
                chamfer=metrics["chamfer"],init_sha256=init,rng_sha256=tensor_digest([state["rng"]]),
                data_id=identity,artifact=str(out),source=FROZEN if kind=="M2" else config["code_sha256"])


def verify():
    torch.set_num_threads(4)
    assert arch.digest(Path(arch.__file__))==FROZEN
    fits = []
    for mesh in MESHES:
        cache,hold,identity = paths(mesh)
        with np.load(cache) as ar:
            data = dict(ar)
        with np.load(hold) as d:
            x,y = torch.tensor(d["x"]),torch.tensor(d["y"])
        assert x.shape==(8192,3) and y.shape==(8192,)
        for seed in SEEDS:
            pair = [verify_fit(mesh,seed,k,data,x,y,identity) for k in MODELS]
            assert pair[0]["rng_sha256"]==pair[1]["rng_sha256"]
            fits.extend(pair)
        print("Verified both pairs",mesh,flush=True)
    assert len({r["rng_sha256"] for r in fits})==2
    assert len({r["init_sha256"] for r in fits})==4
    save_csv(REPORT/"verified.csv",fits)


def paired():
    original = arch.rows(ORIGINAL)
    fits = arch.rows(REPORT/"verified.csv")
    assert len(fits)==48 and len(original)==12
    for old in original:
        m = old["mesh"]
        for seed in (4540,*SEEDS):
            pair = dict(mesh=m,name=old["name"],stage=old["stage"],seed=seed)
            for kind in MODELS:
                if seed!=4540:
                    r, = [r for r in fits if (r["mesh"],int(r["seed"]),r["model"])==(m,seed,kind)]
                for metric in METRICS:
                    key = kind.lower()+"_"+metric
                    pair[key] = float(old[key] if seed==4540 else r[metric])
            for metric in METRICS:
                pair["gain_pct_"+metric] = 100*(1-pair["m2_"+metric]/pair["pe_"+metric])
            yield pair


def summarize(panel):
    assert len(panel)==36 and len({(r["mesh"],r["seed"]) for r in panel})==36
    for group,subset in [("all",panel),("without_lamp_bottle",[r for r in panel if r["name"] not in ("Lamp","Bottle")]),
                         ("outside_screen",[r for r in panel if r["stage"]!="screen"]),
                         ("Thingi10K",[r for r in panel if r["mesh"].startswith("thingi")]),
                         ("ShapeNet",[r for r in panel if r["mesh"].startswith("shapenet")])]:
        for label,seeds in [("4540",[4540]),("4541",[4541]),("4542",[4542]),
                            ("repeats",SEEDS),("pooled",(4540,*SEEDS))]:
            sample = [r for r in subset if r["seed"] in seeds]
            for metric in METRICS:
                pe,m2 = ([r[k+"_"+metric] for r in sample] for k in ("pe","m2"))
                yield dict(group=group,seeds=label,metric=metric,pairs=len(sample),
                           pe=mean(pe),m2=mean(m2),gain_pct=100*(1-mean(m2)/mean(pe)),
                           wins=sum(b<a for a,b in zip(pe,m2)),
                           median_pair_gain_pct=median(r["gain_pct_"+metric] for r in sample))


def by_mesh(panel):
    for mesh in MESHES:
        sub = sorted([r for r in panel if r["mesh"]==mesh],key=lambda r:r["seed"])
        assert [r["seed"] for r in sub]==[4540,*SEEDS]
        pe,m2 = ([r[k+"_mae"] for r in sub] for k in ("pe","m2"))
        yield dict(mesh=mesh,name=sub[0]["name"],pe_mean=mean(pe),pe_sd=stdev(pe),m2_mean=mean(m2),
                   m2_sd=stdev(m2),gain_pct=100*(1-mean(m2)/mean(pe)),wins=sum(b<a for a,b in zip(pe,m2)),
                   **{f"gain_{r['seed']}":r["gain_pct_mae"] for r in sub})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["verify","summarize"])
    if parser.parse_args().action=="verify":
        verify()
    pairs = list(paired())
    save_csv(REPORT/"pairs.csv",pairs)
    save_csv(REPORT/"summary.csv",list(summarize(pairs)))
    save_csv(REPORT/"by_mesh.csv",list(by_mesh(pairs)))
