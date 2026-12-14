"""Run or verify the nine V2 follow-ups without writing into the V1 namespace."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.verify_release import frozen_bytes
from sdf.manifest import experiment
from sdf.models import make_model, orthogonal_gaussian
from sdf.train import code_version, train

CFG=json.loads(Path("configs/v2_phase1.json").read_text())
REPORT=Path("reports/v2_phase1")
CPU=torch.device("cpu")


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def archived(mesh):
    path=Path("reports/formal")/(mesh+".csv")
    original=frozen_bytes(path,CFG["v1_commit"])
    return list(csv.DictReader(original.decode().splitlines()))


def reference(mesh,model,k,sampling="fps"):
    record,=[r for r in archived(mesh) if (r["model"],int(r["k"]),r["sampling"])==(model,k,sampling)]
    out=Path(record["artifact"])
    spec=read(out/"config.json")
    assert spec["data_id"]==record["data_id"] and spec["code_sha256"]==record["code"]==CFG["v1_source"]
    assert spec["row"]["id"]==record["id"] and spec["config"]==CFG["settings"]
    return out


def cache_path(mesh,identity):
    return Path("data/cache")/f"{mesh}-study-{identity[:12]}.npz"


def model_at(out):
    spec=read(out/"config.json")
    r=spec["row"]
    state=torch.load(out/"checkpoint.pt",weights_only=True)
    assert state["step"]==10000 and state["best"]==read(out/"metrics.json")["best_val_mae"]
    weights=state["best_weights"]
    p=weights.get("points",torch.empty(0,3))
    n=weights.get("normals",torch.empty(0,3))
    model=make_model(r["model"],p,n,r["seed"],spec["config"]["features"])
    model.load_state_dict(weights)
    return model.eval()


def schedule():
    entries=[(m,kind,width) for m in CFG["meshes"] for kind,width in CFG["fits_per_mesh"]]
    entries.insert(0,tuple(CFG["extra_control"]))
    for mesh,kind,width in entries:
        k=0 if kind=="plain" else CFG["k"]
        row=experiment(mesh,kind,k,"fps" if k else "none",CFG["seed"])
        if kind=="efficient":
            row["id"]+=f"_m{width}"
        yield row,{**CFG["settings"],"features":width or CFG["settings"]["features"]}


def projection_check():
    for mesh in CFG["meshes"]:
        path=reference(mesh,"efficient",32)
        saved=model_at(path)
        for width in (128,256,512):
            omega=orthogonal_gaussian(20,width,CFG["seed"])
            length=min(256,width)
            assert torch.equal(saved.omega[:length],omega[:length])
            torch.manual_seed(CFG["seed"])
            candidate=make_model("efficient",saved.points,saved.normals,CFG["seed"],width)
            torch.manual_seed(CFG["seed"])
            baseline=make_model("efficient",saved.points,saved.normals,CFG["seed"],256)
            assert all(torch.equal(x,y) for x,y in zip(candidate.parameters(),baseline.parameters()))
    print("Both archived projection buffers, prefixes and trainable initializations verified.",flush=True)


def verify(row,cfg,out,source=None):
    spec=read(out/"config.json")
    result=read(out/"metrics.json")
    assert spec["row"]==row and spec["config"]==cfg and spec["code_sha256"]==(source or code_version())
    mesh=row["mesh"]
    ref=reference(mesh,"modulated",32)
    assert spec["data_id"]==read(ref/"config.json")["data_id"]
    if row["k"]:
        assert np.array_equal(np.load(out/"anchor_indices.npy"),np.load(ref/"anchor_indices.npy"))
    state=torch.load(out/"checkpoint.pt",weights_only=True)
    history=state["history"]
    assert [v["step"] for v in history]==[*range(100,501,100),*range(750,10001,250)]
    assert state["step"]==10000 and min(v["val_mae"] for v in history)==result["best_val_mae"]
    if row["model"]=="efficient_exact":
        assert result["selection_split"]=="validation" and "mae" not in result
    else:
        assert all(np.isfinite(result[k]) for k in ("mae","near_mae","chamfer"))
        assert (out/"surface.ply").is_file() and (out/"section.png").is_file()
    return dict(id=row["id"],mesh=mesh,model=row["model"],features=cfg["features"] if "efficient" in row["model"] else "",
                source=spec["code_sha256"],data_id=spec["data_id"],artifact=str(out),
                **{k:result[k] for k in ("parameters","best_val_mae","mae","near_mae","chamfer") if k in result})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","verify","preflight"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    projection_check()
    if args.action=="preflight":
        return
    finished=[]
    summary=REPORT/"new_fits.csv"
    archive={}
    if args.action=="verify":
        content=frozen_bytes(summary,"339a6b5")
        archive={r["id"]:r for r in csv.DictReader(content.decode().splitlines())}
    previous_count=0
    if summary.exists():
        with summary.open() as f:
            previous_count=len(list(csv.DictReader(f)))
    for row,cfg in schedule():
        if args.action=="run":
            out=train(row,CFG["profile"],cfg,CPU)
        else:
            out=Path(archive[row["id"]]["artifact"])
        finished.append(verify(row,cfg,out,archive.get(row["id"],{}).get("source")))
        if args.action=="run" and len(finished)>previous_count:
            save_csv(summary,finished)
        print("Verified",row["id"],flush=True)
    assert len({r["id"] for r in finished})==9
    if args.action=="run":
        save_csv(summary,finished)


if __name__=="__main__":
    main()
