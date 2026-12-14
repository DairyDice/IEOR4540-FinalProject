"""Validation-only continuations. Leave the original exploratory runs unchanged."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdf.models import make_model, parameter_count
from sdf.train import atomic_save, write_json

ROOT = Path("runs/diagnostics/convergence")
MILESTONES = (500, 2000, 5000, 10000)


@torch.no_grad()
def diagnostic(model, kind, x, y):
    pred = torch.cat([model(q) for q in x.split(256)])
    err = (pred-y).abs()
    result = dict(val_mae=err.mean().item(), near_mae=err[y.abs()<=.03].mean().item(),
                  parameters=parameter_count(model))
    if kind in ("ordinary","modulated"):
        q=x[:512]
        weights=model.logits(q).softmax(1)
        offsets=q[:,None]-model.points
        tangent=(offsets*model.normals).sum(-1)
        residual=model.expert_values(q)-tangent
        mean=weights.mean(0)
        result.update(effective_experts=float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean()),
                      max_weight_mean=float(weights.max(1).values.mean()),
                      effective_global_usage=float((-(mean*mean.clamp_min(1e-30).log()).sum()).exp()),
                      correction_mean_abs=float((weights*residual.abs()).sum(1).mean()),
                      tangent_mean_abs=float((weights*tangent.abs()).sum(1).mean()),
                      decay=float(F.softplus(model.raw_decay)) if model.raw_decay is not None else None)
    return result


def run(kind, limit):
    k=0 if kind=="pe" else 32
    source, = Path("runs/pilot").glob(f"thingi-40443_{kind}_{k}_*_s4540_*")
    cfg=json.loads((source/"config.json").read_text())
    out=ROOT/kind
    out.mkdir(parents=True,exist_ok=True)
    with (out/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        resume(kind,limit,source,cfg,out)


def resume(kind, limit, source, cfg, out):
    original=source/"checkpoint.pt"
    signature=hashlib.sha256(original.read_bytes()).hexdigest()
    checkpoint=out/"latest.pt"
    st=torch.load(checkpoint if checkpoint.exists() else original,map_location="cpu",weights_only=True)
    if checkpoint.exists() and st["source_sha256"] != signature:
        raise RuntimeError("Pilot provenance changed")
    cache=Path("data/cache")/("thingi-40443-study-"+cfg["data_id"][:12]+".npz")
    with np.load(cache) as data:
        assert str(data["identity"]) == cfg["data_id"]
        tx,ty,vx,vy=(torch.tensor(data[n]) for n in ("train_x","train_y","val_x","val_y"))
        idx=np.load(source/"anchor_indices.npy")
        model=make_model(kind,torch.tensor(data["pool"][idx]),torch.tensor(data["normals"][idx]),4540)
    model.load_state_dict(st["model"])
    opt=torch.optim.Adam(model.parameters(),lr=cfg["config"]["lr"])
    opt.load_state_dict(st["opt"])
    rng=torch.Generator()
    rng.set_state(st["rng"])
    history=st["history"]
    snapshots=st.get("milestones",{})
    step=st["step"]
    train_s=st.get("continuation_train_s",0.)
    val_s=st.get("continuation_val_s",0.)
    if step==500 and "500" not in snapshots:
        snapshots["500"]=diagnostic(model,kind,vx,vy)
    while step<limit:
        start=time.perf_counter()
        for _ in range(min(250,limit-step)):
            batch=torch.randint(len(tx),(cfg["config"]["batch"],),generator=rng)
            loss=F.l1_loss(model(tx[batch]),ty[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step+=1
        train_s+=time.perf_counter()-start
        start=time.perf_counter()
        measures=diagnostic(model,kind,vx,vy)
        if not np.isfinite(measures["val_mae"]):
            raise ValueError("Nonfinite validation MAE")
        if measures["val_mae"]<st["best"]:
            st["best"]=measures["val_mae"]
            st["best_weights"]={k:v.detach().clone() for k,v in model.state_dict().items()}
        history.append(dict(step=step,train_batch_mae=loss.item(),val_mae=measures["val_mae"]))
        if step in MILESTONES:
            snapshots[str(step)]=measures
        val_s+=time.perf_counter()-start
        st.update(model=model.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),step=step,
                  history=history,milestones=snapshots,continuation_train_s=train_s,
                  continuation_val_s=val_s,source_sha256=signature)
        atomic_save(checkpoint,st,torch.save)
        if step in MILESTONES:
            atomic_save(out/f"step-{step}.pt",st,torch.save)
    atomic_save(out/"summary.json",dict(source=str(source),source_sha256=signature,steps=step,
                milestones=snapshots,history=history,train_s=train_s,val_s=val_s,best_val=st["best"]),write_json)
    print(kind,step,snapshots[str(step)],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,choices=[2000,5000,10000],default=5000)
    p.add_argument("--models",nargs="+",default=["pe","ordinary","modulated"],choices=["pe","ordinary","modulated"])
    args=p.parse_args()
    torch.set_num_threads(4)
    for name in args.models:
        run(name,args.steps)
