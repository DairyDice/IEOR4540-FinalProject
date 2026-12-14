"""Run exactly one manifest entry. Atomic checkpoints and a per-run process lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from .data import anchors, prepare
from .evaluate import evaluate, sync
from .holdout import formal_queries
from .manifest import PROTOCOL, experiment, manifest
from .models import make_model, parameter_count


def code_version():
    h = hashlib.sha256()
    for p in sorted(Path("sdf").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def atomic_save(path, obj, writer):
    tmp = path.with_suffix(path.suffix+".tmp")
    writer(obj,tmp)
    os.replace(tmp,path)


def write_json(obj,path):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def source_for(mesh):
    if mesh == "sphere":
        return mesh
    registry = json.loads(Path("configs/meshes.json").read_text())
    local = Path("data/meshes.local.json")
    if local.exists():
        registry.update(json.loads(local.read_text()))
    if mesh not in registry:
        raise FileNotFoundError(f"{mesh} is not registered. See README for approved data import.")
    path = Path(registry[mesh])
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def adopt_continuation(row, cfg, data, idx, checkpoint, device):
    """Promote a matching diagnostic fit only after checking its input and optimizer lineage."""
    if row["mesh"] != "thingi-40443" or row["model"] not in ("pe","ordinary","modulated") or device.type != "cpu":
        return
    folder = Path("runs/diagnostics/convergence") / row["model"]
    diagnostic = folder / f"step-{cfg['steps']}.pt"
    if not diagnostic.exists() or not (folder/"summary.json").exists():
        return
    metadata = json.loads((folder/"summary.json").read_text())
    pilot = Path(metadata["source"])
    old = json.loads((pilot/"config.json").read_text())
    if old["row"] != row or old["data_id"] != str(data["identity"]):
        return
    if any(old["config"][k] != cfg[k] for k in ("data","batch","lr")) or cfg["interval"] != 250:
        return
    if not np.array_equal(idx,np.load(pilot/"anchor_indices.npy")):
        return
    st = torch.load(diagnostic,weights_only=True)
    assert st["source_sha256"] == hashlib.sha256((pilot/"checkpoint.pt").read_bytes()).hexdigest()
    st["grad_seconds"] = st["continuation_train_s"]
    st["val_seconds"] = st["continuation_val_s"]
    st["seconds"] += st["grad_seconds"] + st["val_seconds"]
    atomic_save(checkpoint,st,torch.save)
    atomic_save(checkpoint.parent/"history.json",st["history"],write_json)
    write_json({"source":str(diagnostic),"pilot":str(pilot),"historical_steps_with_combined_timing":500},
               checkpoint.parent/"lineage.json")


def train(row, profile, cfg, device, stop_after=None, *, study_cache=None,
          anchor_fn=anchors, runs_dir=Path("runs")):
    setup_start = time.perf_counter()
    cache = study_cache if study_cache is not None else prepare(source_for(row["mesh"]), row["mesh"], cfg["data"])
    with np.load(cache) as archive:
        data = dict(archive)
    preprocess_seconds = time.perf_counter()-setup_start
    revision = code_version()
    spec = dict(row=row, profile=profile, config=cfg, data_id=str(data["identity"]), code_sha256=revision,
                torch=str(torch.__version__), device=str(device),
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine())
    signature = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    out = runs_dir/profile/(row["id"]+"_"+signature)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"metrics.json").exists():
            print("Already complete:",out)
            return out
        head = subprocess.run(["git","rev-parse","--verify","HEAD"],capture_output=True,text=True)
        write_json({**spec,"git_head":head.stdout.strip() or None,"platform":platform.platform()},out/"config.json")
        seed = row["seed"]
        torch.manual_seed(seed)
        pool,normals = data["pool"],data["normals"]
        idx = anchor_fn(pool,normals,row["k"],row["sampling"],seed) if row["k"] else np.array([],dtype=int)
        np.save(out/"anchor_indices.npy",idx)
        model = make_model(row["model"],torch.tensor(pool[idx]),torch.tensor(normals[idx]),seed, features=cfg.get("features",64)).to(device)
        opt = torch.optim.Adam(model.parameters(),lr=cfg["lr"])
        rng = torch.Generator().manual_seed(seed+1)
        tx,ty,vx,vy = [torch.as_tensor(data[k], device=device) for k in ("train_x","train_y","val_x","val_y")]
        checkpoint = out/"checkpoint.pt"
        history, best, best_weights, step, elapsed = [],float("inf"),{},0,0.
        grad_seconds = val_seconds = 0.0
        if profile == "study" and not checkpoint.exists():
            adopt_continuation(row, cfg, data, idx, checkpoint, device)
        if checkpoint.exists():
            state = torch.load(checkpoint,map_location="cpu",weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            rng.set_state(state["rng"])
            grad_seconds = state.get("grad_seconds",0.)
            val_seconds = state.get("val_seconds",0.)
            step,history,best,best_weights,elapsed = (state[k] for k in ("step","history","best","best_weights","seconds"))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        start = time.perf_counter()
        first_step = step
        block_start = time.perf_counter()
        while step < cfg["steps"]:
            model.train()
            batch = torch.randint(len(tx),(cfg["batch"],),generator=rng).to(device)
            loss = F.l1_loss(model(tx[batch]),ty[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            interval = 100 if profile in ("study","control","v2_phase1","v2_phase2") and step <= 500 else cfg["interval"]
            if step % interval == 0 or step == cfg["steps"]:
                sync(device)
                grad_seconds += time.perf_counter()-block_start
                val_start = time.perf_counter()
                model.eval()
                with torch.no_grad():
                    val = float(F.l1_loss(torch.cat([model(x) for x in vx.split(256)]),vy))
                val_seconds += time.perf_counter()-val_start
                if not np.isfinite(val):
                    raise RuntimeError("Nonfinite validation error")
                if val < best:
                    best = val
                    best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                history.append(dict(step=step,train_batch_mae=float(loss.detach()),val_mae=val))
                sync(device)
                state = dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),
                             step=step,history=history,best=best,best_weights=best_weights,
                             seconds=elapsed+time.perf_counter()-start,grad_seconds=grad_seconds,val_seconds=val_seconds)
                atomic_save(checkpoint,state,torch.save)
                atomic_save(out/"history.json",history,write_json)
                block_start = time.perf_counter()
                if stop_after and step >= stop_after and step < cfg["steps"]:
                    print("Checkpoint ready:",out)
                    return out
        model.load_state_dict(best_weights)
        train_seconds = state["seconds"]
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" and first_step == 0 else None
        validation_only = profile == "control" or (profile == "v2_phase1" and row["model"] == "efficient_exact")
        if profile in ("study","v2_phase1","v2_phase2") and not validation_only:
            holdout_start=time.perf_counter()
            data["test_x"],data["test_y"]=formal_queries(data,cfg["holdout_seed"])
            preprocess_seconds+=time.perf_counter()-holdout_start
        if validation_only:
            metrics = {"selection_split":"validation"}
        else:
            metrics = evaluate(model,data,out,cfg["resolution"],cfg.get("chamfer_seed",seed))
        cover = cKDTree(pool[idx]).query(pool)[0] if len(idx) else None
        metrics.update(id=row["id"],mesh=row["mesh"],model=row["model"],profile=profile,device=str(device),
                       preprocessing_s=preprocess_seconds,optimization_s=grad_seconds,validation_s=val_seconds,
                       best_val_mae=best,parameters=parameter_count(model),train_seconds=train_seconds,
                       cuda_peak_train_bytes=peak,coverage_mean=float(cover.mean()) if cover is not None else None,
                       coverage_max=float(cover.max()) if cover is not None else None)
        atomic_save(out/"metrics.json",metrics,write_json)
        print(out, json.dumps(metrics))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id",required=True)
    p.add_argument("--profile",choices=("smoke","pilot","study"),default="smoke")
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    p.add_argument("--stop-after",type=int,help="Stop at a checkpoint boundary for a resume check")
    args = p.parse_args()
    config = json.loads(PROTOCOL.read_text())
    rows = manifest(config) + manifest(config,True) + [experiment("sphere","modulated",32,"fps",config["seed"])]
    row = next((r for r in rows if r["id"]==args.id),None)
    if row is None:
        p.error("Unknown ID; use python -m sdf.manifest [--pilot]")
    if args.device == "cpu":
        torch.set_num_threads(min(4,torch.get_num_threads()))
    train(row,args.profile,config["profiles"][args.profile],torch.device(args.device),args.stop_after)


if __name__ == "__main__":
    main()

