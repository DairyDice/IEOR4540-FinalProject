"""Train fixed-budget coordinate and routing ablations using validation only."""
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from local_pe_panel import rows, digest
from phase1 import cache_path, save_csv
from phase2 import STEPS, CFG
from sdf.data import anchors
from sdf.models import LocalPEMoE, mlp, parameter_count
from sdf.train import atomic_save, code_version

MESHES = ("thingi-36069", "shapenet-vessel")
BANDS = {"M0":0, "M1":2, "M2":4, "M3":0, "M4":2}
SEED = 4540
ROOT = Path("runs/architecture")
REPORT = Path("reports/architecture")


class Architecture(LocalPEMoE):
    def __init__(self, points, normals, variant):
        super().__init__(points, normals)
        self.global_count = BANDS[variant]
        if variant in ("M3","M4"):
            self.query = mlp([3,24,8])
            self.keys = nn.Parameter(torch.randn(len(points),8)*.15)
            self.correction = mlp([30,46,46,1])

    def logits(self,x):
        scores = self.query(x) @ self.keys.T / math.sqrt(self.keys.shape[-1])
        return scores - F.softplus(self.raw_decay)*(x[:,None]-self.points).square().sum(-1)

    def expert_values(self,x):
        offset = x[:,None]-self.points
        g = self.global_count
        if not g:
            return super().expert_values(x)
        global_phase = x[:,None,:,None]*self.frequencies[:g]
        global_phase = global_phase.expand(-1,len(self.points),-1,-1)
        phase = (torch.cat((global_phase,offset.unsqueeze(-1)*self.frequencies[g:]),-1)
                 if g < 4 else global_phase)
        features = torch.cat((offset,phase.sin().flatten(-2),phase.cos().flatten(-2),
                              self.normals.expand_as(offset)),dim=-1)
        return (offset*self.normals).sum(-1)+self.correction(features).squeeze(-1)


def inputs(mesh):
    row, = [r for r in rows("reports/local_pe_panel/comparison.csv") if r["mesh"]==mesh]
    study = cache_path(mesh,row["data_id"])
    assert digest(study)==row["study_sha256"]==CFG["meshes"][mesh]["study_sha256"]
    with np.load(study) as ar:
        data = {k:ar[k] for k in ("pool","normals","train_x","train_y","val_x","val_y","vertices","faces")}
    idx = anchors(data["pool"],data["normals"],32,"fps",SEED)
    np.testing.assert_array_equal(idx,np.load(Path(row["artifact"])/"anchor_indices.npy"))
    return row,data,idx


def build(data,idx,variant):
    torch.manual_seed(SEED)
    model = Architecture(*(torch.tensor(data[k][idx]) for k in ("pool","normals")),variant)
    assert parameter_count(model)==4188
    return model


@torch.no_grad()
def errors(model,x,y):
    err = (torch.cat([model(v) for v in x.split(256)])-y).abs()
    near = y.abs()<=.03
    if not torch.isfinite(err).all():
        raise ValueError("Invalid prediction")
    return [float(t.mean()) for t in (err,err[near],err[~near])]


def fit(mesh,variant):
    row,data,idx = inputs(mesh)
    model = build(data,idx,variant)
    tx,ty,vx,vy = (torch.from_numpy(data[k]) for k in ("train_x","train_y","val_x","val_y"))
    base = Path(row["artifact"])
    reference = torch.load(base/"checkpoint.pt",weights_only=True)
    out = base if variant=="M0" else ROOT/mesh/variant
    path = out/"checkpoint.pt"
    if variant!="M0":
        out.mkdir(parents=True,exist_ok=True)
        spec = dict(mesh=mesh,variant=variant,study=row["study_sha256"],seed=SEED,
                    source=digest(Path(__file__)),core=code_version(),torch=str(torch.__version__))
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        rng = torch.Generator().manual_seed(SEED+1)
        start,history,best = 0,[],float("inf")
        if path.exists():
            state = torch.load(path,weights_only=True)
            assert state["config"]==spec
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            rng.set_state(state["rng"])
            start,history,best,weights = (state[k] for k in ("step","history","best","best_weights"))
        for step in range(start+1,10001):
            batch = torch.randint(len(tx),(256,),generator=rng)
            loss = F.l1_loss(model(tx[batch]),ty[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step in STEPS:
                score = errors(model,vx,vy)[0]
                if score < best:
                    best = score
                    weights = {k:v.detach().clone() for k,v in model.state_dict().items()}
                history.append(dict(step=step,val_mae=score))
                atomic_save(path,dict(config=spec,step=step,history=history,model=model.state_dict(),
                            opt=opt.state_dict(),rng=rng.get_state(),best=best,best_weights=weights),torch.save)
    state = torch.load(path,weights_only=True)
    assert state["step"]==10000 and torch.equal(state["rng"],reference["rng"])
    assert [h["step"] for h in state["history"]]==STEPS
    best_row = min(state["history"],key=lambda r:r["val_mae"])
    model.load_state_dict(state["best_weights"])
    assert torch.equal(model.points,torch.tensor(data["pool"][idx]))
    mae,near,off = errors(model,vx,vy)
    np.testing.assert_allclose([state["best"],best_row["val_mae"]],mae,rtol=2e-5)
    print(mesh,variant,mae,near,off,flush=True)
    return dict(mesh=mesh,variant=variant,parameters=parameter_count(model),best_step=best_row["step"],
                val_mae=mae,near_val_mae=near,off_val_mae=off,artifact=str(out))


def select():
    torch.set_num_threads(4)
    REPORT.mkdir(exist_ok=True,parents=True)
    fits = []
    for v in BANDS:
        for m in MESHES:
            fits.append(fit(m,v))
            save_csv(REPORT/"validation.csv",fits)
    scores = {(r["mesh"],r["variant"]):r["val_mae"] for r in fits}
    ratios = {v:mean(scores[m,v]/scores[m,"M0"] for m in MESHES) for v in BANDS}
    winner = min(ratios,key=ratios.get)
    save_csv(REPORT/"selection.csv",[dict(variant=v,mean_ratio=ratios[v],selected=v==winner) for v in BANDS])
    print("Selected",winner,flush=True)


if __name__=="__main__":
    select()
