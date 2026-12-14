"""Frozen-weight kernel diagnostics using validation only. No fitting or test evaluation."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdf.models import EfficientMoE, orthogonal_gaussian


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    pilot,=Path("runs/pilot").glob("thingi-40443_efficient_32_*")
    cfg=json.loads((pilot/"config.json").read_text())
    with np.load(Path("data/cache")/("thingi-40443-study-"+cfg["data_id"][:12]+".npz")) as data:
        idx=np.load(pilot/"anchor_indices.npy")
        points=torch.tensor(data["pool"])
        normals=torch.tensor(data["normals"])
        x=torch.tensor(data["val_x"][:512])
    state=torch.load(pilot/"checkpoint.pt",weights_only=True)["best_weights"]
    old=EfficientMoE(points[idx],normals[idx],4540,contextual=False)
    old.load_state_dict(state)
    records=[]
    exact=old.explicit(x,True)
    for seed in (4540,4541,4542):
        for features in (32,64,128,256,512):
            old.omega=orthogonal_gaussian(20,features,seed)
            pred=old(x)
            explicit=torch.cat([old.explicit(q) for q in x.split(32)])
            residual=(pred-exact).abs()
            records.append(dict(case="frozen_pilot",k=32,features=features,seed=seed,
                                exact_output_mae=residual.mean().item(),exact_output_p95=torch.quantile(residual,.95).item(),
                                cache_max_error=(pred-explicit).abs().max().item()))
    for k in (16,32,64,128):
        torch.manual_seed(4540)
        model=EfficientMoE(points[:k],normals[:k],4540)
        q,u=model.query_components(x)
        keys,v=model.key_components()
        decay=torch.nn.functional.softplus(model.raw_decay)
        direct=model.query(x)@model.keys.T/4-decay*torch.cdist(x,model.points).square()
        err=((q@keys.T).softmax(1)-direct.softmax(1)).abs().max()
        assert err<1e-5
        for scale in (1.,20.):
            # Large query inputs probe representable but very small unnormalized kernels.
            query=x[:64]*scale
            got=model(query)
            reference=model.double().explicit(query.double())
            difference=(got.double()-reference).abs().max().item()
            assert torch.isfinite(got).all() and difference<5e-4,(k,scale,difference)
            model.float()
            records.append(dict(case=f"controlled_scale_{scale:g}",k=k,features=64,seed=4540,
                                cache_max_error=difference,augmented_weight_max_error=err.item()))
    assert max(r["cache_max_error"] for r in records if r["case"]=="frozen_pilot")<2e-5
    out=Path("reports/favor_checks.csv")
    with out.with_suffix(".tmp").open("w") as f:
        w=csv.DictWriter(f,sorted(set().union(*(r.keys() for r in records))),lineterminator="\n")
        w.writeheader();w.writerows(records)
    out.with_suffix(".tmp").replace(out)
    print("Verified",len(records),"frozen and controlled cases")


if __name__=="__main__":
    main()
