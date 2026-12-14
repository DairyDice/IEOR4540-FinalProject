"""Change only FAVOR+ features on the trained contextual clip model, using validation queries."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdf.models import EfficientMoE, orthogonal_gaussian


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    candidate,=Path("runs/study").glob("thingi-40443_efficient_32_*/metrics.json")
    out=candidate.parent
    cfg=json.loads((out/"config.json").read_text())
    cache=Path("data/cache")/("thingi-40443-study-"+cfg["data_id"][:12]+".npz")
    with np.load(cache) as d:
        idx=np.load(out/"anchor_indices.npy")
        model=EfficientMoE(torch.tensor(d["pool"][idx]),torch.tensor(d["normals"][idx]),4540,cfg["config"]["features"])
        x=torch.tensor(d["val_x"][:512]); y=torch.tensor(d["val_y"][:512])
    model.load_state_dict(torch.load(out/"checkpoint.pt",weights_only=True)["best_weights"])
    model.eval()
    exact=model.explicit(x,True)
    records=[]
    for width in (32,64,128,256,512):
        for seed in (4540,4541,4542):
            model.omega=orthogonal_gaussian(20,width,seed)
            fast=model(x)
            direct=torch.cat([model.explicit(q) for q in x.split(32)])
            residual=(fast-exact).abs()
            rec=dict(features=width,projection_seed=seed,trained_map=(width==cfg["config"]["features"] and seed==4540),
                     fixed_weights_exact_gap=residual.mean().item(),p95_gap=torch.quantile(residual,.95).item(),
                     exact_sdf_mae=(exact-y).abs().mean().item(),favor_sdf_mae=(fast-y).abs().mean().item(),
                     cached_max_abs=(fast-direct).abs().max().item(),source=str(out))
            assert rec["cached_max_abs"]<5e-5
            records.append(rec)
    path=Path("reports/contextual_favor.csv")
    with path.with_suffix(".tmp").open("w") as f:
        writer=csv.DictWriter(f,list(records[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(records)
    path.with_suffix(".tmp").replace(path)
    print(next(r for r in records if r["trained_map"]))


if __name__=="__main__":
    main()
