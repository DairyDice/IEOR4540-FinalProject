"""Aggregate finished runs or estimate a training-only GPU budget from a measured pilot."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdf.manifest import PROTOCOL, manifest
from sdf.train import code_version


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",choices=["smoke","pilot","study"],required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--hourly-rate",type=float)
    args=p.parse_args()
    rows=[]
    for path in sorted((Path("runs")/args.profile).glob("*/metrics.json")):
        cfg=json.loads((path.parent/"config.json").read_text())
        if cfg["device"]!=args.device or cfg["code_sha256"]!=code_version(): continue
        rows.append({**json.loads(path.read_text()),"artifact":str(path.parent),"code_sha256":cfg["code_sha256"],
                     "k":cfg["row"]["k"],"sampling":cfg["row"]["sampling"],"seed":cfg["row"]["seed"],
                     "steps":cfg["config"]["steps"],"data_id":cfg["data_id"],"hardware":cfg["hardware"]})
    if not rows:
        p.error("No completed runs for the current code, profile and device")
    writer=csv.DictWriter(sys.stdout,lineterminator="\n",fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    writer.writeheader()
    writer.writerows(rows)
    if args.hourly_rate is None: return
    if args.device!="cuda" or args.profile!="pilot" or args.hourly_rate<=0:
        p.error("Cost estimate requires CUDA pilot measurements and a positive GPU hourly price")
    if len({r["hardware"] for r in rows})!=1:
        p.error("Use one hardware model for the pilot budget")
    cfg=json.loads(PROTOCOL.read_text())
    total=0.
    for run in manifest(cfg):
        obs=[r for r in rows if r["model"]==run["model"]]
        if not obs: p.error("Missing CUDA pilot for "+run["model"])
        ks=sorted(set(r["k"] for r in obs))
        seconds=[np.median([r["train_seconds"]/r["steps"] for r in obs if r["k"]==k]) for k in ks]
        total+=np.interp(run["k"],ks,seconds)*cfg["profiles"]["study"]["steps"]/3600
    print(f"Training estimate: {total:.2f} GPU-hours, ${total*args.hourly_rate:.2f}. Fixed-hardware median; interpolate budgets and clamp outside measured K. Excludes preprocessing, final evaluation, storage, idle time and retries.",file=sys.stderr)


if __name__=="__main__":
    main()
