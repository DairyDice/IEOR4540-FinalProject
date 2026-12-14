"""Execute one named, restartable experimental wave on one registered mesh."""
import argparse
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdf.manifest import PROTOCOL, manifest, experiment
from sdf.train import train, atomic_save, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mesh")
    p.add_argument("wave",choices=["core","sampling","sweep","control","gate"])
    args=p.parse_args()
    cfg=json.loads(PROTOCOL.read_text())
    rows=[r for r in manifest(cfg) if r["mesh"]==args.mesh]
    if not rows: p.error("Unknown mesh")
    torch.set_num_threads(4)
    profile="study"
    settings=cfg["profiles"][profile].copy()
    if args.wave=="core":
        rows=[r for r in rows if r["model"]!="efficient" and r["sampling"] in ("none","fps") and r["k"] in (0,cfg["main_k"])]
    elif args.wave=="sampling":
        rows=[r for r in rows if r["sampling"] in ("random","curvature")]
    elif args.wave=="sweep":
        if args.mesh not in cfg["sweep_meshes"]: p.error("Sweep requires a prespecified mesh")
        rows=[r for r in rows if r["model"]=="efficient" or (r["model"]=="modulated" and r["sampling"]=="fps")]
    else:
        # Small validation gate and one accuracy decomposition control outside the formal matrix.
        profile="control"
        if args.wave=="gate": settings["steps"]=500
        models=("efficient_exact","efficient") if args.wave=="gate" else ("efficient_exact",)
        rows=[experiment(args.mesh,kind,cfg["main_k"],"fps",cfg["seed"]) for kind in models]
    for row in rows:
        started = time.time_ns()
        start = time.perf_counter()
        out = train(row,profile,settings,torch.device("cpu"))
        if (out/"metrics.json").stat().st_mtime_ns >= started:
            atomic_save(out/"wall.json",{"invocation_s": time.perf_counter()-start},write_json)


if __name__=="__main__":
    main()
