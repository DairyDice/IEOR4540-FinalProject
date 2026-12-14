"""Phase 4 matched repeats. One independent process per seed."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from m2_panel import arch, FROZEN, PROTOCOL, PINS
from phase1 import CPU, read, save_csv, cache_path
from phase2 import tensor_digest, STEPS, CFG
from sdf import train as trainer
from sdf.manifest import experiment
from sdf.models import make_model, parameter_count

REPORT = Path("reports/m2_seeds")
ROOT = Path("runs/m2_seeds")
MESHES = PROTOCOL["meshes"]
SEEDS = (4541,4542)
MODELS = ("pe","M2")


def factory(kind,points,normals,seed,features=256):
    if kind=="M2":
        return arch.Architecture(points,normals,"M2")
    if kind=="pe":
        return make_model(kind,points,normals,seed,features)
    raise ValueError(kind)


def paths(mesh):
    row, = [r for r in arch.rows("reports/local_pe_panel/comparison.csv") if r["mesh"]==mesh]
    pins = PINS.get(mesh,row)
    cache = cache_path(mesh,row["data_id"])
    hold = cache.parent/f"holdout-v1-{row['data_id']}-120315.npz"
    assert arch.digest(cache)==pins["study_sha256"]
    assert arch.digest(hold)==pins["holdout_sha256"]
    return cache,hold,row["data_id"]


def spec(mesh,seed,kind):
    return experiment(mesh,kind,32 if kind=="M2" else 0,"fps" if kind=="M2" else "none",seed)


def run(seed):
    torch.set_num_threads(4)
    assert arch.digest(Path(arch.__file__))==FROZEN
    assert CFG["settings"]==dict(data="study",steps=10000,batch=256,lr=.001,resolution=65,
                                  interval=250,holdout_seed=120315,features=256,chamfer_seed=4540)
    for m in MESHES:
        paths(m)
    for mesh in MESHES:
        cache,hold,identity = paths(mesh)
        old = torch.load(arch.ROOT/mesh/"M2"/"checkpoint.pt",weights_only=True)
        assert old["config"]["core"]==trainer.code_version() and old["config"]["source"]==FROZEN
        for kind in MODELS:
            row = spec(mesh,seed,kind)
            print("Starting",row["id"],flush=True)
            with patch.object(trainer,"make_model",factory):
                out = trainer.train(row,CFG["profile"],CFG["settings"],CPU,study_cache=cache,runs_dir=ROOT)
            assert read(out/"config.json")["data_id"]==identity
            print("Completed",row["id"],read(out/"metrics.json")["mae"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    run(parser.parse_args().seed)
