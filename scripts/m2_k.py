"""Train the six additional frozen M2 fits for the preselected K sweep."""
from pathlib import Path
from unittest.mock import patch

import torch

from local_pe_k import MESHES, KS, SEED
from m2_seeds import CFG, CPU, FROZEN, arch, experiment, factory, paths, read, trainer

ROOT = Path("runs/m2_k")
REPORT = Path("reports/m2_k")


def check_reference(mesh):
    assert arch.digest(Path(arch.__file__)) == FROZEN
    assert SEED == 4540 and KS == [16,32,64,128]
    assert CFG["settings"] == dict(data="study",steps=10000,batch=256,lr=.001,resolution=65,
                                   interval=250,holdout_seed=120315,features=256,chamfer_seed=4540)
    cache,holdout,identity = paths(mesh)
    old = torch.load(arch.ROOT/mesh/"M2"/"checkpoint.pt",weights_only=True)
    spec = old["config"]
    assert spec["mesh"]==mesh and spec["variant"]=="M2" and spec["seed"]==SEED
    assert spec["source"]==FROZEN and spec["core"]==trainer.code_version()
    assert spec["study"]==arch.digest(cache) and old["step"]==10000
    return cache,holdout,identity,old


def run():
    torch.set_num_threads(4)
    refs = {m:check_reference(m) for m in MESHES}
    for k in KS:
        if k==32:
            continue
        for m in MESHES:
            cache,_,identity,_ = refs[m]
            row = experiment(m,"M2",k,"fps",SEED)
            print("Starting",row["id"],flush=True)
            with patch.object(trainer,"make_model",factory):
                out = trainer.train(row,CFG["profile"],CFG["settings"],CPU,study_cache=cache,runs_dir=ROOT)
            assert read(out/"config.json")["data_id"]==identity
            print("Completed",row["id"],read(out/"metrics.json")["mae"],flush=True)


if __name__=="__main__":
    run()
