"""Independent formal-test stream, generated only after checkpoint selection."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import trimesh
from .data import labels, sample_surface


def formal_queries(data, seed=120315):
    path=Path("data/cache")/f"holdout-v1-{str(data['identity'])}-{seed}.npz"
    if not path.exists():
        rng=np.random.default_rng(seed)
        mesh=trimesh.Trimesh(data["vertices"],data["faces"],process=False)
        size=len(data["test_x"])
        p,_=sample_surface(mesh,size//2,rng)
        x=np.vstack([p+rng.normal(0,.025,p.shape),rng.uniform(-1,1,(size-len(p),3))])
        x=x[rng.permutation(size)].astype("f")
        y=labels(mesh,x)
        with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            np.savez_compressed(tmp,x=x,y=y)
        os.replace(tmp.name,path)
    with np.load(path) as d:
        return d["x"],d["y"]
