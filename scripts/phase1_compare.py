"""Assemble matched follow-up measurements against the frozen V1 references."""
import csv
from pathlib import Path

import numpy as np
from phase1 import CFG, REPORT, model_at, read, reference, save_csv


def main():
    with (REPORT/"new_fits.csv").open() as stream:
        new=list(csv.DictReader(stream))
    assert len(new)==9
    rows=[]
    def add(out,version):
        spec=read(out/"config.json")
        result=read(out/"metrics.json")
        r=spec["row"]
        rows.append(dict(mesh=r["mesh"],model=r["model"],features=spec["config"]["features"] if r["model"]=="efficient" else "",
                         version=version,parameters=result["parameters"],validation_mae=result["best_val_mae"],
                         evaluation_mae=result.get("mae"),near_mae=result.get("near_mae"),chamfer=result.get("chamfer"),
                         data_id=spec["data_id"],source=spec["code_sha256"],artifact=str(out)))
    for mesh in CFG["meshes"]:
        for model,k,sampling in [("pe",0,"none"),("modulated",32,"fps"),("efficient",32,"fps")]:
            add(reference(mesh,model,k,sampling),"V1 formal")
        for r in new:
            if r["mesh"]==mesh:
                add(Path(r["artifact"]),"V2")
    control=Path(CFG["clip_control"])
    spec=read(control/"config.json")
    clip=reference(CFG["meshes"][0],"modulated",32)
    assert spec["data_id"]==read(clip/"config.json")["data_id"] and spec["code_sha256"]==CFG["v1_source"]
    assert spec["config"]==CFG["settings"] and spec["row"]["model"]=="efficient_exact"
    assert np.array_equal(np.load(control/"anchor_indices.npy"),np.load(clip/"anchor_indices.npy"))
    model_at(control)
    add(control,"V1 validation control")
    assert len(rows)==16
    for mesh in CFG["meshes"]:
        assert len({r["data_id"] for r in rows if r["mesh"]==mesh})==1
    save_csv(REPORT/"matched_results.csv",sorted(rows,key=lambda r:(r["mesh"],r["model"],r["features"])))


if __name__=="__main__":
    main()
