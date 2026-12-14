"""Apply the frozen M2 to the remaining eight objects, without selection."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import architecture as arch
import architecture_eval as evaluation
from architecture_check import CHECK
from local_pe_k import PINS, PROTOCOL, load_inputs

OUTPUT = arch.REPORT / "full"
FIRST = (*arch.MESHES,*CHECK)
NEW = [m for m in PROTOCOL["meshes"] if m not in FIRST]
FROZEN = "1c0bcbfffe27eca3c798df86f18fd2d847262d2d209fc363dcc96349b9c4e448"
original_inputs = arch.inputs


def panel_inputs(mesh):
    if mesh not in PINS:
        return original_inputs(mesh)
    # The archived K=32 M0 rows have no local weights. Check FPS prefixes
    # and the minibatch stream against the local K=64 sweep for these two.
    row, = [r for r in arch.rows("reports/local_pe_panel/comparison.csv") if r["mesh"]==mesh]
    _, (data, _, _) = load_inputs(mesh,row["data_id"])
    sweep, = [r for r in arch.rows("reports/local_pe_k/verified.csv")
              if r["mesh"]==mesh and int(r["k"])==64]
    assert sweep["data_id"]==row["data_id"] and int(sweep["seed"])==arch.SEED
    idx = arch.anchors(data["pool"],data["normals"],32,"fps",arch.SEED)
    np.testing.assert_array_equal(idx,np.load(Path(sweep["artifact"])/"anchor_indices.npy")[:32])
    return dict(row,**PINS[mesh],reference=sweep["artifact"]),data,idx


def training_inputs(mesh):
    row,data,idx = panel_inputs(mesh)
    if mesh in PINS:
        row = dict(row,artifact=row["reference"])
    return row,data,idx


def register_pins():
    for row in arch.rows("reports/local_pe_panel/comparison.csv"):
        mesh = row["mesh"]
        pins = PINS[mesh] if mesh in PINS else row
        arch.CFG["meshes"].setdefault(mesh,{k:pins[k] for k in ("study_sha256","holdout_sha256")})


def main():
    torch.set_num_threads(4)
    assert arch.digest(Path(arch.__file__))==FROZEN
    assert [r["variant"] for r in arch.rows(arch.REPORT/"selection.csv") if r["selected"]=="True"]==["M2"]
    assert len(NEW)==8
    OUTPUT.mkdir(exist_ok=True,parents=True)
    register_pins()
    for mesh in NEW:
        row,_,_ = panel_inputs(mesh)
        assert arch.digest(Path("data/cache")/f"holdout-v1-{row['data_id']}-120315.npz")==row["holdout_sha256"]
    print("Verified all eight inputs",flush=True)
    fits = []
    with patch.object(arch,"inputs",training_inputs):
        for mesh in NEW:
            print("Training or checking",mesh,flush=True)
            fits.append(arch.fit(mesh,"M2"))
            arch.save_csv(OUTPUT/"validation.csv",fits)
    with patch.object(evaluation,"inputs",panel_inputs):
        evaluation.evaluate_panel(NEW,("M2",),"M2",fits,OUTPUT)


if __name__=="__main__":
    main()
