"""Evaluate the two archived exact-separable controls on their V1 holdouts."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from phase1 import CFG, REPORT, cache_path, model_at, read, save_csv
from sdf.data import anchors
from sdf.evaluate import evaluate


def inputs_for(mesh, rows):
    control, = [r for r in rows if r["model"] == "efficient_exact"]
    study = cache_path(mesh, control["data_id"])
    holdout = study.with_name(f"holdout-v1-{control['data_id']}-{CFG['settings']['holdout_seed']}.npz")
    return Path(control["artifact"]), study, holdout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_control(mesh, rows, paths, out):
    control, = [r for r in rows if r["model"] == "efficient_exact"]
    checkpoint, study, holdout = paths
    spec = read(checkpoint / "config.json")
    row = spec["row"]
    settings = CFG["settings"]
    expected = (mesh, "efficient_exact", CFG["k"], "fps", CFG["seed"])
    actual = tuple(row[k] for k in ("mesh", "model", "k", "sampling", "seed"))
    if actual != expected or spec["config"] != settings or spec["code_sha256"] != control["source"]:
        raise ValueError(f"Checkpoint configuration differs from the archived control: {checkpoint}")

    hashes = {"study_sha256": digest(study), "holdout_sha256": digest(holdout)}
    pinned = read(Path("configs/v2_phase2.json"))["meshes"].get(mesh, {})
    for key, value in hashes.items():
        if key in pinned and pinned[key] != value:
            raise ValueError(f"{mesh} {key} differs from the frozen file hash")
    with np.load(study) as archive:
        data = {key: archive[key] for key in ("identity", "vertices", "faces", "pool", "normals")}
    with np.load(holdout) as archive:
        data.update(test_x=archive["x"], test_y=archive["y"])
    if str(data["identity"]) != spec["data_id"] or spec["data_id"] != control["data_id"]:
        raise ValueError(f"Study cache and checkpoint identities differ for {mesh}")
    if data["test_x"].shape != (8192, 3) or data["test_y"].shape != (8192,):
        raise ValueError(f"Unexpected holdout dimensions for {mesh}")

    model = model_at(checkpoint)
    index = anchors(data["pool"], data["normals"], CFG["k"], "fps", CFG["seed"])
    if not np.array_equal(model.points.numpy(), data["pool"][index]) or not np.array_equal(
        model.normals.numpy(), data["normals"][index]
    ):
        raise ValueError(f"Saved anchors differ from the archived FPS setup for {mesh}")
    if read(checkpoint / "metrics.json")["best_val_mae"] != float(control["validation_mae"]):
        raise ValueError(f"Best validation MAE differs from the archived control for {mesh}")

    out.mkdir()
    result = evaluate(model, data, out, settings["resolution"], row["seed"])
    comparison = []
    for record in rows:
        values = {name: record[name] for name in ("evaluation_mae", "near_mae", "chamfer")}
        if record["model"] == "efficient_exact":
            values.update(evaluation_mae=result["mae"], near_mae=result["near_mae"], chamfer=result["chamfer"])
        comparison.append(dict(mesh=mesh, k=CFG["k"], model=record["model"], features=record["features"],
                               parameters=record["parameters"], validation_mae=record["validation_mae"],
                               **values, data_id=record["data_id"], **hashes, artifact=record["artifact"]))
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=CFG["meshes"], help="Evaluate one object instead of both")
    parser.add_argument("--output", type=Path, default=Path("runs/exact_separable_holdout"))
    args = parser.parse_args()
    with (REPORT / "matched_results.csv").open(newline="") as file:
        records = list(csv.DictReader(file))
    jobs = []
    missing = []
    for mesh in [args.mesh] if args.mesh else CFG["meshes"]:
        rows = [r for r in records if r["mesh"] == mesh and (
            r["model"] in ("modulated", "efficient_exact") or (r["model"] == "efficient" and r["features"] == "256")
        )]
        checkpoint, study, holdout = inputs_for(mesh, rows)
        files = [checkpoint / name for name in ("checkpoint.pt", "config.json", "metrics.json")]
        missing.extend(p for p in [*files, study, holdout] if not p.is_file())
        jobs.append((mesh, rows, (checkpoint, study, holdout)))
    if missing:
        parser.error("restore the archived assets first:\n  " + "\n  ".join(map(str, missing)))
    if args.output.exists():
        parser.error(f"choose a new output directory: {args.output}")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    comparison = []
    for mesh, rows, paths in jobs:
        comparison.extend(evaluate_control(mesh, rows, paths, args.output / mesh))
    save_csv(args.output / "comparison.csv", comparison)
    print(args.output / "comparison.csv")


if __name__ == "__main__":
    main()
