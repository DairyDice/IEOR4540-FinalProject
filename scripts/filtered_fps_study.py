"""Fit and verify the filtered FPS variant against the Phase 2 baselines."""

import argparse
import csv
import statistics
from pathlib import Path

import torch

from phase1 import CPU, cache_path, save_csv
from phase2 import CFG, REPORT, data_for, verify
from sdf.facing_fps import METHOD, filtered_anchors
from sdf.manifest import experiment
from sdf.train import train


RUNS = Path("runs/filtered_fps")
SEEDS = (CFG["historical_seed"], *CFG["new_seeds"])
METRICS = ("mae", "near_mae", "chamfer")
SURFACE_TOLERANCE = .05


def compare(new_rows, baseline):
    paired = []
    for new in new_rows:
        for method in CFG["methods"]:
            old = baseline[new["seed"], method]
            result = dict(mesh=new["mesh"], seed=new["seed"], comparator=method)
            for metric in METRICS:
                value = new[metric]
                reference = float(old[metric]) if old[metric] else None
                result.update({f"filtered_{metric}": value, f"baseline_{metric}": reference,
                               f"delta_{metric}": value - reference if value is not None and reference is not None else None})
            paired.append(result)
    return paired


def expansion_gate(paired):
    against_curvature = [r for r in paired if r["comparator"] == "curvature"]
    overall = [r["delta_mae"] for r in against_curvature]
    surface_ok = all(
        all(r[f"delta_{m}"] is not None for r in against_curvature)
        and statistics.mean(r[f"filtered_{m}"] for r in against_curvature)
        <= (1 + SURFACE_TOLERANCE) * statistics.mean(r[f"baseline_{m}"] for r in against_curvature)
        for m in ("near_mae", "chamfer")
    )
    return sum(d < 0 for d in overall) >= 2 and statistics.mean(overall) < 0 and surface_ok


def run(mesh):
    with (REPORT / f"{mesh}.csv").open(newline="") as source:
        baseline = {(int(r["seed"]), r["sampling"]): r for r in csv.DictReader(source)}
    expected = {(seed, method) for seed in SEEDS for method in CFG["methods"]}
    if set(baseline) != expected:
        raise ValueError(f"Unexpected Phase 2 matrix for {mesh}")
    inputs = data_for(mesh)
    identity = CFG["meshes"][mesh]["data_id"]
    cache = cache_path(mesh, identity)
    new_rows = []
    for seed in SEEDS:
        row = experiment(mesh, CFG["model"], CFG["k"], METHOD, seed)
        out = train(row, CFG["profile"], CFG["settings"], CPU, study_cache=cache,
                    anchor_fn=filtered_anchors, runs_dir=RUNS)
        result = verify(row, out, inputs, False, anchor_fn=filtered_anchors)
        for method in CFG["methods"]:
            reference = baseline[seed, method]
            for key in ("data_id", "holdout_sha256", "init_sha256", "final_rng_sha256"):
                if result[key] != reference[key]:
                    raise ValueError(f"{key} differs from the matched {method} run for {seed}")
        if result["first_anchor"] != int(baseline[seed, "fps"]["first_anchor"]):
            raise ValueError(f"First anchor differs from the matched FPS run for {seed}")
        result["origin"] = "Filtered FPS follow-up"
        new_rows.append(result)
    paired = compare(new_rows, baseline)
    save_csv(RUNS / f"{mesh}_fits.csv", new_rows)
    save_csv(RUNS / f"{mesh}_paired.csv", paired)
    if mesh == "thingi-36069":
        print("Chair expansion:", "gate met" if expansion_gate(paired) else "gate not met")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", choices=("thingi-36069", "shapenet-chair"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.mesh)
