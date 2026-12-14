"""Evaluate the existing Local PE correction on the tube across Phase 2 seeds."""

import csv
from pathlib import Path

import numpy as np
import torch

from phase1 import CPU, cache_path, save_csv
from phase2 import CFG, REPORT, data_for, tensor_digest, verify
from sdf.manifest import experiment
from sdf.models import make_model
from sdf.train import train


MESH = "thingi-36069"
RUNS = Path("runs/local_pe_tube")
SEEDS = (CFG["historical_seed"], *CFG["new_seeds"])
METRICS = ("mae", "near_mae", "chamfer")


def verify_pair(result, baseline, data):
    for key in ("data_id", "holdout_sha256", "final_rng_sha256"):
        if result[key] != baseline[key]:
            raise ValueError(f"{key} differs for seed {result['seed']}")
    anchors_path = Path("anchor_indices.npy")
    index = np.load(Path(result["artifact"]) / anchors_path)
    original_index = np.load(Path(baseline["artifact"]) / anchors_path)
    np.testing.assert_array_equal(index, original_index)

    points, normals = (torch.from_numpy(data[field][index]) for field in ("pool", "normals"))
    seed = result["seed"]
    torch.manual_seed(seed)
    original = make_model("modulated", points, normals, seed)
    torch.manual_seed(seed)
    encoded = make_model("modulated_pe", points, normals, seed)
    assert tensor_digest(original.parameters()) == baseline["init_sha256"]
    assert tensor_digest(encoded.parameters()) == result["init_sha256"]
    encoded_parameters = dict(encoded.named_parameters())
    for name, param in original.named_parameters():
        if not name.startswith("correction."):
            torch.testing.assert_close(param, encoded_parameters[name], rtol=0, atol=0)


def main():
    torch.set_num_threads(4)
    with (REPORT / f"{MESH}.csv").open(newline="") as source:
        baseline = {int(row["seed"]): row for row in csv.DictReader(source) if row["sampling"] == "fps"}
    if set(baseline) != set(SEEDS):
        raise ValueError("The archived tube FPS baseline must contain all three Phase 2 seeds")
    inputs = data_for(MESH)
    cache = cache_path(MESH, CFG["meshes"][MESH]["data_id"])
    fits, comparisons = [], []
    for seed in SEEDS:
        row = experiment(MESH, "modulated_pe", CFG["k"], "fps", seed)
        out = train(row, CFG["profile"], CFG["settings"], CPU, study_cache=cache, runs_dir=RUNS)
        result = verify(row, out, inputs, False)
        verify_pair(result, baseline[seed], inputs[0])
        result["origin"] = "Local PE follow-up"
        fits.append(result)
        comparison = dict(mesh=MESH, seed=seed, k=CFG["k"], sampling="fps",
                          local_pe_artifact=str(out), baseline_artifact=baseline[seed]["artifact"])
        for metric in METRICS:
            original = float(baseline[seed][metric]) if baseline[seed][metric] else None
            encoded = result[metric]
            comparison[f"baseline_{metric}"] = original
            comparison[f"local_pe_{metric}"] = encoded
            comparison[f"delta_{metric}"] = encoded - original if encoded is not None and original is not None else None
        comparisons.append(comparison)
        print(f"Verified Local PE and matched archive for seed {seed}", flush=True)
    save_csv(RUNS / "fits.csv", fits)
    save_csv(RUNS / "comparison.csv", comparisons)


if __name__ == "__main__":
    main()
