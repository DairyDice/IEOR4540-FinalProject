"""Verify the 36 paired fits and compare cached inference at the frozen budget."""
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

import efficient_pe_eval as evaluation
from decoder_seeds import base, decoder, frozen, MESHES, REPORT, ROOT, SEEDS
from decoder_summary import aggregate, METRICS
from m2_seeds import arch, save_csv, tensor_digest, STEPS
from sdf.data import sample_surface

ROOTS = {4540: decoder.ROOT, **{s: ROOT for s in SEEDS}}


@torch.inference_mode()
def verify(mesh, seed, expected_rng):
    study, holdout, identity = base.paths(mesh)
    row = base.experiment(mesh, decoder.KIND, 32, "fps", seed)
    out, = [p.parent for p in (ROOTS[seed]/base.CFG["profile"]).glob(row["id"]+"_*/metrics.json")]
    cfg, metrics = (base.read(out/f"{key}.json") for key in ("config", "metrics"))
    assert cfg["config"] == decoder.settings() and cfg["code_sha256"] == frozen.CORE
    assert cfg["data_id"] == identity and cfg["row"] == row
    state = torch.load(out/"checkpoint.pt", weights_only=True)
    assert state["step"] == 10000 and [r["step"] for r in state["history"]] == STEPS
    best = min(state["history"], key=lambda r:r["val_mae"])
    assert best["val_mae"] == state["best"] == metrics["best_val_mae"]
    rng = tensor_digest([state["rng"]])
    if seed in SEEDS:
        assert rng == expected_rng[mesh, seed, "M2"] == expected_rng[mesh, seed, "pe"]
    with np.load(study) as d, np.load(holdout) as h:
        idx = arch.anchors(d["pool"], d["normals"], 32, "fps", seed)
        np.testing.assert_array_equal(idx, np.load(out/"anchor_indices.npy"))
        p, n = (torch.tensor(d[key][idx]) for key in ("pool","normals"))
        net = decoder.factory(decoder.KIND, p.clone(), n.clone(), seed)
        omega = net.omega.clone()
        net.load_state_dict(state["best_weights"])
        assert torch.equal(net.points, p) and torch.equal(net.normals, n)
        assert torch.equal(net.omega, omega) and metrics["parameters"] == 4261
        net.eval()
        cache = net.cache()
        def query(x):
            return net.predict_cached(x, cache)
        val = arch.errors(query, torch.tensor(d["val_x"]), torch.tensor(d["val_y"]))[0]
        mae, near, off = arch.errors(query, torch.tensor(h["x"]), torch.tensor(h["y"]))
        np.testing.assert_allclose([val, mae, near], [state["best"], metrics["mae"], metrics["near_mae"]],
                                   atol=2e-8, rtol=2e-5)
        ref = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
    surface = trimesh.load_mesh(out/"surface.ply", process=False)
    a, _ = sample_surface(ref, 4096, np.random.default_rng(4551))
    b, _ = sample_surface(surface, 4096, np.random.default_rng(4552))
    chamfer = (cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2
    np.testing.assert_allclose(chamfer, metrics["chamfer"], atol=1e-7, rtol=2e-5)
    return dict(mesh=mesh, seed=seed, best_step=best["step"], val_mae=val, mae=mae, near_mae=near,
                off_mae=off, chamfer=chamfer, rng_sha256=rng, data_id=identity, artifact=str(out))


def reference_rng():
    return {(r["mesh"], int(r["seed"]), r["model"]):r["rng_sha256"]
            for r in arch.rows("reports/m2_seeds/verified.csv")}


def comparisons(measured, original):
    lookup = {(r["mesh"], int(r["seed"]), r["model"]):r for r in measured}
    assert len(lookup) == len(measured) == 108
    assert {(r["mesh"], int(r["seed"])) for r in original} == {
        (m, s) for m in MESHES for s in ROOTS} and len(original) == 36
    rows = []
    for ref in original:
        mesh, seed = ref["mesh"], int(ref["seed"])
        row = dict(mesh=mesh, seed=seed, name=ref["name"], stage=ref["stage"])
        for short, key in [("pe","pe"), ("m2","M2"), ("decoder","favor_decoder")]:
            for metric in METRICS:
                value = float(lookup[mesh, seed, key][metric])
                assert np.isfinite(value) and value > 0
                row[short+"_"+metric] = value
                if metric in METRICS[:3] and (short == "m2" or (short == "pe" and seed in SEEDS)):
                    np.testing.assert_allclose(value, float(ref[short+"_"+metric]), atol=2e-8, rtol=2e-5)
        for metric in METRICS[:3]:
            row["archived_"+metric] = float(ref["pe_"+metric])
        for model in ("pe","m2"):
            row["gain_pct_vs_"+model] = 100*(1-row["decoder_mae"]/row[model+"_mae"])
        row["speedup_8192_vs_m2"] = row["m2_ms_8192"]/row["decoder_ms_8192"]
        rows.append(row)
    return rows


def summaries(rows):
    groups = {str(s): [r for r in rows if r["seed"] == s] for s in ROOTS}
    groups["repeats"] = [r for r in rows if r["seed"] in SEEDS]
    groups["all"] = rows
    groups["post_freeze"] = [r for r in rows if r["stage"] != "screen"]
    stats = [aggregate(panel, metric, name) for name, panel in groups.items() for metric in METRICS]
    by_mesh = []
    for mesh in MESHES:
        panel = [r for r in rows if r["mesh"] == mesh]
        assert len(panel) == 3
        result = aggregate(panel, "mae", mesh)
        result["name"] = panel[0]["name"]
        by_mesh.append(result)
    sensitivity = [aggregate([r for r in rows if r["mesh"] != m], "mae", m) for m in MESHES]
    return stats, by_mesh, sensitivity


def summarize():
    rows = comparisons(arch.rows(REPORT/"models.csv"), arch.rows("reports/m2_seeds/pairs.csv"))
    stats, by_mesh, sensitivity = summaries(rows)
    for name, table in [("pairs", rows), ("summary", stats), ("by_mesh", by_mesh),
                        ("leave_one_out", sensitivity)]:
        save_csv(REPORT/f"{name}.csv", table)
    for r in stats:
        if r["metric"] == "mae":
            print(r, flush=True)


if __name__ == "__main__":
    frozen.check()
    REPORT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rng = reference_rng()
    verified = [verify(m, s, rng) for s in ROOTS for m in MESHES]
    assert len({r["rng_sha256"] for r in verified}) == 3
    save_csv(REPORT/"verified.csv", verified)
    print("Verified 36 decoder checkpoints. Timing all 108 models.", flush=True)
    evaluation.main(decoder=True, check_meshes=MESHES, report_dir=REPORT, seed_roots=ROOTS)
    summarize()
