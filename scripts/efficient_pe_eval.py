"""Verify saved models and time amortized FP32 inference."""
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

import efficient_pe as pilot
import m2_cost as cost
from m2_seeds import arch, FROZEN, read, save_csv, parameter_count, trainer


def restore(mesh, kind, identity, ref, module=pilot, seed=pilot.SEED, root=None):
    row = pilot.experiment(mesh, kind, 32, "fps", seed)
    out, = [p for p in ((root or module.ROOT)/pilot.CFG["profile"]).glob(row["id"]+"_*")
            if read(p/"config.json")["config"] == module.settings()
            and read(p/"config.json")["code_sha256"] == trainer.code_version()]
    cfg = read(out/"config.json")
    assert cfg["row"] == row and cfg["data_id"] == identity
    state = torch.load(out/"checkpoint.pt", weights_only=True)
    assert state["step"] == 10000
    net = module.factory(kind, ref.points.clone(), ref.normals.clone(), seed)
    net.load_state_dict(state["best_weights"])
    assert torch.equal(net.points, ref.points) and torch.equal(net.normals, ref.normals)
    return net.eval(), out


def prepare(net):
    build = net.key_components if net.exact_only else net.cache
    samples = []
    for i in range(35):
        start = time.perf_counter_ns()
        cache = build()
        if i >= 5:
            samples.append((time.perf_counter_ns()-start)/1e6)
    def query(x):
        if not net.exact_only:
            return net.predict_cached(x, cache)
        keys, values = cache
        q, u = net.query_components(x)
        return ((q @ keys.T).softmax(1) * (u @ values.T)).sum(1)
    return query, median(samples), sum(t.numel()*t.element_size() for t in cache)


@torch.inference_mode()
def main(decoder=False, check_meshes=None, report_dir=None, seed_roots=None):
    roots = {pilot.SEED: None} if seed_roots is None else seed_roots
    meshes = pilot.MESHES if check_meshes is None else check_meshes
    assert check_meshes is None or decoder
    if decoder:
        import efficient_decoder as variant
        report = variant.REPORT
        variants = {"favor_pe": pilot, variant.KIND: variant}
        if check_meshes is not None:
            report = report_dir if report_dir is not None else report / "check"
            variants = {variant.KIND: variant}
    else:
        report = pilot.REPORT
        variants = dict.fromkeys(pilot.KINDS, pilot)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert arch.digest(Path(arch.__file__)) == FROZEN
    report.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(pilot.SEED)
    results, blocks = [], []
    for mesh, seed, k, pe, m2, pea, m2a in cost.cases():
        if mesh not in meshes or seed not in roots or k != 32:
            continue
        tag = dict(mesh=mesh, seed=seed) if seed_roots is not None else dict(mesh=mesh)
        data, hold, identity = pilot.paths(mesh)
        with np.load(data) as d, np.load(hold) as h:
            val = torch.tensor(d["val_x"])
            x, y = torch.tensor(h["x"]), torch.tensor(h["y"])
        ref = cost.load("M2", m2, seed, k)
        models = {"pe": (cost.load("pe", pe, seed, k), Path(pe)), "M2": (ref, Path(m2))}
        for kind, module in variants.items():
            models[kind] = restore(mesh, kind, identity, ref, module, seed, roots[seed])
        queries = {}
        for kind, (net, out) in models.items():
            metrics = read(out/"metrics.json")
            build, size, diff = 0, 0, None
            if kind in variants:
                query, build, size = prepare(net)
                diff = max(float((query(b)-net.explicit(b, net.exact_only)).abs().max())
                           for b in x.split(128))
                assert diff < 2e-5
                # Count query-side linear weights and attention/tangent products.
                dense = sum(layer.weight.numel() for name, layer in net.named_modules()
                            if isinstance(layer, torch.nn.Linear) and not name.startswith("context."))
                if decoder and kind == variant.KIND:
                    macs = dense + 32*len(net.omega) + 3
                else:
                    macs = dense + (41*k if net.exact_only else 40*len(net.omega)+20)
            else:
                query = net
                macs = cost.cost(net, k if kind == "M2" else 0)["dot_macs"]
                np.testing.assert_allclose(metrics["mae"], pea if kind == "pe" else m2a, atol=1e-8)
            queries[kind] = query
            errors = (cost.predict(query, x.split(256))-y).abs()
            mae, near = float(errors.mean()), float(errors[y.abs() <= .03].mean())
            np.testing.assert_allclose([mae, near], [metrics["mae"], metrics["near_mae"]], atol=2e-8)
            results.append(dict(**tag, model=kind, mae=mae, near_mae=near,
                                chamfer=metrics["chamfer"], parameters=parameter_count(net),
                                dot_macs=macs, build_ms=build, cache_bytes=size,
                                max_cache_error=diff, artifact=str(out)))
        samples = cost.benchmark(queries, val, rng)
        blocks.extend(dict(**tag, **r) for r in samples)
        for r in results:
            if all(r[key] == value for key, value in tag.items()):
                for n in cost.MODES:
                    r[f"ms_{n}"] = median(b["ms"] for b in samples
                                          if b["queries"] == n and b["model"] == r["model"])
    assert len(results) == len(roots)*len(meshes)*(2+len(variants))
    save_csv(report/"models.csv", results)
    save_csv(report/"timings.csv", blocks)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", action="store_true")
    main(parser.parse_args().decoder)
