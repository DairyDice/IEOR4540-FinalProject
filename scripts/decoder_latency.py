"""Random-weight, matched K sweep. No training or holdout scoring."""
import json
import platform
from functools import partial
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import torch

from decoder_check import base, decoder, check, FROZEN, CORE
import m2_cost as cost

KS = (16, 32, 64, 128, 256, 512)
MESHES = ("thingi-40443", "shapenet-chair")
REPORT = decoder.REPORT / "latency_k"


def networks(points, normals, seed):
    # Share all K-independent weights and truncate only keys and anchor buffers.
    torch.manual_seed(seed)
    templates = [cost.factory("M2", points, normals, seed),
                 decoder.factory(decoder.KIND, points, normals, seed)]
    for k in KS:
        nets = [cost.factory("M2", points[:k], normals[:k], seed),
                decoder.factory(decoder.KIND, points[:k], normals[:k], seed)]
        for net, template in zip(nets, templates):
            net.load_state_dict({key: t[:k] if key in ("keys", "points", "normals") else t
                                 for key, t in template.state_dict().items()})
            net.eval()
        yield k, *nets


def time_build(builders, rng):
    for build in builders.values():
        for _ in range(10):
            build()
    for block in range(cost.BLOCKS):
        for order, k in enumerate(rng.permutation(KS)):
            build = builders[k]
            start = perf_counter_ns()
            for _ in range(20):
                build()
            ms = (perf_counter_ns()-start)/2e7
            yield dict(k=int(k), model="build", queries=0, chunk=0, block=block,
                       order=order, calls=20, ms=ms)


def summarize(rows, meshes=MESHES):
    detail, summary = [], []
    for k in KS:
        for mesh in meshes:
            r = dict(mesh=mesh, k=k)
            for model, sizes in (("build", [0]), ("M2", cost.MODES), ("cached", cost.MODES)):
                for n in sizes:
                    samples = [b for b in rows if (b["mesh"], b["k"], b["model"], b["queries"])
                               == (mesh, k, model, n)]
                    assert sorted(b["block"] for b in samples) == list(range(cost.BLOCKS))
                    assert all(np.isfinite(b["ms"]) and b["ms"] > 0 for b in samples)
                    key = "build_ms" if not n else f"{model}_{n}_ms"
                    r[key] = median(b["ms"] for b in samples)
            detail.append(r)
        avg = {key:mean(d[key] for d in detail if d["k"] == k) for key in r if key != "mesh"}
        for n in cost.MODES:
            avg[f"speedup_{n}"] = avg[f"M2_{n}_ms"]/avg[f"cached_{n}_ms"]
        summary.append(avg)
    return detail, summary


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    check()
    assert base.arch.digest(cost.Path(cost.arch.__file__)) == cost.FROZEN
    REPORT.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(base.SEED)
    rows, checks = [], []
    for mesh in MESHES:
        study, _, identity = base.paths(mesh)
        with np.load(study) as data:
            pool, normals = data["pool"], data["normals"]
            idx = base.arch.anchors(pool, normals, max(KS), "fps", base.SEED)
            p, n = torch.tensor(pool[idx]), torch.tensor(normals[idx])
            x = torch.tensor(data["val_x"]).contiguous()
        assert x.shape == (8192, 3) and x.dtype == torch.float32
        queries, builders = {}, {}
        for k, m2, net in networks(p, n, base.SEED):
            cache = net.cache()
            assert [tuple(t.shape) for t in cache] == [(256, 12), (256,)]
            cached = partial(net.predict_cached, cache=cache)
            error = float((cached(x[:32])-net.explicit(x[:32])).abs().max())
            assert error < 2e-5 and torch.isfinite(m2(x[:32])).all()
            queries[f"M2_{k}"] = m2
            queries[f"cached_{k}"] = cached
            builders[k] = net.cache
            checks.append(dict(mesh=mesh, k=k, data_id=identity, max_abs=error,
                               cache_bytes=sum(t.numel()*t.element_size() for t in cache),
                               m2_params=cost.parameter_count(m2), decoder_params=cost.parameter_count(net)))
        rows.extend(dict(mesh=mesh, **b) for b in time_build(builders, rng))
        print("Timing", mesh, flush=True)
        for b in cost.benchmark(queries, x, rng):
            model, k = b.pop("model").split("_")
            rows.append(dict(mesh=mesh, k=int(k), model=model, **b))
    detail, summary = summarize(rows)
    for name, table in (("blocks", rows), ("checks", checks), ("per_mesh", detail), ("summary", summary)):
        cost.save_csv(REPORT/f"{name}.csv", table)
    metadata = dict(torch=str(torch.__version__), platform=platform.platform(), cpu_threads=4,
                    interop_threads=1, seed=base.SEED, weights="random", features=256,
                    blocks=cost.BLOCKS, warmups_calls=cost.MODES, decoder=FROZEN, core=CORE, m2=cost.FROZEN)
    (REPORT/"protocol.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    run()
