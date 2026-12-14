import time
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh

from .data import labels, sample_surface
from .models import EfficientMoE


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def timed(fn, device, repeats):
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - start)*1000)
    return float(np.median(times))


@torch.inference_mode()
def evaluate(model, data, out, resolution, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eval_start = time.perf_counter()
    model.eval()
    device = next(model.parameters()).device
    test = torch.as_tensor(data["test_x"], device=device)
    results = {}
    if isinstance(model, EfficientMoE) and not model.exact_only:
        cache = model.cache()
        query = lambda x: model.predict_cached(x, cache)
        sample = test[:128]
        results["cache_build_ms"] = timed(model.cache, device, 10)
        results["cache_explicit_max_abs"] = float((query(sample)-model.explicit(sample)).abs().max())
        results["favor_exact_softmax_mae"] = float((query(sample)-model.explicit(sample, True)).abs().mean())
        results["explicit_batch_ms"] = timed(lambda: model.explicit(sample), device, 20)
    else:
        query = model
    for batch in (1, 128):
        results[f"latency_batch{batch}_ms"] = timed(lambda: query(test[:batch]), device, 20)
    pred = torch.cat([query(q) for q in test.split(256)]).cpu().numpy()
    errors = np.abs(pred-data["test_y"])
    near = np.abs(data["test_y"]) <= .03
    results.update(mae=float(errors.mean()), near_mae=float(errors[near].mean()), near_count=int(near.sum()))
    sync(device)
    reconstruction_start = time.perf_counter()
    grid = np.linspace(-1, 1, resolution, dtype="f")
    xyz = np.stack(np.meshgrid(grid,grid,grid,indexing="ij"),axis=-1)
    coords = torch.as_tensor(xyz.reshape(-1,3), device=device)
    field = torch.cat([query(q) for q in coords.split(256)]).cpu().numpy().reshape(xyz.shape[:-1])
    if not np.isfinite(field).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    ref = trimesh.Trimesh(vertices=data["vertices"], faces=data["faces"], process=False)
    results["chamfer"] = None
    if field.min() < 0 < field.max():
        v,f,_,_ = marching_cubes(field, level=0, spacing=(2/(resolution-1),)*3)
        surface = trimesh.Trimesh(vertices=v-1, faces=f, process=False)
        surface.export(out/"surface.ply")
        results["reconstruction_s"] = time.perf_counter()-reconstruction_start
        a,_ = sample_surface(ref, 4096, np.random.default_rng(seed+11))
        b,_ = sample_surface(surface, 4096, np.random.default_rng(seed+12))
        results["chamfer"] = float((cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())/2)
    if "reconstruction_s" not in results:
        results["reconstruction_s"] = time.perf_counter()-reconstruction_start
    # Fixed center plane for all models. Save reference and predicted zero contours.
    mid = resolution//2
    truth = labels(ref, xyz[:,:,mid,:].reshape(-1,3)).reshape(resolution,resolution)
    fig, ax = plt.subplots(figsize=(4,4))
    for values, color, name in [(truth,"black","mesh"), (field[:,:,mid],"#b23a20","prediction")]:
        if values.min() < 0 < values.max():
            ax.contour(grid, grid, values.T, levels=[0], colors=[color])
        ax.plot([], [], color=color, label=name)
    ax.set(xlim=(-1,1),ylim=(-1,1),aspect="equal",xlabel="x",ylabel="y",title=f"SDF zero contour at z = {grid[mid]:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"section.png",dpi=140)
    plt.close(fig)
    results["evaluation_s"] = time.perf_counter()-eval_start-results["reconstruction_s"]
    return results

