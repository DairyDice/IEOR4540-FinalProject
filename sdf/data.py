"""Prepare a normalized triangle mesh, shared surface pool, and independent query splits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial import cKDTree
import trimesh

PROFILES = {
    "smoke": (2048, 384, 512, 512),
    "study": (65536, 8192, 8192, 8192),
}


def load_mesh(source):
    if source == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3)
    else:
        mesh = trimesh.load_mesh(source, process=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Expected one triangle mesh")
    checks = dict(finite=bool(np.isfinite(mesh.vertices).all()), closed=bool(mesh.is_watertight),
                  winding=bool(mesh.is_winding_consistent), single_component=mesh.body_count == 1,
                  unique_faces=bool(mesh.unique_faces().all()),
                  nondegenerate=bool(mesh.nondegenerate_faces().all()))
    if not all(checks.values()) or abs(mesh.volume) < 1e-14:
        raise ValueError(f"Mesh failed quality screening: {checks}, volume={mesh.volume}")
    inverted = bool(mesh.volume < 0)
    if inverted:
        mesh.invert()
    center = mesh.bounds.mean(axis=0)
    scale = 1.6 / mesh.extents.max()
    mesh.vertices = (mesh.vertices - center) * scale
    if not np.allclose(np.linalg.norm(mesh.face_normals, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid face normals")
    return mesh, {**checks, "flipped_global_orientation": inverted, "center": center.tolist(),
                  "scale": float(scale), "faces": len(mesh.faces), "vertices": len(mesh.vertices)}


def sample_surface(mesh, count, rng):
    faces = rng.choice(len(mesh.faces), count, p=mesh.area_faces / mesh.area)
    uv = rng.random((count, 2))
    beyond = uv.sum(axis=1) > 1
    uv[beyond] = 1 - uv[beyond]
    tri = mesh.triangles[faces]
    points = tri[:, 0] + (tri[:, 1] - tri[:, 0]) * uv[:, :1] + (tri[:, 2] - tri[:, 0]) * uv[:, 1:]
    return points, mesh.face_normals[faces]


def labels(mesh, x):
    # trimesh defines positive inside. Use the opposite sign throughout this project.
    chunks = [-trimesh.proximity.signed_distance(mesh, x[i:i + 128]) for i in range(0, len(x), 128)]
    values = np.concatenate(chunks)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite signed distances")
    return values.astype("float32")


def anchors(pool, normals, k, method, seed):
    if not 1 <= k <= len(pool):
        raise ValueError("K exceeds the candidate pool")
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.choice(len(pool), k, replace=False)
    weights = np.ones(len(pool))
    if method == "curvature":
        _, idx = cKDTree(pool).query(pool, k=min(16, len(pool)))
        # Normal dispersion is a curvature proxy. Bounded weighting preserves coverage.
        dispersion = 1 - np.linalg.norm(normals[idx].mean(axis=1), axis=1)
        weights += np.clip(dispersion / max(np.quantile(dispersion, .9), 1e-6), 0, 1)
    elif method != "fps":
        raise ValueError(method)
    selected = []
    distances = np.full(len(pool), np.inf)
    current = int(rng.integers(len(pool)))
    for _ in range(k):
        selected.append(current)
        distances = np.minimum(distances, np.linalg.norm(pool - pool[current], axis=1))
        distances[selected] = -np.inf
        current = int(np.argmax(distances * weights))
    return np.array(selected)


def prepare(source, name, profile, seed=4540):
    counts = PROFILES[profile]
    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    digest.update((source if source == "sphere" else "").encode())
    if source != "sphere":
        digest.update(Path(source).read_bytes())
    digest.update(str((counts, seed, trimesh.__version__, np.__version__)).encode())
    identity = digest.hexdigest()
    path = Path("data/cache") / f"{name}-{profile}-{identity[:12]}.npz"
    if path.exists():
        return path
    mesh, quality = load_mesh(source)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    surface, normals = sample_surface(mesh, counts[3], streams[3])
    # Check paired samples just inside and outside actual surface triangles.
    probe, outward = sample_surface(mesh, 64, streams[4])
    inside, outside = labels(mesh, probe - 1e-4*outward), labels(mesh, probe + 1e-4*outward)
    quality["normal_sign_pairs_correct"] = int(((inside < 0) & (outside > 0)).sum())
    if quality["normal_sign_pairs_correct"] < 62:
        raise ValueError(f"Failed normal-offset sign checks: {quality}")
    payload = dict(pool=surface.astype("f"), normals=normals.astype("f"),
                   vertices=mesh.vertices, faces=mesh.faces, identity=identity,
                   quality=json.dumps(quality), seed=seed)
    for split, size, rng in zip(("train", "val", "test"), counts, streams):
        near, _ = sample_surface(mesh, size // 2, rng)
        x = np.concatenate([near + rng.normal(0, .025, near.shape), rng.uniform(-1, 1, (size-len(near), 3))])
        x = x[rng.permutation(size)].astype("f")
        y = labels(mesh, x)
        payload[split + "_x"], payload[split + "_y"] = x, y
        if source == "sphere":
            error = float(np.abs(y - (np.linalg.norm(x, axis=1) - .8)).max())
            if error > .005:
                raise ValueError(f"Sphere distance error {error}")
            payload[split + "_sphere_max_error"] = error
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(tmp, **payload)
    os.replace(tmp.name, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Mesh path or sphere")
    parser.add_argument("name")
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    args = parser.parse_args()
    print(prepare(args.source, args.name, args.profile))

