"""FPS weighted by normal dispersion after excluding likely facing sheets."""

import numpy as np
from scipy.spatial import cKDTree


METHOD = "filtered_curvature"


def filtered_dispersion(pool, normals):
    """Use the frozen tube diagnostic's rule, keeping the center normal."""
    # Query lists of ranks so even a singleton pool has a neighbor axis.
    ranks = list(range(1, min(16, len(pool)) + 1))
    neighbors = cKDTree(pool).query(pool, k=ranks)[1]
    delta = pool[neighbors] - pool[:, None]
    length = np.linalg.norm(delta, axis=-1)
    nearby_normals = normals[neighbors]
    normal_dot = (nearby_normals * normals[:, None]).sum(axis=-1)
    along_normal = np.abs((delta * normals[:, None]).sum(axis=-1))
    facing = (normal_dot < -.95) & (length > 1e-6) & (along_normal > .7 * length)
    keep = ~facing
    mean = (nearby_normals * keep[..., None]).sum(axis=1) / keep.sum(axis=1)[:, None]
    return 1 - np.linalg.norm(mean, axis=1)


def filtered_anchors(pool, normals, k, method, seed):
    if method != METHOD:
        raise ValueError(f"Unexpected sampling method: {method}")
    if not 1 <= k <= len(pool):
        raise ValueError("K exceeds the candidate pool")

    dispersion = filtered_dispersion(pool, normals)
    weights = 1 + np.clip(dispersion / max(np.quantile(dispersion, .9), 1e-6), 0, 1)
    current = int(np.random.default_rng(seed).integers(len(pool)))
    distances = np.full(len(pool), np.inf)
    selected = np.empty(k, dtype=int)
    for i in range(k):
        selected[i] = current
        distances = np.minimum(distances, np.linalg.norm(pool - pool[current], axis=1))
        distances[current] = -np.inf
        current = int(np.argmax(distances * weights))
    return selected
