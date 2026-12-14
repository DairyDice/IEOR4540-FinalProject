"""Independent topology screen for local source meshes, including future authorized imports."""
import numpy as np


def topology_counts(mesh):
    import pymeshlab
    ms=pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices.copy(),mesh.faces.astype(np.int32)))
    ms.compute_selection_by_self_intersections_per_face()
    intersections=ms.current_mesh().selected_face_number()
    ms.compute_selection_by_non_manifold_per_vertex()
    return {"meshlab_intersecting_faces":intersections,
            "meshlab_nonmanifold_vertices":ms.current_mesh().selected_vertex_number()}


def require_clean_topology(mesh):
    counts=topology_counts(mesh)
    if any(counts.values()):
        raise ValueError(f"PyMeshLab geometry screening failed: {counts}")
    return counts
