"""Audit the frozen six meshes without consuming study validation or test queries."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdf.data import labels, load_mesh, prepare, sample_surface
from scripts.mesh_topology import require_clean_topology


def main():
    root = Path("data/raw/thingi10k")
    with (root/"geometry_data.csv").open() as stream:
        official = {r["file_id"]: r for r in csv.DictReader(stream)}
    out = Path("reports/mesh_audit.json")
    audit = json.loads(out.read_text()) if out.exists() else {}
    for r in json.loads(Path("configs/selection.json").read_text())["thingi10k"]:
        i = r["id"]
        src = root/(i+".stl")
        assert hashlib.sha256(src.read_bytes()).hexdigest() == r["sha256"]
        if i in audit and Path(audit[i]["cache"]).exists():
            if "meshlab_intersecting_faces" not in audit[i]:
                mesh,_ = load_mesh(str(src))
                audit[i].update(require_clean_topology(mesh))
                tmp=out.with_suffix(".tmp")
                tmp.write_text(json.dumps(audit,indent=2)+"\n");tmp.replace(out)
            continue
        flags = {k:int(official[i][k]) for k in ("vertex_manifold","edge_manifold","oriented",
                 "num_self_intersections","num_coplanar_intersecting_faces","num_boundary_edges",
                 "num_geometrical_degenerated_faces","num_combinatorial_degenerated_faces","num_duplicated_faces")}
        assert list(flags.values()) == [1,1,1,0,0,0,0,0,0], (i, flags)
        mesh, checks = load_mesh(str(src))
        checks.update(require_clean_topology(mesh))
        rng = np.random.default_rng(98765)
        p,n = sample_surface(mesh,128,rng)
        probes = np.vstack([p-1e-4*n,p+1e-4*n,rng.uniform(-1,1,(256,3))])
        sdf = labels(mesh,probes)
        inside = mesh.contains(probes)
        assert np.array_equal(inside,sdf<0)
        assert inside[:128].all() and not inside[128:256].any()
        assert mesh.volume > 0
        cached = list(Path("data/cache").glob(f"thingi-{i}-study-*.npz"))
        start = time.perf_counter()
        path = prepare(str(src),"thingi-"+i,"study")
        seconds = time.perf_counter()-start
        audit[i] = dict(**flags,**checks,sha256=r["sha256"],cache=str(path),
                        signed_volume=float(mesh.volume),ray_sign_agreement=int((inside==(sdf<0)).sum()),
                        probes=len(sdf),outward_pairs=128,cold_preprocess_s=None if path in cached else seconds)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(audit,indent=2)+"\n");tmp.replace(out)
        print(i,seconds,flush=True)
    errors={}
    q=np.random.default_rng(14).uniform(-1,1,(512,3))
    for level in (2,3,4):
        mesh=trimesh.creation.icosphere(subdivisions=level,radius=.8)
        estimate=labels(mesh,q)
        sagitta=.8-np.einsum("ij,ij->i",mesh.face_normals,mesh.triangles[:,0]).min()
        observed=np.abs(estimate-(np.linalg.norm(q,axis=1)-.8)).max()
        assert observed<=sagitta+1e-6
        errors[level]=dict(max_error=observed,maximum_radial_face_gap=sagitta)
    Path("reports/sphere_discretization.json").write_text(json.dumps(errors,indent=2)+"\n")


if __name__=="__main__":
    main()
