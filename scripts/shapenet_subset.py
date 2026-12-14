"""Select the first eligible original OBJ per frozen ShapeNet category."""
import argparse
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import sys
import zlib
from zipfile import ZipFile

import numpy as np
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdf.data import labels, load_mesh, sample_surface
from scripts.mesh_topology import require_clean_topology

REPO = "ShapeNet/ShapeNetCore"
CATEGORIES = {"chair":"03001627", "table":"04379243", "vessel":"04530566",
              "lamp":"03636649", "bottle":"02876657", "bench":"02828884"}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2)+"\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def geometry_positions(location):
    # Preserve position indices, face order and winding. Appearance seams have no SDF meaning.
    geometry = location.with_name("geometry.obj")
    with location.open("rb") as source, geometry.open("wb") as dest:
        for line in source:
            fields = line.split(b"#", 1)[0].split()
            if fields and fields[0] == b"v":
                dest.write(b" ".join(fields[:4])+b"\n")
            elif fields and fields[0] == b"f":
                dest.write(b"f "+b" ".join(f.split(b"/", 1)[0] for f in fields[1:])+b"\n")
    return geometry


def select_geometry(location):
    geometry=geometry_positions(location)
    return geometry, check_geometry(geometry)


def check_geometry(geometry):
    mesh, checks = load_mesh(str(geometry))
    raw=trimesh.load_mesh(geometry,process=False)
    parsed=trimesh.load_mesh(geometry,process=True)
    if not np.array_equal(parsed.triangles,raw.triangles):
        raise ValueError("Study loader changed original ordered triangle positions")
    checks["exact_oriented_triangles_preserved"]=True
    checks.update(require_clean_topology(mesh))
    rng = np.random.default_rng(98765)
    p,n = sample_surface(mesh,128,rng)
    probes = np.vstack([p-1e-4*n,p+1e-4*n,rng.uniform(-1,1,(256,3))])
    inside = mesh.contains(probes)
    signs = labels(mesh,probes)<0
    checks.update(ray_sign_agreement=int((inside==signs).sum()), probes=len(signs),
                  outward_pairs=int((inside[:128] & ~inside[128:256]).sum()), signed_volume=float(mesh.volume))
    if checks["ray_sign_agreement"] != 512 or checks["outward_pairs"] != 128:
        raise ValueError(f"Independent sign screening failed: {checks}")
    return checks


def duplicate_triangle(content):
    # Positive OBJ position indices are absolute. A repeated triple alone fails uniqueness.
    seen=set()
    for line in content.splitlines():
        if not line.startswith(b"f "):
            continue
        points=tuple(sorted(v.partition(b"/")[0] for v in line.split()[1:]))
        if len(points)!=3 or not all(v.isdigit() and v!=b"0" for v in points):
            continue
        if points in seen:
            return b" ".join(points).decode("ascii")
        seen.add(points)
    return None


def choose(archive, category, root, revision, limit, log=None, checkpoint=None):
    members = sorted(n for n in archive.namelist() if n.endswith("/models/model_normalized.obj"))
    if not members:
        raise ValueError("No normalized OBJ members in category ZIP")
    log = [] if log is None else log
    for i, member in enumerate(members[:limit]):
        model_id = PurePosixPath(member).parts[-3]
        if not model_id.isalnum():
            raise ValueError("Unexpected model ID")
        if i < len(log):
            prev = log[i]
            if (prev["revision"],prev["member"]) != (revision,member):
                raise ValueError("Selection history disagrees with pinned archive")
            if "excluded" in prev:
                continue
            geometry = Path(prev["geometry"])
            if (hashlib.sha256(geometry.read_bytes()).hexdigest()!=prev["geometry_sha256"]
                or hashlib.sha256(Path(prev["path"]).read_bytes()).hexdigest()!=prev["sha256"]):
                raise ValueError("Selected local mesh differs from its recorded hash")
            return geometry,log
        location = root/category/model_id/"model_normalized.obj"
        location.parent.mkdir(parents=True,exist_ok=True)
        info=archive.getinfo(member)
        content=location.read_bytes() if location.is_file() else None
        if content is None or len(content)!=info.file_size or zlib.crc32(content)!=info.CRC:
            if hasattr(archive.fp, "prefetch_member"):
                archive.fp.prefetch_member(info)
            content=archive.read(member)
            tmp=location.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(location)
        decision=location.with_name("original-screen.json")
        prior=read(decision)
        digest=hashlib.sha256(content).hexdigest()
        if prior and prior.get("revision")==revision and prior.get("sha256")==digest and prior.get("member")==member and "excluded" in prior:
            log.append(prior)
            continue
        record = dict(category=category,model_id=model_id,member=member,revision=revision,
                      dataset=REPO,path=str(location),sha256=digest)
        try:
            duplicate=duplicate_triangle(content)
            if duplicate:
                raise ValueError("Duplicate triangle at original OBJ position indices "+duplicate)
            geometry,checks = select_geometry(location)
        except ValueError as exc:
            record["excluded"] = str(exc)
        else:
            record.update(quality=checks,geometry=str(geometry),
                          geometry_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest())
        save(decision,record)
        log.append(record)
        if checkpoint and (len(log)%64==0 or "excluded" not in record):
            checkpoint(log)
        if "excluded" not in record:
            return geometry,log
    return None,log


def main():
    from huggingface_hub import HfApi
    from scripts.hub_ranges import HubRanges
    p=argparse.ArgumentParser()
    p.add_argument("--max-candidates",type=int)
    p.add_argument("--category",choices=CATEGORIES)
    args=p.parse_args()
    if args.max_candidates is not None and args.max_candidates < 1:
        p.error("max-candidates must be positive")
    api=HfApi(token=True)
    root=Path("data/raw/shapenet")
    root.mkdir(parents=True,exist_ok=True)
    audit=root/"selection.json"
    registry=Path("data/meshes.local.json")
    with (root/"registry.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        history=read(audit)
        revision=history.get("revision") or api.dataset_info(REPO).sha
        history.update(revision=revision,terms="https://huggingface.co/datasets/ShapeNet/ShapeNetCore")
        save(audit,history)
    for category in ([args.category] if args.category else CATEGORIES):
        synset=CATEGORIES[category]
        with (root/(category+".lock")).open("a") as cat_lock:
            fcntl.flock(cat_lock,fcntl.LOCK_EX)
            def persist(records, geometry=None):
                with (root/"registry.lock").open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    history=read(audit)
                    history[category]=records
                    save(audit,history)
                    if geometry:
                        mapping=read(registry)
                        mapping["shapenet-"+category]=str(geometry)
                        save(registry,mapping)
            log=read(audit).get(category,[])
            with HubRanges(REPO,revision,synset+".zip") as stream, ZipFile(stream) as archive:
                save(root/(category+"-directory.json"), {"revision":revision, "members":sum(n.endswith("/models/model_normalized.obj") for n in archive.namelist())})
                selected,log=choose(archive,category,root,revision,args.max_candidates,log,persist)
            if selected:
                persist(log,selected)
                print(category,log[-1]["model_id"],len(log),"screened",flush=True)
            else:
                persist(log)
                print(category,len(log),"screened without a pass",flush=True)
                if args.category:
                    raise SystemExit(2)
    if not args.category and any("shapenet-"+c not in read(registry) for c in CATEGORIES):
        raise SystemExit(2)


if __name__=="__main__":
    # HTTP exceptions sometimes contain temporary signed URLs. Keep those out of logs.
    logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)
    try:
        main()
    except Exception as exc:
        from requests import RequestException
        if isinstance(exc,(RequestException,OSError)) or "http" in str(exc).lower():
            print(type(exc).__name__,getattr(getattr(exc,"response",None),"status_code",None),file=sys.stderr)
            raise SystemExit(1) from None
        raise
