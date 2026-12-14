"""Restore only the frozen, authorized study OBJ members from the tracked inventory."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.shapenet_subset import CATEGORIES, REPO, check_geometry, geometry_positions, read, save
from scripts.shapenet_fallback import collapse


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(entry):
    asset=entry["selected"]
    src=Path(asset["path"])
    geom=Path(asset["geometry"])
    src.parent.mkdir(parents=True,exist_ok=True)
    if not src.exists():
        from scripts.hub_ranges import HubRanges
        with HubRanges(REPO,asset["revision"],entry["synset"]+".zip") as f, ZipFile(f) as archive:
            f.prefetch_member(archive.getinfo(asset["member"]))
            data=archive.read(asset["member"])
        if hashlib.sha256(data).hexdigest()!=asset["sha256"]:
            raise ValueError("Official member differs from the frozen source")
        tmp=src.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(src)
    if digest(src)!=asset["sha256"]:
        raise ValueError("Local original differs from the frozen source")
    if not geom.exists():
        positions=geometry_positions(src)
        if entry["source_form"]=="exact-reverse":
            stats=collapse(positions,geom)
            if stats["removed_faces"]!=asset["removed_faces"]:
                raise ValueError("Reverse-face count differs from the frozen selection")
        elif positions!=geom:
            raise ValueError("Unexpected original geometry path")
    if digest(geom)!=asset["geometry_sha256"]:
        raise ValueError("Processed geometry differs from its frozen checksum")
    checks=check_geometry(geom)
    for key in ["faces","vertices","meshlab_intersecting_faces","meshlab_nonmanifold_vertices",
                "ray_sign_agreement","outward_pairs","exact_oriented_triangles_preserved"]:
        if checks[key]!=asset["quality"][key]:
            raise ValueError(f"Replayed geometry check differs: {key}")
    return geom


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--category",choices=CATEGORIES)
    args=p.parse_args()
    inventory=read(Path("reports/shapenet/inventory.json"))
    cats=[args.category] if args.category else list(CATEGORIES)
    if any(not inventory.get(c,{}).get("selected") for c in cats):
        p.error("Requested category has no frozen selection yet")
    registry=Path("data/meshes.local.json")
    root=Path("data/raw/shapenet")
    root.mkdir(parents=True,exist_ok=True)
    for c in cats:
        with (root/(c+".lock")).open("a") as cat_lock:
            fcntl.flock(cat_lock,fcntl.LOCK_EX)
            geom=restore(inventory[c])
            with (root/"registry.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                mapping=read(registry)
                key="shapenet-"+c
                if key in mapping and mapping[key]!=str(geom):
                    raise ValueError("Existing registry conflict")
                mapping[key]=str(geom)
                save(registry,mapping)
        print(c,"verified",flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # Backend exceptions may contain temporary delivery URLs.
        if "http" in str(exc).lower():
            print(type(exc).__name__,getattr(getattr(exc,"response",None),"status_code",None),file=sys.stderr)
            raise SystemExit(1) from None
        raise
