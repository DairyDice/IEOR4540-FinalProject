"""After a complete unsuccessful raw-category screen, remove exact reverse-face pairs only."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.shapenet_subset import CATEGORIES, check_geometry, geometry_positions, read, save


def collapse(src, dst):
    with src.open("rb") as f:
        if any(len(line.split())!=4 for line in f if line.startswith(b"f ")):
            raise ValueError("Fallback requires triangular source faces")
    mesh=trimesh.load_mesh(src,process=False)
    # Use equality of original OBJ coordinate triples at float64 precision. No spatial tolerance.
    verts,ids=np.unique(mesh.vertices,axis=0,return_inverse=True)
    faces=ids[mesh.faces]
    keys=np.sort(faces,axis=1)
    if (keys[:,0]==keys[:,1]).any() or (keys[:,1]==keys[:,2]).any():
        raise ValueError("Degenerate source face")
    _,first,group,count=np.unique(keys,axis=0,return_index=True,return_inverse=True,return_counts=True)
    paired=count==2
    if not paired.any() or (count>2).any():
        raise ValueError("No eligible reversal or higher face multiplicity")
    parity=((faces[:,0]>faces[:,1]).astype(int)+(faces[:,0]>faces[:,2])+(faces[:,1]>faces[:,2])) % 2
    odd=np.bincount(group,weights=parity)
    if (odd[paired]!=1).any():
        raise ValueError("Coincident pair has the same winding")
    kept=faces[np.sort(first)]
    with dst.open("w") as f:
        np.savetxt(f,verts,fmt="v %.17g %.17g %.17g")
        np.savetxt(f,kept+1,fmt="f %d %d %d")
    # Ensure the normal study loader's vertex processing introduces no additional weld.
    parsed=trimesh.load_mesh(dst,process=True)
    expected=verts[kept]
    if not np.array_equal(parsed.triangles,expected):
        raise ValueError("Study loader changed source triangle coordinates or winding")
    return dict(original_faces=len(faces),removed_faces=int(paired.sum()),retained_faces=len(kept))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("category",choices=CATEGORIES)
    args=p.parse_args()
    cat=args.category
    root=Path("data/raw/shapenet")
    source=read(root/"selection.json")
    rows=source[cat]
    directory=read(root/(cat+"-directory.json"))
    if directory.get("revision")!=source["revision"] or directory.get("members")!=len(rows) or any("excluded" not in r for r in rows):
        raise ValueError("Fallback requires a verified exhaustive unsuccessful raw-category screen")
    journal=root/(cat+"-reverse.json")
    registry=Path("data/meshes.local.json")
    with (root/(cat+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        audit=read(journal) or {"revision":source["revision"],"records":[]}
        records=audit["records"]
        for i,r in enumerate(rows):
            if i<len(records):
                old=records[i]
                if (old["model_id"],old["sha256"])!=(r["model_id"],r["sha256"]):
                    raise ValueError("Fallback audit differs from source")
                if "excluded" in old:
                    continue
                accepted=old
            else:
                loc=Path(r["path"])
                if hashlib.sha256(loc.read_bytes()).hexdigest()!=r["sha256"]:
                    raise ValueError("Original OBJ hash mismatch")
                dst=loc.with_name("exact-reverse.obj")
                record={k:r[k] for k in ("category","model_id","member","revision","dataset","path","sha256")}
                try:
                    record.update(collapse(geometry_positions(loc),dst))
                    checks=check_geometry(dst)
                    record.update(geometry=str(dst),geometry_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
                                  quality=checks,preprocessing="exact reverse pairs, retain first original face")
                except ValueError as exc:
                    record["excluded"]=str(exc)
                records.append(record)
                save(journal,audit)
                if "excluded" in record:
                    continue
                accepted=record
            path=Path(accepted["geometry"])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=accepted["geometry_sha256"]:
                raise ValueError("Processed OBJ hash mismatch")
            with (root/"registry.lock").open("a") as reg_lock:
                fcntl.flock(reg_lock,fcntl.LOCK_EX)
                mapping=read(registry)
                key="shapenet-"+cat
                if key in mapping and mapping[key]!=str(path):
                    raise ValueError("Registry already has a different mesh")
                mapping[key]=str(path)
                save(registry,mapping)
            print(cat,accepted["model_id"],accepted["removed_faces"],"reversed copies removed")
            return
        print(cat,len(records),"fallback candidates exhausted")
        raise SystemExit(2)


if __name__=="__main__":
    main()
