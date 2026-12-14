"""Check completed study outputs and atomically export the rows for one mesh."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sdf.train import code_version
from sdf.manifest import manifest, PROTOCOL


def verified(mesh, partial=False, source_hash=None):
    cfg=json.loads(PROTOCOL.read_text())
    expected={r["id"] for r in manifest(cfg) if r["mesh"]==mesh}
    rows=[]
    version=source_hash or code_version()
    for p in sorted(Path("runs/study").glob(mesh+"_*/metrics.json")):
        spec=json.loads((p.parent/"config.json").read_text())
        if spec["code_sha256"]!=version or spec["config"]!=cfg["profiles"]["study"] or spec["device"]!="cpu":
            continue
        r=json.loads(p.read_text())
        if r["id"] not in expected:
            continue
        for key in ["mae","near_mae","best_val_mae","latency_batch1_ms","latency_batch128_ms",
                    "optimization_s","validation_s","reconstruction_s","evaluation_s","preprocessing_s"]:
            assert math.isfinite(r[key]) and r[key]>=0,(p,key)
        if r["chamfer"] is not None:
            assert r["chamfer"]>=0 and (p.parent/"surface.ply").exists()
        assert (p.parent/"section.png").is_file()
        if r["model"]=="efficient": assert r["cache_explicit_max_abs"] < 5e-5
        st=torch.load(p.parent/"checkpoint.pt",weights_only=True)
        assert st["step"]==cfg["profiles"]["study"]["steps"] and min(t["val_mae"] for t in st["history"])==r["best_val_mae"]
        wall=p.parent/"wall.json"
        elapsed=json.loads(wall.read_text())["invocation_s"] if wall.exists() else None
        rows.append(dict(**r,invocation_s=elapsed,k=spec["row"]["k"],sampling=spec["row"]["sampling"],seed=spec["row"]["seed"],
                         data_id=spec["data_id"],code=version,artifact=str(p.parent)))
    ids={r["id"] for r in rows}
    if not rows or len(ids)!=len(rows) or (not partial and ids!=expected):
        raise ValueError(f"{mesh}: missing {sorted(expected-ids)}, rows {len(rows)} distinct {len(ids)}")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mesh")
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--archived-v1", action="store_true", help="Verify frozen source, checkpoint and CSV identities read-only")
    a=parser.parse_args()
    if a.archived_v1:
        from scripts.phase1 import CFG, archived
        rows=verified(a.mesh,a.partial,CFG["v1_source"])
        frozen={r["id"]:r for r in archived(a.mesh)}
        assert {r["id"] for r in rows}==set(frozen)
        for r in rows:
            for k in ("data_id","artifact","mae","best_val_mae"):
                assert str(r[k])==frozen[r["id"]][k]
        print(f"{len(rows)} archived fits verified read-only")
        raise SystemExit(0)
    rows=verified(a.mesh,a.partial)
    out=Path("reports/formal")/(a.mesh+".csv")
    out.parent.mkdir(exist_ok=True)
    with out.with_suffix(".tmp").open("w") as f:
        writer=csv.DictWriter(f,sorted(set().union(*(r.keys() for r in rows))),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    out.with_suffix(".tmp").replace(out)
    print(f"{len(rows)} validated: {out}")
