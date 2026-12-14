"""Export auditable identifiers and QA results without exporting any mesh content."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.shapenet_subset import CATEGORIES, check_geometry, read, save


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("category",choices=CATEGORIES)
    args=parser.parse_args()
    category=args.category
    history=read(Path("data/raw/shapenet/selection.json"))
    records=history[category]
    selected=records[-1] if "quality" in records[-1] else None
    reverse=read(Path("data/raw/shapenet")/(category+"-reverse.json")).get("records",[])
    raw_selected=selected
    if reverse and "quality" in reverse[-1]:
        assert selected is None
        selected=reverse[-1]
    dest=Path("reports/shapenet")
    dest.mkdir(parents=True,exist_ok=True)
    if selected:
        assert read(Path("data/meshes.local.json"))["shapenet-"+category]==selected["geometry"]
        for key,digest in [("path","sha256"),("geometry","geometry_sha256")]:
            assert hashlib.sha256(Path(selected[key]).read_bytes()).hexdigest()==selected[digest]
        checks=check_geometry(Path(selected["geometry"]))
        for k,v in selected["quality"].items():
            if k in checks and checks[k]!=v:
                raise ValueError(f"Geometry verification differs for {category} at {k}")
        selected["quality"]=checks
        assert all("excluded" in r for r in records[:-1])
        if reverse:
            assert all("excluded" in r for r in records) and all("excluded" in r for r in reverse[:-1])
    out=dest/(category+"-candidates.csv")
    tmp=out.with_suffix(".tmp")
    with tmp.open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["model_id","raw_sha256","result"])
        for r in records:
            w.writerow([r["model_id"],r["sha256"],r.get("excluded","selected")])
    tmp.replace(out)
    if reverse:
        alt=dest/(category+"-reverse-candidates.csv")
        with alt.with_suffix(".tmp").open("w") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["model_id","raw_sha256","removed_faces","result"])
            for r in reverse:
                w.writerow([r["model_id"],r["sha256"],r.get("removed_faces",""),r.get("excluded","selected")])
        alt.with_suffix(".tmp").replace(alt)
    inventory=read(dest/"inventory.json")
    inventory[category]=dict(synset=CATEGORIES[category], revision=history["revision"],
        dataset="ShapeNet/ShapeNetCore v2",terms=history["terms"],
        use="Non-commercial research and education under the official ShapeNet terms",
        source_citation="Chang et al. (2015), arXiv:1512.03012",
        rule="First original model ID in lexical order passing all geometry and SDF checks",
        role="core" if category in ("chair","table","vessel") else "expanded",
        k_sweep=category=="chair",screened=len(records),excluded=sum("excluded" in r for r in records),
        fallback_screened=len(reverse), source_form="original" if raw_selected else ("exact-reverse" if selected else None),
        selected=selected)
    save(dest/"inventory.json",inventory)


if __name__=="__main__":
    main()
