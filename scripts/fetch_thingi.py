"""Restore the selected public meshes from the frozen registry and verify SHA256."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--metadata",action="store_true",help="Also restore the frozen audit tables")
    args=parser.parse_args()
    selection=json.loads(Path("configs/selection.json").read_text())
    sources=[(r["id"]+".stl",r["url"],r["sha256"]) for r in selection["thingi10k"]]
    if args.metadata:
        base="https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/"+selection["revision"]+"/metadata/"
        sources.extend((name,base+name,digest) for name,digest in selection["metadata_sha256"].items())
    for name,url,digest in sources:
        path=Path("data/raw/thingi10k")/name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Existing file checksum differs: {path}")
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(url,timeout=90) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f"Download checksum differs: {path}")
        with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name,path)
        print(path)


if __name__=="__main__":
    main()
