"""Verify release files and milestone references with the Python standard library."""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MILESTONES = ROOT / "provenance/milestones.json"


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def frozen_bytes(path, revision):
    """Read a tracked table only when its revision and content match the archive."""
    manifest = json.loads(MILESTONES.read_text(encoding="utf-8"))
    matches = [s for s in manifest.values() if s["commit"].startswith(revision)]
    if len(revision) < 7 or len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous milestone: {revision}")
    key = Path(path).as_posix()
    expected = matches[0]["tables"].get(key)
    if not expected:
        raise ValueError(f"No frozen reference for {key} at {revision}")
    return checked_bytes(ROOT / key, expected)


def verify_milestones():
    manifest = json.loads(MILESTONES.read_text(encoding="utf-8"))
    totals = {}
    for stage, spec in manifest.items():
        core = ROOT if stage == "submission" else ROOT / "provenance" / stage
        digest = hashlib.sha256()
        for path in sorted((core / "sdf").glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        if digest.hexdigest() != spec["core_sha256"]:
            raise ValueError(f"Unexpected SDF source digest for {stage}")
        n = 0
        for name in spec["tables"]:
            data = frozen_bytes(name, spec["commit"])
            for row in csv.DictReader(io.StringIO(data.decode("utf-8"))):
                source = "v1" if row.get("origin") == "V1 historical" else stage
                key = "code" if stage == "v1" else "source"
                if row[key] != manifest[source]["core_sha256"]:
                    raise ValueError(f"Incorrect source in {name}: {row['id']}")
                n += 1
        totals[stage] = n
        print(f"{stage} ({spec['commit'][:7]}): core verified, {n} reference rows")
    if totals != {"v1": 74, "phase1": 9, "phase2": 36, "submission": 0}:
        raise ValueError(f"Unexpected reference counts: {totals}")


def main():
    verify_milestones()
    entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in entries:
        digest, name = line.split("  ", 1)
        checked_bytes(ROOT / name, digest)
    print(f"Verified {len(entries)} distribution files. Phase 2 reuses 12 V1 rows.")


if __name__ == "__main__":
    main()
