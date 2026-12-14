"""Restore missing seed-4540 PE-MLP fits locally without replacing the archive."""
from pathlib import Path
import torch
from m2_seeds import CFG, CPU, MESHES, paths, spec, trainer, read
from phase1 import archived, save_csv

ROOT = Path("runs/m2_cost_restore")
REPORT = Path("reports/m2_cost")


def main():
    torch.set_num_threads(4)
    REPORT.mkdir(parents=True,exist_ok=True)
    results = []
    for mesh in MESHES:
        cache,_,identity = paths(mesh)
        row = spec(mesh,4540,"pe")
        ref, = [r for r in archived(mesh) if r["id"]==row["id"]]
        assert ref["data_id"]==identity
        old = Path(ref["artifact"])
        out = old if (old/"checkpoint.pt").exists() else trainer.train(
            row,CFG["profile"],CFG["settings"],CPU,study_cache=cache,runs_dir=ROOT)
        m = read(out/"metrics.json")
        results.append(dict(mesh=mesh,seed=4540,artifact=str(out),restored=out!=old,
                            archived_mae=ref["mae"],actual_mae=m["mae"],
                            mae_diff=m["mae"]-float(ref["mae"]),
                            val_diff=m["best_val_mae"]-float(ref["best_val_mae"])))
        print("Restored",mesh,results[-1]["mae_diff"],flush=True)
        save_csv(REPORT/"restore.csv",results)


if __name__=="__main__":
    main()
