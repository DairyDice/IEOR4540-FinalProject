"""Run the frozen M2 on two meshes outside the architecture selection pair."""
import torch
from architecture import CFG, REPORT, fit, rows, save_csv

CHECK = ("thingi-34785", "shapenet-bench")
OUTPUT = REPORT / "gear_bench"


def main():
    torch.set_num_threads(4)
    selected, = [r["variant"] for r in rows(REPORT/"selection.csv") if r["selected"]=="True"]
    assert selected == "M2"
    OUTPUT.mkdir(parents=True,exist_ok=True)
    # These meshes have pinned cache hashes in the 12-mesh panel, outside the sampling study.
    for mesh in CHECK:
        record, = [r for r in rows("reports/local_pe_panel/comparison.csv") if r["mesh"]==mesh]
        CFG["meshes"].setdefault(mesh, {k:record[k] for k in ("data_id","study_sha256","holdout_sha256")})
    results = [fit(m,v) for m in CHECK for v in ("M0",selected)]
    save_csv(OUTPUT/"validation.csv",results)
    from architecture_eval import evaluate_panel
    evaluate_panel(CHECK,("M0",selected),selected,results,OUTPUT)


if __name__=="__main__":
    main()
