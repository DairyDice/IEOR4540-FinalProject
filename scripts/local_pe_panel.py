"""Extend the fixed seed 4540 representation comparison to the original 12 meshes."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from phase1 import CPU, archived, cache_path, read, save_csv
from phase2 import CFG, verify
from sdf.data import prepare
from sdf.manifest import experiment
from sdf.train import source_for, train

ROOT = Path("runs/local_pe_panel")
REPORT = Path("reports/local_pe_panel")
METRICS = ("mae", "near_mae", "chamfer")
PROTOCOL = read(Path("configs/protocol.json"))


def rows(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_fit(mesh, base, run):
    row = experiment(mesh, "modulated_pe", 32, "fps", 4540)
    if mesh in PROTOCOL["sweep_meshes"]:
        fit, = [r for r in rows("reports/v2_phase1/new_fits.csv")
                if r["id"] == row["id"]]
        assert fit["data_id"] == base["data_id"] and fit["parameters"] == "4188"
        return fit, "archived"
    identity = base["data_id"]
    cache = cache_path(mesh, identity)
    root = Path("runs/local_pe_tube") if mesh == "thingi-36069" else ROOT
    if not cache.exists():
        try:
            source = source_for(mesh)
        except FileNotFoundError:
            return None, "missing data"
        if not run:
            return None, "pending"
        if prepare(source, mesh, "study") != cache:
            raise ValueError(f"Study fingerprint mismatch for {mesh}")
    with np.load(cache) as archive:
        data = dict(archive)
    assert str(data["identity"]) == identity
    pinned = CFG["meshes"].get(mesh)
    if pinned:
        assert digest(cache) == pinned["study_sha256"]
    if run:
        out = train(row, CFG["profile"], CFG["settings"], CPU, study_cache=cache, runs_dir=root)
    else:
        matches = list((root / CFG["profile"]).glob(row["id"] + "_*/metrics.json"))
        if not matches:
            return None, "pending"
        metrics, = matches
        out = metrics.parent
    holdout = cache.parent / f"holdout-v1-{identity}-120315.npz"
    checksum = digest(holdout)
    if pinned:
        assert checksum == pinned["holdout_sha256"]
    with np.load(holdout) as test:
        x, y = test["x"], test["y"]
    assert x.shape == (8192, 3) and y.shape == (8192,)
    assert (np.abs(y) <= .03).sum() == int(base["near_count"])
    fit = verify(row, out, (data, x, y), False, holdout_sha256=checksum)
    assert read(out / "metrics.json")["parameters"] == 4188
    for field in ("coverage_mean", "coverage_max"):
        np.testing.assert_allclose(fit[field], float(base[field]), atol=1e-8)
    fit["study_sha256"] = digest(cache)
    return fit, "verified"


def summarize(panel):
    for group in ("all", "thingi", "shapenet"):
        complete = [r for r in panel if r.get("local_mae") is not None and
                    (group == "all" or r["mesh"].startswith(group))]
        for metric in METRICS:
            paired = [r for r in complete if r.get("local_" + metric) is not None]
            if not paired:
                continue
            values = {name: mean(r[name+"_"+metric] for r in paired)
                      for name in ("original", "pe", "local")}
            result = dict(group=group, metric=metric, n=len(paired), **values)
            for name in ("original", "pe"):
                result["local_wins_vs_"+name] = sum(
                    r["local_"+metric] < r[name+"_"+metric] for r in paired)
                result["reduction_pct_vs_"+name] = 100*(1-values["local"]/values[name])
            yield result


def plot(panel, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    names = {"34785": "Gear", "39573": "Plate", "40443": "Clip",
             "45009": "Knob", "36069": "Tube", "39572": "Bracket"}
    matched = [r for r in panel if r["local_mae"] is not None]
    labels = []
    for r in matched:
        key = r["mesh"].split("-")[1]
        labels.append(names[key] + "  " + key if key in names else key.title())
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.3 + .46*len(labels)), sharey=True)
    for ax, key, title in zip(axes, METRICS, ("Overall MAE", "Near-surface MAE", "Chamfer distance")):
        for model, label, color, marker, offset in [
            ("original", "Original MoE", "#65758b", "o", -.19),
            ("local", "Local PE-MoE", "#007965", "D", 0),
            ("pe", "PE-MLP", "#c65d11", "s", .19),
        ]:
            vals = [r[model+"_"+key] for r in matched]
            ax.scatter(vals, y+offset, label=label, color=color, marker=marker, s=28)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlim(left=0)
        ax.set_ylim(len(y)-.45, -.55)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e8ed")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9)
        for i in range(0, len(y), 2):
            ax.axhspan(i-.48, i+.48, color="#f5f7fa", zorder=-1)
    axes[0].set_yticks(y, labels)
    fig.suptitle(f"Matched test errors   |   {len(y)} of {len(panel)} meshes", x=.03,
                 ha="left", fontsize=15, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper right", frameon=False)
    fig.text(.03, .035, "Lower is better   /   Seed 4540   /   Both MoEs use 32 FPS anchors   /   Each panel has its own scale")
    fig.tight_layout(rect=(.02, .08, 1, .95))
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Fit missing models with available data")
    args = parser.parse_args()
    torch.set_num_threads(4)
    REPORT.mkdir(parents=True, exist_ok=True)
    panel = []
    for mesh in sorted(PROTOCOL["meshes"]):
        records = archived(mesh)
        def select(model, k, method):
            item, = [r for r in records if r["id"] == experiment(mesh, model, k, method, 4540)["id"]]
            return item
        base = select("modulated", 32, "fps")
        pe = select("pe", 0, "none")
        assert base["data_id"] == pe["data_id"] and base["near_count"] == pe["near_count"]
        assert (base["parameters"], pe["parameters"]) == ("4226", "4265")
        fit, status = local_fit(mesh, base, args.run)
        entry = dict(mesh=mesh, seed=4540, status=status, data_id=base["data_id"])
        for name, model in (("original", base), ("pe", pe), ("local", fit)):
            for key in METRICS:
                value = model[key] if model else None
                entry[name+"_"+key] = float(value) if value is not None else None
        if fit:
            for key in ("artifact", "source", "study_sha256", "holdout_sha256"):
                entry[key] = fit.get(key)
        panel.append(entry)
        print(mesh, status, entry["local_mae"], flush=True)
    output = REPORT
    previous = REPORT / "comparison.csv"
    if previous.exists():
        prior = {r["mesh"] for r in rows(previous) if r["local_mae"]}
        current = {r["mesh"] for r in panel if r["local_mae"] is not None}
        if prior - current:
            output = ROOT / "partial"
            output.mkdir(parents=True, exist_ok=True)
            print("Preserving more complete report. Writing local subset to", output)
    plot(panel, output)
    save_csv(output / "comparison.csv", panel)
    save_csv(output / "summary.csv", list(summarize(panel)))


if __name__ == "__main__":
    main()
