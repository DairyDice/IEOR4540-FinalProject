"""Export reusable validation histories, milestone metrics and the convergence figure."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_csv(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,sorted(set().union(*(r.keys() for r in rows))),lineterminator="\n")
        w.writeheader();w.writerows(rows)


def main():
    histories, milestones = [], []
    fig, axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained",sharey=True)
    series=[("pe","PE-MLP","#14695b"),("ordinary","Ordinary MoE","#984827"),("modulated","Distance-modulated MoE","#385ba8")]
    for kind,name,color in series:
        d=json.loads((Path("runs/diagnostics/convergence")/kind/"summary.json").read_text())
        for r in d["history"]:
            histories.append({"model":kind,**r})
        for step,r in d["milestones"].items():
            milestones.append({"model":kind,"step":int(step),**r})
        for ax, key in zip(axes,["train_batch_mae","val_mae"]):
            ax.plot([r["step"] for r in d["history"]],[r[key] for r in d["history"]],label=name,color=color,lw=1.7)
            ax.set_yscale("log")
            ax.set_xlabel("Optimizer steps")
            ax.grid(axis="y",alpha=.2)
    axes[0].set_title("Training minibatch")
    axes[1].set_title("Fixed validation queries")
    axes[0].set_ylabel("Mean absolute SDF error")
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig("reports/convergence.png",dpi=170)
    plt.close(fig)
    write_csv(Path("reports/convergence_history.csv"),histories)
    write_csv(Path("reports/convergence_milestones.csv"),milestones)


if __name__=="__main__":
    main()
