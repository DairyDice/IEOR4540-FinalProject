"""Generate the proposed experiment matrix without launching jobs."""
import argparse
import json
from pathlib import Path

PROTOCOL = Path("configs/protocol.json")


def experiment(mesh, model, k, sampling, seed):
    return dict(id=f"{mesh}_{model}_{k}_{sampling}_s{seed}", mesh=mesh, model=model,
                k=k, sampling=sampling, seed=seed)


def manifest(config, pilot=False):
    rows = {}
    def add(mesh, model, k, sampling):
        for seed in config.get("seeds",[config["seed"]]):
            row = experiment(mesh, model, k, sampling, seed)
            rows[row["id"]] = row
    main = config["main_k"]
    for mesh in config["meshes"]:
        if pilot and mesh != config["sweep_meshes"][0]:
            continue
        add(mesh, "pe", 0, "none")
        add(mesh, "ordinary", main, "fps")
        add(mesh, "modulated", main, "fps")
        if pilot:
            add(mesh, "ordinary", max(config["budgets"]), "fps")
            for k in [main, max(config["budgets"])]:
                for model in ("modulated","efficient"):
                    add(mesh,model,k,"fps")
        else:
            for method in ("random","curvature"):
                add(mesh, "modulated", main, method)
            if mesh in config["sweep_meshes"]:
                for k in config["budgets"]:
                    for model in ("modulated","efficient"):
                        add(mesh,model,k,"fps")
    return list(rows.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    for row in manifest(json.loads(PROTOCOL.read_text()), p.parse_args().pilot):
        print(json.dumps(row))

