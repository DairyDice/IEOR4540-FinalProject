"""Matched Tube/Vessel pilot. Run from the repository root."""
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from m2_seeds import CFG, CPU, FROZEN, arch, experiment, paths, read, trainer
from sdf.models import EfficientMoE, mlp

ROOT = Path("runs/efficient_pe")
REPORT = Path("reports/efficient_pe")
MESHES = ("thingi-36069", "shapenet-vessel")
KINDS = ("favor_pe", "exact_pe", "efficient")
SEED = 4540


class GlobalBasis(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", math.pi * 2 ** torch.arange(4))
        self.net = mlp([27, 48, 16])

    def forward(self, x):
        phase = x.unsqueeze(-1) * self.freq
        return self.net(torch.cat([x, phase.sin().flatten(1), phase.cos().flatten(1)], 1))


def factory(kind, points, normals, seed, features=256):
    if kind not in KINDS:
        raise ValueError(kind)
    net = EfficientMoE(points, normals, seed, features)
    if kind != "efficient":
        net.basis = GlobalBasis()
    net.exact_only = kind == "exact_pe"
    return net


def settings():
    return dict(CFG["settings"], pilot_sha256=arch.digest(Path(__file__)))


def run():
    torch.set_num_threads(4)
    assert arch.digest(Path(arch.__file__)) == FROZEN
    for kind in KINDS:
        for mesh in MESHES:
            cache, _, identity = paths(mesh)
            row = experiment(mesh, kind, 32, "fps", SEED)
            print("Starting", row["id"], flush=True)
            with patch.object(trainer, "make_model", factory):
                out = trainer.train(row, CFG["profile"], settings(), CPU,
                                    study_cache=cache, runs_dir=ROOT)
            assert read(out/"config.json")["data_id"] == identity
            print(out, read(out/"metrics.json")["mae"], flush=True)


if __name__ == "__main__":
    run()
