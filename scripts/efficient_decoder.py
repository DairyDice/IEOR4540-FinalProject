"""Nonlinear decoder after FAVOR+ aggregation, Tube and Vessel only."""
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import efficient_pe as base
from sdf.models import EfficientMoE, mlp, parameter_count

ROOT = Path("runs/efficient_decoder")
REPORT = Path("reports/efficient_decoder")
KIND = "favor_decoder"


class DecoderMoE(EfficientMoE):
    def __init__(self, points, normals, seed, features=256):
        super().__init__(points, normals, seed, features)
        del self.basis
        self.query = mlp([3, 24, 16])
        self.context = mlp([6, 16, 8])
        self.decoder = mlp([35, 39, 39, 1])
        self.register_buffer("freq", math.pi * 2 ** torch.arange(4))

    def query_components(self, x):
        root = (2 * F.softplus(self.raw_decay)).sqrt()
        q = torch.cat([self.query(x)/2, root*x, torch.ones_like(x[:, :1])], 1)
        phase = x.unsqueeze(-1) * self.freq
        return q, torch.cat([x, phase.sin().flatten(1), phase.cos().flatten(1)], 1)

    def decode(self, encoded, aggregate):
        h, normal, bias = aggregate.split([8, 3, 1], dim=1)
        tangent = (encoded[:, :3] * normal).sum(1) + bias[:, 0]
        return tangent + self.decoder(torch.cat([encoded, h], 1)).squeeze(1)

    def predict_cached(self, x, cache):
        q, encoded = self.query_components(x)
        moment, log_mass = cache
        weights = (self.log_features(q) + log_mass).softmax(1)
        return self.decode(encoded, weights @ moment)

    def explicit(self, x, exact_softmax=False):
        q, encoded = self.query_components(x)
        k, v = self.key_components()
        logits = q @ k.T if exact_softmax else torch.logsumexp(
            self.log_features(q)[:, None, :] + self.log_features(k)[None, :, :], -1)
        return self.decode(encoded, logits.softmax(1) @ v)


def factory(kind, points, normals, seed, features=256):
    assert kind == KIND
    net = DecoderMoE(points, normals, seed, features)
    assert parameter_count(net) == 3749 + 16*len(points)
    return net


def settings():
    return dict(base.CFG["settings"], decoder_sha256=base.arch.digest(Path(__file__)))


def run():
    torch.set_num_threads(4)
    for mesh in base.MESHES:
        cache, _, identity = base.paths(mesh)
        row = base.experiment(mesh, KIND, 32, "fps", base.SEED)
        with patch.object(base.trainer, "make_model", factory):
            out = base.trainer.train(row, base.CFG["profile"], settings(), base.CPU,
                                     study_cache=cache, runs_dir=ROOT)
        assert base.read(out/"config.json")["data_id"] == identity
        print(mesh, base.read(out/"metrics.json")["mae"], flush=True)


if __name__ == "__main__":
    run()
