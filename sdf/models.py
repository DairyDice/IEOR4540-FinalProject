"""Per-mesh networks. 'efficient' is the provisional FAVOR+ prototype."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class PEMLP(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.register_buffer("frequencies", math.pi * 2 ** torch.arange(4))
        width = min(range(8, 150), key=lambda w: abs((27+1)*w + (w+1)*w + w+1 - target))
        self.net = mlp([27, width, width, 1])

    def forward(self, x):
        phase = x.unsqueeze(-1) * self.frequencies
        encoded = torch.cat([x, phase.sin().flatten(1), phase.cos().flatten(1)], dim=1)
        return self.net(encoded).squeeze(-1)


class PlainMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp([3, 62, 62, 1])

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LocalMoE(nn.Module):
    def __init__(self, points, normals, modulated):
        super().__init__()
        self.register_buffer("points", points)
        self.register_buffer("normals", normals)
        self.query = mlp([3, 48, 16])
        self.keys = nn.Parameter(torch.randn(len(points), 16) * .15)
        self.correction = mlp([6, 48, 48, 1])
        self.raw_decay = nn.Parameter(torch.tensor(0.)) if modulated else None

    def logits(self, x):
        scores = self.query(x) @ self.keys.T / 4
        if self.raw_decay is not None:
            squared = (x[:, None] - self.points).square().sum(-1)
            scores = scores - F.softplus(self.raw_decay) * squared
        return scores

    def expert_values(self, x):
        offset = x[:, None] - self.points
        inputs = torch.cat([offset, self.normals.expand_as(offset)], dim=-1)
        return (offset*self.normals).sum(-1) + self.correction(inputs).squeeze(-1)

    def forward(self, x):
        return (self.logits(x).softmax(-1) * self.expert_values(x)).sum(-1)


class LocalPEMoE(LocalMoE):
    def __init__(self, points, normals):
        super().__init__(points, normals, modulated=True)
        self.correction = mlp([30, 38, 38, 1])
        self.register_buffer("frequencies", math.pi * 2 ** torch.arange(4))

    def expert_values(self, x):
        offset = x[:, None] - self.points
        phase = offset.unsqueeze(-1) * self.frequencies
        inputs = torch.cat((offset, phase.sin().flatten(-2), phase.cos().flatten(-2),
                            self.normals.expand_as(offset)), dim=-1)
        return (offset*self.normals).sum(-1) + self.correction(inputs).squeeze(-1)


def orthogonal_gaussian(d, count, seed):
    gen = torch.Generator().manual_seed(seed)
    blocks = []
    for _ in range(math.ceil(count/d)):
        q, r = torch.linalg.qr(torch.randn(d, d, generator=gen))
        radius = torch.randn(d, d, generator=gen).norm(dim=1)
        blocks.append((q * r.diag().sign()).T * radius[:, None])
    return torch.cat(blocks)[:count]


class EfficientMoE(nn.Module):
    """Positive orthogonal features and separable expert values; cache after training."""
    def __init__(self, points, normals, seed, features=64, contextual=True):
        super().__init__()
        self.register_buffer("points", points)
        self.register_buffer("normals", normals)
        self.query = mlp([3, 48, 16])
        self.keys = nn.Parameter(torch.randn(len(points), 16) * .15)
        self.raw_decay = nn.Parameter(torch.tensor(0.))
        self.basis = mlp([3, 48, 16])
        self.exact_only = False
        self.context = mlp([6, 24, 16]) if contextual else None
        if not contextual:  # Load the original exploratory pilot without changing its weights.
            self.coefficients = nn.Parameter(torch.randn(len(points), 16) * .05)
        self.register_buffer("omega", orthogonal_gaussian(20, features, seed))

    def query_components(self, x):
        root = (2*F.softplus(self.raw_decay)).sqrt()
        ones = torch.ones_like(x[:, :1])
        q = torch.cat([self.query(x)/2, root*x, ones], dim=1)
        u = torch.cat([self.basis(x), x, ones], dim=1)
        return q, u

    def key_components(self):
        decay = F.softplus(self.raw_decay)
        k = torch.cat([self.keys/2, (2*decay).sqrt()*self.points,
                       -decay*self.points.square().sum(-1, keepdim=True)], dim=1)
        coefficients = self.coefficients if self.context is None else self.context(torch.cat([self.points,self.normals],dim=1))
        v = torch.cat([coefficients, self.normals, -(self.points*self.normals).sum(-1, keepdim=True)], dim=1)
        return k, v

    def log_features(self, z):
        return z @ self.omega.T - .5*z.square().sum(dim=1, keepdim=True)

    def cache(self):
        k, v = self.key_components()
        logs = self.log_features(k)
        # Normalize each feature over keys before exponentiating. The feature mass
        # is restored on the query side, where a softmax keeps the denominator stable.
        return logs.softmax(dim=0).T @ v, logs.logsumexp(dim=0)

    def predict_cached(self, x, cache):
        q, u = self.query_components(x)
        moment, log_mass = cache
        weights = (self.log_features(q) + log_mass).softmax(dim=1)
        return ((weights @ moment)*u).sum(1)

    def explicit(self, x, exact_softmax=False):
        q, u = self.query_components(x)
        k, v = self.key_components()
        if exact_softmax:
            weights = (q @ k.T).softmax(-1)
        else:
            # Independent log-domain reference used on small verification batches.
            log_scores = torch.logsumexp(self.log_features(q)[:,None,:]
                                         + self.log_features(k)[None,:,:], dim=-1)
            weights = log_scores.softmax(dim=1)
        return (weights * (u @ v.T)).sum(1)

    def forward(self, x):
        if self.exact_only:
            return self.explicit(x, exact_softmax=True)
        return self.predict_cached(x, self.cache())


def make_model(kind, points, normals, seed, features=64):
    if kind == "plain":
        return PlainMLP()
    if kind == "modulated_pe":
        return LocalPEMoE(points, normals)
    if kind in ("efficient", "efficient_exact"):
        model = EfficientMoE(points, normals, seed, features=features)
        model.exact_only = kind == "efficient_exact"
        return model
    if kind == "pe":
        # Match the K=32 distance-modulated model, independent of baseline sampling.
        ref = LocalMoE(points.new_zeros(32, 3), normals.new_zeros(32, 3), True)
        return PEMLP(parameter_count(ref))
    if kind not in ("ordinary", "modulated"):
        raise ValueError(kind)
    return LocalMoE(points, normals, kind == "modulated")

