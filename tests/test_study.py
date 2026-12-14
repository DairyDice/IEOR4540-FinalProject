import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import trimesh
from sdf.holdout import formal_queries
from sdf.manifest import manifest, PROTOCOL
from sdf.models import EfficientMoE, orthogonal_gaussian


class StudyProtocol(unittest.TestCase):
    def test_full_scope_and_extra_seed(self):
        cfg=json.loads(PROTOCOL.read_text())
        rows=manifest(cfg)
        self.assertEqual(sum(r["mesh"].startswith("thingi-") for r in rows),37)
        self.assertEqual(sum(r["model"]=="efficient" for r in rows),8)
        self.assertSetEqual({r["mesh"] for r in rows if r["model"]=="efficient"},set(cfg["sweep_meshes"]))
        cfg["seeds"]=[1,2]
        self.assertEqual(len({r["id"] for r in manifest(cfg)}),148)

    def test_fresh_holdout_round_trip(self):
        mesh=trimesh.creation.box()
        data={"identity":"fixture","vertices":mesh.vertices,"faces":mesh.faces,"test_x":np.zeros((128,3))}
        original=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                Path("data/cache").mkdir(parents=True)
                x,y=formal_queries(data)
                again,target=formal_queries(data)
                np.testing.assert_array_equal(x,again);np.testing.assert_array_equal(y,target)
                self.assertFalse(np.array_equal(x,formal_queries(data,120316)[0]))
                delta=np.abs(x)-.5
                exact=np.linalg.norm(np.maximum(delta,0),axis=1)+np.minimum(delta.max(axis=1),0)
                np.testing.assert_allclose(y,exact,atol=1e-6)
            finally:
                os.chdir(original)

    def test_contextual_kernel_stability(self):
        torch.manual_seed(17)
        points=torch.randn(32,3)
        normals=torch.nn.functional.normalize(points)
        model=EfficientMoE(points,normals,1,features=32)
        q=torch.randn(20,3)*15
        approx=model(q)
        oracle=model.double().explicit(q.double())
        self.assertTrue(torch.isfinite(approx).all())
        torch.testing.assert_close(approx.double(),oracle,atol=1e-4,rtol=1e-4)
        model.float()
        model(q/15).sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.context.parameters()))

    def test_positive_orthogonal_features_estimate_exponential_kernel(self):
        d=4
        omega=orthogonal_gaussian(d,2048,71).double()
        unit=torch.nn.functional.normalize(omega.reshape(-1,d,d),dim=2)
        identity=torch.eye(d,dtype=torch.double).expand(len(unit),-1,-1)
        torch.testing.assert_close(unit@unit.transpose(1,2),identity,atol=1e-6,rtol=1e-6)
        q=torch.tensor([.11,-.13,.05,.09],dtype=torch.double)
        k=torch.tensor([-.07,.10,.08,.14],dtype=torch.double)
        kernel=((omega@q-.5*q.square().sum()).exp()*(omega@k-.5*k.square().sum()).exp()).mean()
        self.assertLess(abs(float(kernel/(q@k).exp())-1),.015)
