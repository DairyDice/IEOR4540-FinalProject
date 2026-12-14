import json
import unittest
import numpy as np
import torch

from sdf.data import anchors
from sdf.manifest import PROTOCOL, manifest
from sdf.models import LocalMoE, EfficientMoE, make_model, parameter_count


class Correctness(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.p = torch.randn(12,3)
        self.n = torch.nn.functional.normalize(torch.randn(12,3))
        self.x = torch.randn(7,3)

    def test_modulation_and_experts(self):
        m = LocalMoE(self.p,self.n,True)
        for param in m.correction.parameters():
            param.data.zero_()
        a = (m.query(self.x) @ m.keys.T / 4).softmax(-1)
        decay = torch.nn.functional.softplus(m.raw_decay)
        expected = a * torch.exp(-decay*torch.cdist(self.x,self.p).square())
        expected /= expected.sum(1,keepdim=True)
        torch.testing.assert_close(m.logits(self.x).softmax(-1),expected)
        planes = torch.stack([(self.x-p) @ n for p,n in zip(self.p,self.n)],dim=1)
        torch.testing.assert_close(m(self.x),(expected*planes).sum(1))
        ordinary = LocalMoE(self.p,self.n,False)
        ordinary.load_state_dict({k:v for k,v in m.state_dict().items() if k!="raw_decay"})
        torch.testing.assert_close(ordinary.logits(self.x).softmax(-1),a)
        torch.testing.assert_close(a.sum(1), torch.ones(len(a)))

    def test_augmented_logits_and_cached_values(self):
        m = EfficientMoE(self.p,self.n,71).double()
        x=self.x.double()
        q,u=m.query_components(x)
        k,v=m.key_components()
        score=m.query(x)@m.keys.T/4 - torch.nn.functional.softplus(m.raw_decay)*torch.cdist(x,m.points).square()
        torch.testing.assert_close((q@k.T).softmax(1),score.softmax(1))
        direct_values=m.basis(x)@m.context(torch.cat([m.points,m.normals],dim=1)).T + ((x[:,None]-m.points)*m.normals).sum(-1)
        torch.testing.assert_close(u@v.T,direct_values)
        torch.testing.assert_close(m(x),m.explicit(x))
        m(x).sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_selection_and_capacity(self):
        p,n=self.p.numpy(),self.n.numpy()
        for mode in ("random","fps","curvature"):
            a=anchors(p,n,7,mode,1)
            self.assertEqual(len(set(a)),7)
            np.testing.assert_array_equal(a,anchors(p,n,7,mode,1))
        p=torch.zeros(32,3)
        ratio=parameter_count(make_model("pe",p,p,1))/parameter_count(make_model("modulated",p,p,1))
        self.assertLess(abs(ratio-1),.03)

    def test_matrix(self):
        rows=manifest(json.loads(PROTOCOL.read_text()))
        self.assertEqual(len(rows),74)
        self.assertEqual(len(set(r["id"] for r in rows)),74)
