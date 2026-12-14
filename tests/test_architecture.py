import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from architecture import Architecture, LocalPEMoE, parameter_count


class TestArchitecture(unittest.TestCase):
    def test_coordinate_bands_and_budget(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            p,n,x = torch.randn(32,3),torch.randn(32,3),torch.randn(5,3)
            models = []
            for v,g in enumerate((0,2,4,0,2)):
                torch.manual_seed(4540)
                model = Architecture(p,n,f"M{v}")
                models.append(model)
                self.assertEqual(parameter_count(model),4188)
                self.assertEqual(model.keys.shape,(32,16 if v<3 else 8))
                captured = []
                hook = model.correction.register_forward_pre_hook(lambda mod,args:captured.append(args[0]))
                model(x).sum().backward()
                hook.remove()
                self.assertTrue(all(a.grad is not None and a.grad.isfinite().all() for a in model.parameters()))
                delta = x[:,None]-p
                phase = torch.stack([(x[:,None].expand_as(delta) if j<g else delta)*(torch.pi*2**j)
                                     for j in range(4)],-1)
                expected = torch.cat((delta,phase.sin().flatten(-2),phase.cos().flatten(-2),
                                      n.expand_as(delta)),-1)
                torch.testing.assert_close(captured[0],expected)
            torch.manual_seed(4540)
            torch.testing.assert_close(models[0](x),LocalPEMoE(p,n)(x),atol=0,rtol=0)
            for a,b in ((0,1),(0,2),(3,4)):
                for t,u in zip(models[a].parameters(),models[b].parameters(),strict=True):
                    torch.testing.assert_close(t,u,atol=0,rtol=0)
