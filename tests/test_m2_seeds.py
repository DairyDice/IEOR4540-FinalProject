import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from m2_seed_results import MESHES, METRICS, by_mesh, summarize
from m2_seeds import factory, parameter_count


class TestSeedStats(unittest.TestCase):
    def test_ratio_of_means_and_strict_wins(self):
        panel = []
        for mesh in MESHES:
            for seed, pe, m2 in [(4540,1.,1.),(4541,4.,2.),(4542,1.,2.)]:
                r = dict(mesh=mesh,name=mesh,stage="new",seed=seed)
                for metric in METRICS:
                    r["pe_"+metric] = pe
                    r["m2_"+metric] = m2
                    r["gain_pct_"+metric] = 100*(1-m2/pe)
                panel.append(r)
        results = list(summarize(panel))
        repeats, = [r for r in results if (r["group"],r["seeds"],r["metric"])==("all","repeats","mae")]
        self.assertAlmostEqual(repeats["gain_pct"],20.)
        self.assertEqual(repeats["wins"],12)
        for r in by_mesh(panel):
            self.assertEqual(r["wins"],1)
            self.assertAlmostEqual(r["gain_pct"],100/6)

    def test_factory(self):
        with torch.random.fork_rng(devices=[]):
            p = torch.randn(32,3)
            model = factory("M2",p,p,4541)
            self.assertEqual(model.global_count,4)
            self.assertEqual(parameter_count(model),4188)
            self.assertEqual(parameter_count(factory("pe",p[:0],p[:0],4541)),4265)
