import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from decoder_latency import KS, networks, summarize, cost


class TestLatency(unittest.TestCase):
    @torch.inference_mode()
    def test_shared_weights_and_cache(self):
        with torch.random.fork_rng(devices=[]):
            p, n = torch.rand(512, 3), torch.rand(512, 3)
            nets = list(networks(p, n, 4540))
            for k, m2, net in nets:
                for current, full in zip((m2, net), nets[-1][1:]):
                    for name, t in current.state_dict().items():
                        ref = full.state_dict()[name]
                        self.assertTrue(torch.equal(t, ref[:k] if name in ("keys","points","normals") else ref))
                self.assertEqual([tuple(t.shape) for t in net.cache()], [(256,12),(256,)])

    def test_group_medians(self):
        rows = [dict(mesh=m, k=k, model=model, queries=n, block=b, ms=b+v)
                for m,v in [("a",1),("b",3)] for k in KS for b in range(cost.BLOCKS)
                for model, sizes in [("build",[0]),("M2",cost.MODES),("cached",cost.MODES)]
                for n in sizes]
        _, summary = summarize(rows, ("a","b"))
        self.assertEqual(summary[0]["build_ms"], 2+cost.BLOCKS//2)
        self.assertEqual(summary[-1]["speedup_8192"], 1)
        with self.assertRaises(AssertionError):
            summarize(rows[:-1], ("a","b"))
