import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from efficient_decoder import factory, KIND


class DecoderTest(unittest.TestCase):
    def test_aggregation_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4540)
            for k in (16, 32, 128):
                p, n, x = torch.rand(k, 3), torch.rand(k, 3), torch.rand(9, 3)
                net = factory(KIND, p, n, 4540)
                cache = net.cache()
                self.assertEqual([tuple(t.shape) for t in cache], [(256, 12), (256,)])
                pred = net.predict_cached(x, cache)
                torch.testing.assert_close(pred, net.explicit(x), atol=1e-6, rtol=1e-5)
                pred.square().mean().backward()
                for param in net.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                with torch.no_grad():
                    for param in net.decoder.parameters():
                        param.zero_()
                    q, _ = net.query_components(x)
                    keys, _ = net.key_components()
                    planes = ((x[:, None]-p)*n).sum(-1)
                    expected = ((q @ keys.T).softmax(1)*planes).sum(1)
                    torch.testing.assert_close(net.explicit(x, True), expected)
