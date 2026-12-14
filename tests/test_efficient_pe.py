import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from efficient_pe import factory
from efficient_pe_eval import prepare
from sdf.models import parameter_count


class TestGlobalEfficient(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_predictions(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4540)
            x = torch.rand(19, 3)
            for k in (16, 32, 128):
                p, n = torch.rand(k, 3), torch.rand(k, 3)
                for kind in ("favor_pe", "exact_pe"):
                    model = factory(kind, p, n, 4540)
                    self.assertEqual(parameter_count(model), 3673 + 16*k)
                    query, _, size = prepare(model)
                    self.assertEqual(size, 4*(40*k if model.exact_only else 256*21))
                    torch.testing.assert_close(query(x), model.explicit(x, model.exact_only),
                                               rtol=1e-5, atol=1e-6)
