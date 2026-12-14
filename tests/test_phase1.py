from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import trimesh
from sdf.evaluate import evaluate
from sdf.models import make_model, parameter_count


class PhaseOne(unittest.TestCase):
    def test_exact_evaluation_predictions(self):
        torch.manual_seed(42)
        mesh = trimesh.creation.box()
        points = torch.randn(4, 3)
        model = make_model("efficient_exact", points, points, 7, features=8)
        x = torch.randn(32, 3) / 4
        with torch.no_grad():
            truth = model.explicit(x, exact_softmax=True).numpy()
        expected_mae = float(abs(truth[0]) / len(truth))
        truth[0] = 0.0
        data = dict(test_x=x.numpy(), test_y=truth, vertices=mesh.vertices, faces=mesh.faces)
        with tempfile.TemporaryDirectory() as tmp, patch.object(model, "cache", side_effect=AssertionError):
            r = evaluate(model, data, Path(tmp), 7, 4540)
        self.assertAlmostEqual(r["mae"], expected_mae, places=6)
        self.assertNotIn("cache_build_ms", r)

    def test_capacity_and_local_encoding(self):
        p=torch.randn(32,3); n=torch.randn(32,3)
        for kind,count in [("plain",4217),("pe",4265),("modulated",4226),("modulated_pe",4188)]:
            torch.manual_seed(4540)
            model=make_model(kind,p,n,4540)
            self.assertEqual(parameter_count(model),count)
            if kind=="modulated":
                logits=model.logits(p[:3]).detach()
            if kind=="modulated_pe":
                torch.testing.assert_close(logits,model.logits(p[:3]))
                with torch.no_grad():
                    for param in model.correction.parameters():
                        param.zero_()
                    torch.testing.assert_close(model.expert_values(p[:3]),((p[:3,None]-p)*n).sum(-1))
