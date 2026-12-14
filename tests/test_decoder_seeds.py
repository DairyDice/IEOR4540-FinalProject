import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from decoder_seed_results import comparisons, summaries, MESHES, ROOTS, METRICS


class TestDecoderSeeds(unittest.TestCase):
    def test_match_and_stratify(self):
        measured, refs = [], []
        for i, mesh in enumerate(MESHES):
            for seed in ROOTS:
                refs.append(dict(mesh=mesh, seed=seed, name=mesh, stage="screen" if i < 2 else "new",
                                 **{f"{key}_{m}": 2 if key=="m2" else 4
                                    for m in METRICS[:3] for key in ("pe","m2")}))
                for model, value in [("pe", 3 if seed==4540 else 4), ("M2",2),
                                     ("favor_decoder", 1 if seed==4540 else 3)]:
                    measured.append(dict(mesh=mesh, seed=seed, model=model,
                                         **{m:value for m in METRICS}))
        stats, meshes, sensitivity = summaries(comparisons(measured[::-1], refs))
        scores = {r["group"]:r for r in stats if r["metric"]=="mae"}
        self.assertEqual(scores["all"]["wins_vs_both"], 12)
        self.assertEqual(scores["repeats"]["wins_vs_both"], 0)
        self.assertEqual(scores["post_freeze"]["count"], 30)
        self.assertEqual(scores["all"]["archived"], 4)
        self.assertAlmostEqual(scores["all"]["pe"], 11/3)
        self.assertEqual(len(meshes), 12)
        self.assertTrue(all(r["count"]==33 for r in sensitivity))
        with self.assertRaises(AssertionError):
            comparisons(measured[:-1]+measured[:1], refs)
