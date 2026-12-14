"""Protect contrast direction, ddof and rank ties in the robustness analysis."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from phase2_results import CFG, METRICS, SEEDS, summarize


class PairedSummary(unittest.TestCase):
    def test_deltas_sample_sd_and_ties(self):
        rows={}
        for mesh in CFG["meshes"]:
            for i,seed in enumerate(SEEDS):
                for method,v in [("random",2),("fps",3),("curvature",2+i)]:
                    rows[mesh,seed,method]={**dict.fromkeys(METRICS,str(v)),"origin":"fixture","reconstructed":"True"}
        means,pairs,contrasts,ranks=summarize(rows)
        self.assertEqual(len(means),12)
        self.assertEqual([r["delta_mae"] for r in pairs if r["mesh"]=="thingi-36069" and r["comparator"]=="fps"],[-1,0,1])
        self.assertEqual((contrasts[0]["delta_mean"],contrasts[0]["delta_sd"]),(0,1))
        self.assertEqual((contrasts[1]["delta_mean"],contrasts[1]["delta_sd"]),(1,1))
        self.assertEqual((ranks[0]["random_rank"],ranks[0]["curvature_rank"],ranks[0]["fps_rank"]),(1,1,3))
