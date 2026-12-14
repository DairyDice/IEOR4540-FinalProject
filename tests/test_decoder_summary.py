import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from decoder_summary import aggregate


class DecoderSummaryTest(unittest.TestCase):
    def test_paired_wins_and_ratio_of_means(self):
        data = [dict(pe_mae=p, m2_mae=m, decoder_mae=d, archived_mae=a)
                for p, m, d, a in [(2, 4, 1, 1), (8, 5, 6, 7), (5, 7, 5, 4)]]
        result = aggregate(data, "mae", "test")
        self.assertEqual(result["wins_vs_both"], 1)
        self.assertEqual(result["wins_vs_pe"], 2)
        self.assertEqual(result["wins_vs_m2"], 2)
        self.assertEqual(result["wins_vs_archived"], 1)
        self.assertAlmostEqual(result["gain_pct_vs_pe"], 20.)
        self.assertAlmostEqual(result["gain_pct_vs_m2"], 25.)
