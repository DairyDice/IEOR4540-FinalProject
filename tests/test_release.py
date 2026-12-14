"""The published reference tables must be usable without the original Git history."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import verify_release


class ReleaseTests(unittest.TestCase):
    def test_reference_tables_without_git(self):
        from scripts.phase1 import archived
        with patch("subprocess.check_output", side_effect=AssertionError("git called")):
            rows = [row for p in sorted(Path("reports/formal").glob("*.csv"))
                    for row in archived(p.stem)]
            self.assertEqual(len({r["id"] for r in rows}), 74)
            p = Path("reports/v2_phase1/new_fits.csv")
            self.assertEqual(verify_release.frozen_bytes(p, "339a6b5"), p.read_bytes())
            with self.assertRaises(ValueError):
                verify_release.frozen_bytes(p, "5572ef2")

    def test_modified_table_rejected(self):
        name = Path("reports/formal/thingi-40443.csv")
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp) / name
            altered.parent.mkdir(parents=True)
            altered.write_bytes(name.read_bytes() + b"changed")
            with patch.object(verify_release, "ROOT", Path(tmp)):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    verify_release.frozen_bytes(name, "5572ef2")
