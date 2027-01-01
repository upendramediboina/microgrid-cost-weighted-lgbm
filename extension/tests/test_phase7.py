"""Unit tests verifying Phase 7 paper draft, provenance, immutability, and extra stats."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from extension.phase3_scenarios import verify_stage1_7_untouched

PAPER = PROJECT_ROOT / "extension" / "paper" / "paper_draft.md"
PROV = PROJECT_ROOT / "extension" / "paper" / "number_provenance.md"
P7 = PROJECT_ROOT / "extension" / "reports" / "phase7"


class TestPhase7(unittest.TestCase):
    def test_stage1_7_unchanged_and_files_exist(self) -> None:
        verify_stage1_7_untouched()
        for p in (PAPER, PROV, PROJECT_ROOT / "app.py", PROJECT_ROOT / "README.md", PROJECT_ROOT / "requirements.txt"):
            self.assertTrue(p.exists() and p.stat().st_size > 200, f"Missing/empty: {p}")

    def test_paired_diffs_1w_4w_complete_and_tagged(self) -> None:
        for sid in ("tou_1x", "spot_1x"):
            df = pd.read_csv(P7 / f"phase7_paired_diffs_1w_4w_{sid}.csv")
            self.assertEqual(len(df), 9)
            self.assertTrue((df["analysis_tag"] == "EXTRA_POST_TEST_ANALYSIS").all())
            self.assertFalse(df.isna().any().any())
            # 4w CI must bracket valid range
            self.assertTrue((df["ci95_4w_lo_yen"] <= df["ci95_4w_hi_yen"]).all())
            self.assertTrue((df["ci95_1w_lo_yen"] <= df["ci95_1w_hi_yen"]).all())

    def test_every_reference_has_link_and_no_hype_claims(self) -> None:
        text = PAPER.read_text(encoding="utf-8")
        refs_section = text.split("## References", 1)[1]
        ref_lines = [ln.strip() for ln in refs_section.splitlines() if re.match(r"^\d+\.", ln.strip())]
        self.assertEqual(len(ref_lines), 12)
        for ln in ref_lines:
            self.assertIn("http", ln, f"Reference missing URL/DOI link: {ln}")
        # Required disclosures present
        for phrase in (
            "already viewed once in Stage 7",
            "SIMULATED",
            "extra post-test analysis",
            "DIAGNOSTIC ONLY",
            "no statistically supported advantage",
            "do not** use one-step tie-aware accuracy",
        ):
            self.assertIn(phrase.lower(), text.lower(), f"Missing required disclosure: {phrase}")

    def test_provenance_table_exists_and_references_real_files(self) -> None:
        prov_text = PROV.read_text(encoding="utf-8")
        paths = re.findall(r"`((?:extension|reports|src)/[^`\s]+\.(?:csv|json|py))`", prov_text)
        checked = 0
        for rel in set(paths):
            if "{" in rel:
                continue
            self.assertTrue((PROJECT_ROOT / rel).exists(), f"Provenance references missing file: {rel}")
            checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_requirements_all_pinned(self) -> None:
        reqs = [ln.strip() for ln in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        self.assertGreaterEqual(len(reqs), 15)
        for r in reqs:
            self.assertIn("==", r, f"Unpinned dependency: {r}")


if __name__ == "__main__":
    unittest.main()
