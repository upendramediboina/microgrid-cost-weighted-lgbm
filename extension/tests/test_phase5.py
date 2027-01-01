"""Automated verification tests for Phase 5 final test outputs."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "extension" / "reports" / "phase5"


class TestPhase5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.s = json.loads((OUT_DIR / "phase5_summary.json").read_text(encoding="utf-8"))
        cls.df = pd.read_csv(OUT_DIR / "phase5_test_all.csv")

    def test_stage1_7_unchanged_and_frozen_used(self) -> None:
        self.assertTrue(self.s["stage1_7_unchanged_verified"])
        self.assertIn("frozen_pretest_protocol.json", self.s["frozen_protocol_used"])

    def test_both_tie_aware_modes_and_cis_present(self) -> None:
        for col in ("opt_soc_ta_0.1", "opt_soc_ta_1.0", "opt_soc_ta_10.0", "cl_ta_0.1", "cl_ta_1.0", "cl_ta_10.0", "f1_ci95_lo", "f1_ci95_hi", "sav_ci95_lo", "sav_ci95_hi", "cl_terminal_soc_value_yen"):
            self.assertIn(col, self.df.columns)
            self.assertFalse(self.df[col].isna().any(), msg=f"NaN in {col}")

    def test_paired_diffs_and_sensitivity_saved(self) -> None:
        for sid in ("tou_1x", "spot_1x"):
            pd_df = pd.read_csv(OUT_DIR / f"phase5_paired_diffs_{sid}.csv")
            for req in ("xgb__with_soc", "lgbm_plain__with_soc", "rule__with_soc"):
                self.assertIn(req, set(pd_df["comparison_model"]))
            sens = pd.read_csv(OUT_DIR / f"phase5_sensitivity_{sid}.csv")
            self.assertEqual(len(sens), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
