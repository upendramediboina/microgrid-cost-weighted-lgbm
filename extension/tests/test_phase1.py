"""Automated verification tests for Phase 1 Audit."""

import json
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "extension" / "reports" / "phase1"


class TestPhase1Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rep = json.loads((OUT_DIR / "phase1_audit_report.json").read_text(encoding="utf-8"))
        cls.tie = pd.read_csv(OUT_DIR / "tie_break_audit.csv")

    def test_stage1_7_unchanged(self) -> None:
        self.assertTrue(self.rep["stage1_7_unchanged_verified"])
        self.assertGreater(self.rep["stage1_7_files_monitored"], 20)

    def test_zero_feature_leakage_and_valid_tariffs(self) -> None:
        self.assertTrue(self.rep["leakage_audit"]["stage3_causal_perturbation_passed"])
        self.assertEqual(self.rep["label_and_economics_audit"]["tariff_mismatches_out_of_29040"], 0)
        self.assertEqual(self.rep["label_and_economics_audit"]["label_deadband_mismatches"], 0)
        self.assertTrue(self.rep["leakage_audit"]["stage5_weights_strictly_in_train"])
        self.assertTrue(self.rep["leakage_audit"]["stage7_weights_strictly_in_trainval"])

    def test_physics_residuals_and_limits(self) -> None:
        ph = self.rep["label_and_economics_audit"]["physics"]
        self.assertLess(ph["max_ac_balance_residual_kw"], 1e-6)
        self.assertLess(ph["max_soc_dynamics_residual_kwh"], 1e-6)
        self.assertLess(ph["max_soc_continuity_residual_pct"], 1e-6)
        self.assertLess(ph["max_simultaneous_cd_kw"], 1e-6)
        self.assertGreaterEqual(ph["min_soc_pct"], 30.0 - 1e-4)
        self.assertLessEqual(ph["max_soc_pct"], 95.0 + 1e-4)

    def test_tie_break_all_5_schemes_match_cost(self) -> None:
        self.assertEqual(len(self.tie), 5)
        # Original fast HiGHS re-solve must match Stage 2 labels 100.00%
        orig = self.tie.loc[self.tie["scheme"] == "orig_late_chg_early_dis"].iloc[0]
        self.assertEqual(int(orig["hours_changed_vs_stage2"]), 0)
        # All tie-breakers should stay within ~¥500 out of ¥331M (<0.0002%)
        self.assertLess(float(self.tie["cost_diff_vs_orig_yen"].abs().max()), 500.0)

    def test_lookup_table_saved_and_accurate(self) -> None:
        self.assertTrue((OUT_DIR / "lookup_month_hour_holiday.csv").exists())
        lu_t = self.rep["lookup_month_hour_holiday_audit"]["trainval_to_test"]
        self.assertEqual(lu_t["unseen_rows"], 0)
        self.assertGreater(lu_t["macro_f1"], 0.99)

    def test_splits_strictly_non_overlapping(self) -> None:
        self.assertTrue(self.rep["split_and_soc_audit"]["strict_non_overlap"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
