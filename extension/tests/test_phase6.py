"""Unit tests verifying Phase 6 outputs, arithmetic identities, and immutability."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from extension.phase3_scenarios import verify_stage1_7_untouched

OUT = PROJECT_ROOT / "extension" / "reports" / "phase6"
P5 = PROJECT_ROOT / "extension" / "reports" / "phase5"


class TestPhase6(unittest.TestCase):
    def test_outputs_exist_and_stage1_7_untouched(self) -> None:
        verify_stage1_7_untouched()
        summary = json.loads((OUT / "phase6_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["stage1_7_unchanged_verified"])
        self.assertTrue(summary["phase5_unchanged_verified"])
        for png in ("phase6_shap_comparison.png", "phase6_error_analysis.png", "phase6_diagnostic_ablation.png"):
            p = OUT / png
            self.assertTrue(p.exists() and p.stat().st_size > 10000, f"Missing plot: {png}")

    def test_terminal_credit_identity_and_ranking(self) -> None:
        for sid in ("tou_1x", "spot_1x"):
            df = pd.read_csv(OUT / f"phase6_savings_with_without_credit_{sid}.csv")
            self.assertEqual(len(df), 19)
            recon = df["raw_net_savings_yen_no_credit"] + df["terminal_soc_credit_yen"] - df["init_soc_debit_yen"]
            max_diff = (recon - df["adj_net_savings_yen_with_credit"]).abs().max()
            self.assertLessEqual(max_diff, 0.05, f"{sid} terminal credit identity mismatch: {max_diff}")
        tou = pd.read_csv(OUT / "phase6_savings_with_without_credit_tou_1x.csv")
        best_raw = tou.loc[tou["raw_net_savings_yen_no_credit"].idxmax()]
        self.assertNotEqual(best_raw["key"], "rule__with_soc")

    def test_bootstrap_audit_preserves_old_values(self) -> None:
        for sid in ("tou_1x", "spot_1x"):
            ba = pd.read_csv(OUT / f"phase6_bootstrap_audit_{sid}.csv")
            p5 = pd.read_csv(P5 / f"phase5_test_{sid}.csv").set_index("key")
            for _, r in ba.iterrows():
                self.assertAlmostEqual(float(r["p5_old_cap_ci95_lo"]), float(p5.loc[r["key"], "cap_ci95_lo"]), places=2)
                self.assertAlmostEqual(float(r["p5_old_cap_ci95_hi"]), float(p5.loc[r["key"], "cap_ci95_hi"]), places=2)

    def test_shap_and_error_breakdowns_complete(self) -> None:
        for sid in ("tou_1x", "spot_1x"):
            for mk in ("lgbm_cw", "lgbm_plain", "xgb"):
                sh = pd.read_csv(OUT / f"phase6_shap_{sid}_{mk}.csv")
                self.assertEqual(len(sh), 58)
                self.assertFalse(sh.isna().any().any())
                self.assertTrue((sh["mean_abs_shap_overall"] >= 0).all())
            eh = pd.read_csv(OUT / f"phase6_errors_by_hour_{sid}.csv")
            es = pd.read_csv(OUT / f"phase6_errors_by_season_{sid}.csv")
            for mk in ("lgbm_cw", "lgbm_plain", "xgb", "rule"):
                self.assertEqual(int(eh[eh["model"] == mk]["n_hours"].sum()), 8580)
                self.assertEqual(int(es[es["model"] == mk]["n_hours"].sum()), 8580)

    def test_diagnostics_labeled_and_complete(self) -> None:
        for sid in ("tou_1x", "spot_1x"):
            diag = pd.read_csv(OUT / f"phase6_diagnostic_trainval_{sid}.csv")
            self.assertEqual(len(diag), 12)
            self.assertTrue((diag["label"] == "DIAGNOSTIC_ONLY_TRAIN_VAL").all())
            self.assertFalse(diag.isna().any().any())


if __name__ == "__main__":
    unittest.main()
