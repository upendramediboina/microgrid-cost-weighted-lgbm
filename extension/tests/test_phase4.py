"""Automated verification tests for Phase 4 (tie-break, tie-aware regrets, validation-only selection)."""

import json
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "extension" / "reports" / "phase4"
SCEN_DIR = PROJECT_ROOT / "extension" / "data" / "processed" / "scenarios"


class TestPhase4(unittest.TestCase):
    def test_phase4a_spot_tiebreak_and_val_regrets(self) -> None:
        rep = json.loads((OUT_DIR / "phase4a_tiebreak_and_regrets.json").read_text(encoding="utf-8"))
        self.assertTrue(rep["stage1_7_unchanged_verified"])
        self.assertFalse(rep["test_set_touched"])
        tb = pd.read_csv(OUT_DIR / "spot_1x_tie_break_audit.csv")
        self.assertEqual(len(tb), 5)
        for sid in ("tou_1x", "spot_1x"):
            reg = pd.read_csv(SCEN_DIR / sid / "val_action_regrets.csv", index_col="timestamp", parse_dates=True)
            self.assertGreaterEqual(reg.index.min(), pd.Timestamp("2016-05-01"))
            self.assertLessEqual(reg.index.max(), pd.Timestamp("2017-04-30 23:00:00"))

    def test_phase4b_val_only_no_test_eval(self) -> None:
        s = json.loads((OUT_DIR / "phase4b_summary.json").read_text(encoding="utf-8"))
        self.assertFalse(s["test_set_evaluated"])
        self.assertTrue(s["stage1_7_unchanged_verified"])
        self.assertEqual(s["scenarios_trained"], ["tou_1x", "spot_1x"])
        df = pd.read_csv(OUT_DIR / "phase4_val_all.csv")
        self.assertTrue((df["scenario"].isin(["tou_1x", "spot_1x"])).all())
        for col in ("val_macro_f1", "tie_aware_acc_0.1", "tie_aware_acc_1.0", "tie_aware_acc_10.0", "cl_oracle_capture_pct"):
            self.assertFalse(df[col].isna().any(), msg=f"NaN in {col}")

    def test_spot_no_soc_uses_spot_price_not_tou(self) -> None:
        df = pd.read_csv(OUT_DIR / "phase4_val_spot_1x.csv")
        # Sanity check: a model with 0.87+ macro F1 on spot_1x no_soc should NOT have ~10% capture!
        xgb_ns = df[(df["model"] == "XGBoost") & (df["soc_mode"] == "no_soc")].iloc[0]
        self.assertGreater(float(xgb_ns["cl_oracle_capture_pct"]), 50.0)
        # Also verify oracle actions through simulate_actions with price_yen_kwh match LP oracle cost
        from src.evaluation import simulate_actions
        lp = pd.read_csv(SCEN_DIR / "spot_1x" / "lp_timeline.csv", index_col="timestamp", parse_dates=True).loc["2016-05-01":"2017-04-30"]
        sim_df = lp.copy()
        sim_df["tariff_yen_kwh"] = sim_df["price_yen_kwh"]
        sim_df["solar_kw"] = sim_df["scaled_solar_kw"]
        o_acts = lp["action_id"].where(lp["is_valid_label"] == 1, 1).astype(int).to_numpy()
        sim = simulate_actions(sim_df, o_acts, closed_loop=True)
        vm = lp["is_valid_label"] == 1
        lp_cost = float((lp.loc[vm, "opt_grid_kw"] * lp.loc[vm, "price_yen_kwh"]).sum())
        # Allow 0.1% tolerance because discrete 90 kW execution swaps partial-hour order vs LP
        self.assertLess(abs(sim["purchase_cost_yen"] - lp_cost) / lp_cost, 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
