"""Automated verification tests for Stage 7 final one-shot test."""

import json
import unittest

import numpy as np
import pandas as pd

from src import config


class TestStage7(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = json.loads(config.STAGE7_RESULTS_JSON.read_text(encoding="utf-8"))
        cls.traces = pd.read_csv(config.STAGE7_REPORTS_DIR / "stage7_closed_loop_traces.csv", index_col="timestamp", parse_dates=True)

    def test_trainval_weights_never_touched_test(self) -> None:
        w = pd.read_csv(config.STAGE7_TRAINVAL_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)
        self.assertLessEqual(w.index.max(), pd.Timestamp(config.VAL_END))
        self.assertAlmostEqual(float(w["cost_weight"].mean()), 1.0, places=5)

    def test_final_models_saved(self) -> None:
        self.assertTrue((config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib").exists())
        self.assertTrue((config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib").exists())

    def test_closed_loop_soc_and_power_within_physical_limits(self) -> None:
        soc = self.traces["cw_lgbm_cl_soc_start_pct"]
        p = self.traces["cw_lgbm_cl_battery_kw"]
        self.assertGreaterEqual(float(soc.min()), config.BATTERY_SOC_MIN_PCT - 1e-6)
        self.assertLessEqual(float(soc.max()), config.BATTERY_SOC_MAX_PCT + 1e-6)
        self.assertGreaterEqual(float(p.min()), -config.BATTERY_MAX_POWER_KW - 1e-6)
        self.assertLessEqual(float(p.max()), config.BATTERY_MAX_POWER_KW + 1e-6)

    def test_both_modes_reported_for_all_models(self) -> None:
        self.assertEqual(len(self.res["models"]), 4)
        for m in self.res["models"]:
            self.assertIn("mode_a_opt_soc", m)
            self.assertIn("mode_b_closed_loop", m)
            self.assertTrue(np.isfinite(m["mode_a_opt_soc"]["macro_f1"]))
            self.assertTrue(np.isfinite(m["mode_b_closed_loop"]["macro_f1"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
