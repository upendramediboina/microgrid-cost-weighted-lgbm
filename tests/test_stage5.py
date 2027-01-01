"""Automated verification tests for Stage 5 cost weights, simulator, and models."""

import json
import unittest

import numpy as np
import pandas as pd

from src import config
from src.data_access import sha256_file
from src.evaluation import simulate_actions
from src.stage2_labels import solve_window_lp
from src.stage5_cost_weights import _solve_window_highs_fast


class TestStage5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cw_df = pd.read_csv(config.STAGE5_COST_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)
        cls.cw_audit = json.loads(config.STAGE5_COST_WEIGHTS_AUDIT_JSON.read_text(encoding="utf-8"))
        cls.res = json.loads(config.STAGE5_RESULTS_JSON.read_text(encoding="utf-8"))
        cls.lock = json.loads(config.STAGE4_TEST_LOCK_JSON.read_text(encoding="utf-8"))

    def test_highs_fast_matches_pulp_lp(self) -> None:
        """Verify fast scipy/HiGHS LP used for cost weights matches Stage 2 PuLP LP exactly."""
        df = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
        for s_idx in (200, 1500, 4200):
            sl = df.iloc[s_idx : s_idx + 48]
            l = sl["building_load_kw"].to_numpy(dtype=float)
            s = sl["solar_kw"].to_numpy(dtype=float)
            p = sl["tariff_yen_kwh"].to_numpy(dtype=float)
            v = (sl["is_valid_label"].to_numpy(dtype=int) == 1)
            e0 = float(sl["opt_soc_start_pct"].iloc[0]) / 100.0
            sol_pulp = solve_window_lp(l, s, p, v, init_soc_frac=e0)
            sol_fast = _solve_window_highs_fast(l, s, p, v, init_soc_frac=e0)
            self.assertTrue(sol_pulp["feasible"] and sol_fast["feasible"])
            self.assertAlmostEqual(sol_pulp["obj_value"], sol_fast["obj_value"], places=5)
            np.testing.assert_allclose(sol_pulp["battery_kw"], sol_fast["battery_kw"], atol=1e-4)

    def test_cost_weights_train_only_clipped_normalized(self) -> None:
        self.assertLessEqual(self.cw_df.index.max(), pd.Timestamp(config.TRAIN_END))
        self.assertEqual(len(self.cw_df), 11454)
        w = self.cw_df["cost_weight"].to_numpy(dtype=float)
        self.assertFalse(np.isnan(w).any())
        self.assertTrue(np.isfinite(w).all())
        self.assertGreater(w.min(), 0.0)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=5)
        self.assertTrue((self.cw_df["regret_best_wrong_yen"] >= 0.0).all())

    def test_simulator_respects_physical_limits(self) -> None:
        df = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
        val_df = df.loc[config.VAL_START:config.VAL_END]
        rng = np.random.default_rng(config.RANDOM_SEED)
        rand_acts = rng.integers(0, 3, size=len(val_df))
        sim = simulate_actions(val_df, rand_acts, closed_loop=True)
        self.assertGreaterEqual(sim["min_soc_pct"], config.BATTERY_SOC_MIN_PCT - 1e-6)
        self.assertLessEqual(sim["max_soc_pct"], config.BATTERY_SOC_MAX_PCT + 1e-6)
        self.assertLessEqual(float(sim["charge_kw_trace"].max()), config.BATTERY_MAX_POWER_KW + 1e-6)
        self.assertLessEqual(float(sim["discharge_kw_trace"].max()), config.BATTERY_MAX_POWER_KW + 1e-6)
        simul = np.minimum(sim["charge_kw_trace"], sim["discharge_kw_trace"])
        self.assertLess(float(simul.max()), 1e-6)

        # Executing exact oracle actions closed-loop should reproduce LP purchase cost closely
        oracle_acts = val_df["action_id"].fillna(1).astype(int).to_numpy()
        sim_o = simulate_actions(val_df, oracle_acts, closed_loop=True)
        lp_cost = float(val_df.loc[val_df["is_valid_label"] == 1, "opt_purchase_cost_yen"].sum())
        self.assertLess(abs(sim_o["purchase_cost_yen"] - lp_cost) / lp_cost, 1e-4)

    def test_all_nine_models_evaluated_on_val(self) -> None:
        self.assertEqual(len(self.res["models"]), 9)
        names = {m["model"] for m in self.res["models"]}
        for req in (
            "Majority Class",
            "Simple Rule (Naive TOU)",
            "k-NN (k=11, scaled)",
            "Random Forest",
            "XGBoost",
            "CatBoost",
            "LSTM (24h seq, scaled)",
            "LightGBM (plain)",
            "LightGBM (cost-weighted)",
        ):
            self.assertIn(req, names)

    def test_locked_test_set_untouched(self) -> None:
        self.assertTrue(self.lock["locked"])
        for fname, meta in self.lock["files"].items():
            self.assertEqual(sha256_file(config.LOCKED_TEST_DIR / fname), meta["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
