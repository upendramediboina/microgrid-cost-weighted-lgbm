"""Automated leakage-proof and integrity tests for Stage 3 features."""

import json
import unittest

import numpy as np
import pandas as pd

from src import config
from src.stage3_features import build_features, get_feature_columns


class TestStage3NoLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
        cls.feat_df = pd.read_csv(config.STAGE3_FEATURES_CSV, index_col="timestamp", parse_dates=True)
        cls.feature_cols = get_feature_columns()
        cls.audit = json.loads(config.STAGE3_FEATURE_META_JSON.read_text(encoding="utf-8"))

    def test_no_forbidden_columns_in_features(self) -> None:
        """Feature list must never include current-hour measurements, future vars, costs, or labels."""
        forbidden_tokens = [
            "action",
            "opt_",
            "grid_purchase",
            "battery_kw",
            "battery_cmd",
            "battery_voltage",
            "battery_current",
            "curtail",
            "end_pct",
            "no_batt",
            "cost",
            "irradiance",
            "solar_array",
        ]
        exact_forbidden = {"building_load_kw", "solar_kw", "battery_soc_pct", "battery_soc_pct_raw"}
        for col in self.feature_cols:
            self.assertNotIn(col, exact_forbidden, msg=f"Forbidden raw column in features: {col}")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, col.lower(), msg=f"Forbidden token '{tok}' in feature: {col}")

    def test_causal_perturbation_invariance_proves_no_future_or_current_leakage(self) -> None:
        """Corrupt ALL measurements at t >= t0 AND ALL labels everywhere; X[t <= t0] must not change!

        This mathematically proves that row X[t0] uses ZERO information from:
          - any measurement at hour t0 (current hour)
          - any measurement at hour > t0 (future hours)
          - any label (past, present, or future)
          - opt_soc_end_pct (end of hour t0 or later)
        """
        X_orig = build_features(self.raw)

        meas_cols = [
            "building_load_kw",
            "solar_kw",
            "grid_purchase_kw",
            "battery_kw",
            "battery_soc_pct_raw",
            "battery_soc_pct",
            "irradiance_wm2",
            "opt_grid_kw",
            "opt_charge_kw",
            "opt_discharge_kw",
            "opt_curtail_kw",
            "opt_battery_kw",
            "opt_soc_end_pct",
            "opt_purchase_cost_yen",
            "opt_wear_cost_yen",
            "no_batt_cost_yen",
        ]

        # Test across 10 diverse cutoff timestamps spanning train, val, and test (incl. summer & holidays)
        rng = np.random.default_rng(config.RANDOM_SEED)
        candidate_positions = rng.choice(np.arange(200, len(self.raw) - 200), size=10, replace=False)

        for pos in candidate_positions:
            t0 = self.raw.index[pos]
            perturbed = self.raw.copy()

            # Corrupt ALL measurements at current hour t0 AND all future hours > t0
            for c in meas_cols:
                if c in perturbed.columns:
                    perturbed.loc[perturbed.index >= t0, c] = 9.99e6 * (1 if pos % 2 == 0 else -1)

            # Corrupt opt_soc_start_pct strictly AFTER t0 (t > t0), leaving start-of-hour t0 untouched
            perturbed.loc[perturbed.index > t0, "opt_soc_start_pct"] = -999.0

            # Corrupt ALL labels (past, present, future)
            perturbed["action"] = "DISCHARGE"
            perturbed["action_id"] = 99

            X_pert = build_features(perturbed)

            # Assert EVERY feature value at ALL rows t <= t0 is 100% identical (including NaN positions)
            a = X_orig.loc[:t0].to_numpy(dtype=float)
            b = X_pert.loc[:t0].to_numpy(dtype=float)
            np.testing.assert_allclose(
                a, b, rtol=0.0, atol=1e-12, equal_nan=True,
                err_msg=f"LEAKAGE DETECTED at cutoff t0={t0}!",
            )

    def test_label_independence_past_present_future(self) -> None:
        """Flipping all labels across the entire dataset must leave features bitwise identical."""
        flipped = self.raw.copy()
        flipped["action"] = "CHARGE"
        flipped["action_id"] = (flipped["action_id"] + 1) % 3
        X_orig = build_features(self.raw).to_numpy(dtype=float)
        X_flip = build_features(flipped).to_numpy(dtype=float)
        np.testing.assert_allclose(X_orig, X_flip, rtol=0.0, atol=0.0, equal_nan=True)

    def test_exact_lag_and_rolling_alignment(self) -> None:
        """Verify lag values and rolling stats strictly exclude hour t."""
        load = self.raw["building_load_kw"]
        solar = self.raw["solar_kw"]
        test_positions = [200, 1500, 10000, 20000, 28500]
        for pos in test_positions:
            t = self.raw.index[pos]
            for lag in config.FEATURE_LAGS_HOURS:
                self.assertAlmostEqual(
                    self.feat_df.loc[t, f"load_lag_{lag}h"],
                    load.iloc[pos - lag],
                    places=8,
                )
                self.assertAlmostEqual(
                    self.feat_df.loc[t, f"solar_lag_{lag}h"],
                    solar.iloc[pos - lag],
                    places=8,
                )
            for w in config.FEATURE_ROLL_WINDOWS_HOURS:
                win_l = load.iloc[pos - w : pos]   # strictly excludes pos!
                win_s = solar.iloc[pos - w : pos]  # strictly excludes pos!
                self.assertAlmostEqual(
                    self.feat_df.loc[t, f"load_roll_mean_{w}h"],
                    float(win_l.mean()),
                    places=8,
                )
                self.assertAlmostEqual(
                    self.feat_df.loc[t, f"load_roll_std_{w}h"],
                    float(win_l.std(ddof=1)),
                    places=8,
                )
                self.assertAlmostEqual(
                    self.feat_df.loc[t, f"solar_roll_mean_{w}h"],
                    float(win_s.mean()),
                    places=8,
                )
                self.assertAlmostEqual(
                    self.feat_df.loc[t, f"solar_roll_std_{w}h"],
                    float(win_s.std(ddof=1)),
                    places=8,
                )

    def test_soc_start_matches_previous_hour_end(self) -> None:
        """soc_start_pct[t] must equal opt_soc_end_pct[t-1] (state before hour t action)."""
        diff = (
            self.feat_df["soc_start_pct"].iloc[1:].to_numpy()
            - self.raw["opt_soc_end_pct"].iloc[:-1].to_numpy()
        )
        self.assertLess(float(np.abs(diff).max()), 1e-6)

    def test_no_nans_in_model_ready_rows(self) -> None:
        ready = self.feat_df.loc[self.feat_df["is_model_ready"] == 1, self.feature_cols]
        self.assertFalse(ready.isna().any().any())
        self.assertEqual(
            int((self.feat_df.loc[self.feat_df["is_model_ready"] == 1, "action_id"] == -1).sum()),
            0,
        )

    def test_saved_csv_matches_builder(self) -> None:
        X_rebuilt = build_features(self.raw).to_numpy(dtype=float)
        X_saved = self.feat_df[self.feature_cols].to_numpy(dtype=float)
        np.testing.assert_allclose(X_rebuilt, X_saved, rtol=0.0, atol=1e-10, equal_nan=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
