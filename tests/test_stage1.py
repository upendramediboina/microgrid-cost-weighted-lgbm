"""Automated verification tests for Stage 1 cleaned dataset."""

import json
import unittest

import pandas as pd

from src import config


class TestStage1Clean(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)
        cls.gap_log = pd.read_csv(config.STAGE1_GAP_LOG_CSV)
        cls.audit = json.loads(config.STAGE1_AUDIT_JSON.read_text(encoding="utf-8"))

    def test_hourly_continuity_no_duplicates(self) -> None:
        self.assertEqual(self.df.index.duplicated().sum(), 0)
        expected = pd.date_range(self.df.index.min(), self.df.index.max(), freq="h")
        self.assertEqual(len(self.df), len(expected))
        self.assertTrue((self.df.index == expected).all())

    def test_no_missing_sentinel_left(self) -> None:
        num_cols = self.df.select_dtypes("number").columns
        for c in num_cols:
            self.assertEqual(int((self.df[c] == config.MISSING_SENTINEL).sum()), 0, msg=f"Sentinel left in {c}")

    def test_short_gaps_filled_long_gaps_preserved(self) -> None:
        # Interpolated runs must all be <= 2 hours
        interp = self.gap_log[self.gap_log["action"] == "interpolated_linear"]
        self.assertTrue((interp["length_hours"] <= config.MAX_INTERP_GAP_HOURS).all())
        # Long runs must all be > 2 hours and remain NaN in cleaned file
        long_gaps = self.gap_log[self.gap_log["action"] == "unfilled_long_gap"]
        self.assertTrue((long_gaps["length_hours"] > config.MAX_INTERP_GAP_HOURS).all())
        for _, row in long_gaps.iterrows():
            sub = self.df.loc[row["start"]:row["end"], row["column"]]
            self.assertTrue(sub.isna().all(), msg=f"Long gap was unexpectedly filled: {row.to_dict()}")

    def test_solar_non_negative(self) -> None:
        sol = self.df["solar_kw"].dropna()
        self.assertGreaterEqual(sol.min(), 0.0)

    def test_battery_within_physical_power_limits(self) -> None:
        bp = self.df["battery_kw"].dropna()
        self.assertGreaterEqual(bp.min(), -config.BATTERY_MAX_POWER_KW)
        self.assertLessEqual(bp.max(), config.BATTERY_MAX_POWER_KW)

    def test_battery_sign_verified(self) -> None:
        corr = self.audit["battery_sign_verification"]["soc_t_minus_prev"]["corr_batt_dsoc"]
        self.assertLess(corr, -0.85)
        jt = self.audit["battery_sign_verification"]["power_balance_jump_test"]
        self.assertLess(jt["med_abs_dload_plus_sign_kw"], jt["med_abs_dload_minus_sign_kw"] * 0.5)

    def test_building_load_power_balance(self) -> None:
        valid = self.df[["building_load_kw", "grid_purchase_kw", "solar_kw", "battery_kw"]].dropna()
        residual = (
            valid["building_load_kw"]
            - (valid["grid_purchase_kw"] + valid["solar_kw"] + valid["battery_kw"])
        ).abs()
        self.assertLess(residual.max(), 1e-6)
        self.assertEqual(int((valid["building_load_kw"] < 0).sum()), 0)

    def test_tariff_rules_spot_checks(self) -> None:
        self.assertFalse(self.df["tariff_yen_kwh"].isna().any())
        # Regular winter weekday 10:00 -> daytime (17.96 + 0.75 = 18.71 in Jan 2015)
        self.assertEqual(self.df.loc["2015-01-05 10:00", "tariff_tier"], "daytime")
        self.assertAlmostEqual(self.df.loc["2015-01-05 10:00", "tariff_yen_kwh"], 17.96 + 0.75, places=4)
        # Extra low-price date Jan 2 10:00 -> nighttime (12.45 + 0.75 = 13.20 in Jan 2015)
        self.assertEqual(self.df.loc["2015-01-02 10:00", "tariff_tier"], "nighttime")
        self.assertAlmostEqual(self.df.loc["2015-01-02 10:00", "tariff_yen_kwh"], 12.45 + 0.75, places=4)
        # Sunday 14:00 in summer (2015-07-05 is Sunday) -> nighttime
        self.assertEqual(self.df.loc["2015-07-05 14:00", "tariff_tier"], "nighttime")
        # Summer weekday 10:00 -> summer_daytime (19.36 + 1.58 = 20.94 in Jul 2015)
        self.assertEqual(self.df.loc["2015-07-06 10:00", "tariff_tier"], "summer_daytime")
        self.assertAlmostEqual(self.df.loc["2015-07-06 10:00", "tariff_yen_kwh"], 19.36 + 1.58, places=4)
        # Summer weekday 13:00..15:00 -> summer_peaktime (20.06 + 1.58 = 21.64 in Jul 2015)
        for hr in ("13:00", "14:00", "15:00"):
            self.assertEqual(self.df.loc[f"2015-07-06 {hr}", "tariff_tier"], "summer_peaktime")
            self.assertAlmostEqual(self.df.loc[f"2015-07-06 {hr}", "tariff_yen_kwh"], 20.06 + 1.58, places=4)
        # Summer weekday 16:00 -> summer_daytime again
        self.assertEqual(self.df.loc["2015-07-06 16:00", "tariff_tier"], "summer_daytime")
        # Summer weekday 22:00 -> nighttime
        self.assertEqual(self.df.loc["2015-07-06 22:00", "tariff_tier"], "nighttime")
        # National holiday (2016-08-11 Mountain Day, Thursday) 14:00 -> nighttime
        self.assertEqual(self.df.loc["2016-08-11 14:00", "tariff_tier"], "nighttime")
        # Extra low-price date May 1 (2017-05-01 Monday) 10:00 -> nighttime
        self.assertEqual(self.df.loc["2017-05-01 10:00", "tariff_tier"], "nighttime")


if __name__ == "__main__":
    unittest.main(verbosity=2)
