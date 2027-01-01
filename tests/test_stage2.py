"""Automated verification tests for Stage 2 rolling LP labels."""

import json
import unittest

import numpy as np
import pandas as pd

from src import config
from src.stage2_labels import label_from_power, solve_window_lp


class TestStage2Labels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
        cls.audit = json.loads(config.STAGE2_AUDIT_JSON.read_text(encoding="utf-8"))
        cls.valid = cls.df.loc[cls.df["is_valid_label"] == 1].copy()

    def test_row_count_and_index_match_stage1(self) -> None:
        s1 = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)
        self.assertEqual(len(self.df), len(s1))
        self.assertTrue((self.df.index == s1.index).all())

    def test_soc_limits_strictly_respected(self) -> None:
        eps = 1e-4
        self.assertGreaterEqual(self.df["opt_soc_start_pct"].min(), config.BATTERY_SOC_MIN_PCT - eps)
        self.assertLessEqual(self.df["opt_soc_start_pct"].max(), config.BATTERY_SOC_MAX_PCT + eps)
        self.assertGreaterEqual(self.df["opt_soc_end_pct"].min(), config.BATTERY_SOC_MIN_PCT - eps)
        self.assertLessEqual(self.df["opt_soc_end_pct"].max(), config.BATTERY_SOC_MAX_PCT + eps)

    def test_power_limits_and_no_export(self) -> None:
        eps = 1e-5
        self.assertGreaterEqual(self.valid["opt_grid_kw"].min(), -eps)
        self.assertGreaterEqual(self.valid["opt_curtail_kw"].min(), -eps)
        self.assertGreaterEqual(self.valid["opt_charge_kw"].min(), -eps)
        self.assertLessEqual(self.valid["opt_charge_kw"].max(), config.BATTERY_MAX_POWER_KW + eps)
        self.assertGreaterEqual(self.valid["opt_discharge_kw"].min(), -eps)
        self.assertLessEqual(self.valid["opt_discharge_kw"].max(), config.BATTERY_MAX_POWER_KW + eps)

    def test_no_simultaneous_charge_and_discharge(self) -> None:
        simul = np.minimum(self.valid["opt_charge_kw"], self.valid["opt_discharge_kw"])
        self.assertLess(float(simul.max()), 1e-5)

    def test_energy_balance_and_soc_dynamics(self) -> None:
        bal = (
            self.valid["opt_grid_kw"]
            + self.valid["solar_kw"]
            + self.valid["opt_discharge_kw"]
            - (self.valid["building_load_kw"] + self.valid["opt_charge_kw"] + self.valid["opt_curtail_kw"])
        ).abs()
        self.assertLess(float(bal.max()), 1e-4)

        e_start = self.valid["opt_soc_start_pct"] / 100.0 * config.BATTERY_CAPACITY_KWH
        e_end = self.valid["opt_soc_end_pct"] / 100.0 * config.BATTERY_CAPACITY_KWH
        dyn = (
            e_end
            - (
                e_start
                + config.BATTERY_EFF_ONE_WAY * self.valid["opt_charge_kw"]
                - self.valid["opt_discharge_kw"] / config.BATTERY_EFF_ONE_WAY
            )
        ).abs()
        self.assertLess(float(dyn.max()), 1e-4)

        # Continuity across every consecutive hour (including maintenance gaps)
        cont = (self.df["opt_soc_start_pct"].iloc[1:].to_numpy() - self.df["opt_soc_end_pct"].iloc[:-1].to_numpy())
        self.assertLess(float(np.abs(cont).max()), 1e-5)

    def test_action_labels_match_optimal_power(self) -> None:
        db = config.ACTION_HOLD_DEADBAND_KW
        p = self.valid["opt_battery_kw"]
        act = self.valid["action"]
        self.assertTrue((act[p <= -db] == "CHARGE").all())
        self.assertTrue((act[p >= db] == "DISCHARGE").all())
        self.assertTrue((act[p.abs() < db] == "HOLD").all())
        # Maintenance gaps must be excluded
        gaps = self.df.loc[self.df["is_valid_label"] == 0]
        self.assertEqual(len(gaps), 36)
        self.assertTrue(gaps["action"].isna().all())
        self.assertTrue((gaps["action_id"] == -1).all())

    def test_beats_no_battery_baseline_cost(self) -> None:
        econ = self.audit["economics_full_dataset"]
        self.assertLess(econ["lp_oracle_purchase_cost_yen"], econ["no_battery_purchase_cost_yen"])
        self.assertGreater(econ["net_savings_after_wear_yen"], 0.0)

    def test_tie_break_determinism(self) -> None:
        # Flat tariff holiday (all 14 ¥/kWh) followed by regular weekday (20 ¥/kWh)
        load = np.full(48, 700.0)
        solar = np.zeros(48)
        tariff = np.array([14.0] * 24 + [14.0] * 8 + [20.0] * 14 + [14.0] * 2)
        valid = np.ones(48, dtype=bool)
        s1 = solve_window_lp(load, solar, tariff, valid, init_soc_frac=0.5, reverse_add_order=False)
        s2 = solve_window_lp(load, solar, tariff, valid, init_soc_frac=0.5, reverse_add_order=True)
        a1, _ = label_from_power(s1["battery_kw"], valid)
        a2, _ = label_from_power(s2["battery_kw"], valid)
        self.assertTrue(np.array_equal(a1, a2))
        self.assertLess(float(np.max(np.abs(s1["battery_kw"] - s2["battery_kw"]))), 1e-4)
        # Verify "charge as late as possible": charges right before hour 32 (price jump), not hour 0
        charge_hours = np.where(a1 == "CHARGE")[0]
        self.assertTrue(len(charge_hours) > 0)
        self.assertTrue((charge_hours >= 28).all(), msg=f"Expected late charging near h=32, got {charge_hours}")
        # Verify "discharge as early as possible": starts right at hour 32
        dis_hours = np.where(a1 == "DISCHARGE")[0]
        self.assertEqual(int(dis_hours[0]), 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
