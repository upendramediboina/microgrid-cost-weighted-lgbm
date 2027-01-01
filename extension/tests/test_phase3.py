"""Automated verification tests for Phase 3 (6 scenarios + causal day-ahead leakage proof)."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from extension.phase3_scenarios import SCENARIOS, build_scenario_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCEN_DIR = PROJECT_ROOT / "extension" / "data" / "processed" / "scenarios"
OUT_DIR = PROJECT_ROOT / "extension" / "reports" / "phase3"


class TestPhase3Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads((OUT_DIR / "phase3_scenarios_audit.json").read_text(encoding="utf-8"))

    def test_six_scenarios_created_and_labeled(self) -> None:
        self.assertEqual(len(self.audit["scenarios"]), 6)
        self.assertTrue(self.audit["stage1_7_unchanged_verified"])
        for s in self.audit["scenarios"]:
            if s["id"] == "tou_1x":
                self.assertFalse(s["is_simulated"])
            else:
                self.assertTrue(s["is_simulated"])

    def test_physics_and_weights_all_scenarios(self) -> None:
        for s in SCENARIOS:
            sid = s["id"]
            d = SCEN_DIR / sid
            lp = pd.read_csv(d / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
            wt = pd.read_csv(d / "weights_train.csv", index_col="timestamp", parse_dates=True)
            wtv = pd.read_csv(d / "weights_trainval.csv", index_col="timestamp", parse_dates=True)

            self.assertGreaterEqual(lp["opt_soc_start_pct"].min(), 30.0 - 1e-4)
            self.assertLessEqual(lp["opt_soc_start_pct"].max(), 95.0 + 1e-4)
            v = lp["is_valid_label"] == 1
            bal = (
                lp.loc[v, "opt_grid_kw"] + lp.loc[v, "scaled_solar_kw"] + lp.loc[v, "opt_discharge_kw"]
                - (lp.loc[v, "building_load_kw"] + lp.loc[v, "opt_charge_kw"] + lp.loc[v, "opt_curtail_kw"])
            ).abs()
            self.assertLess(float(bal.max()), 1e-4)
            self.assertLessEqual(wt.index.max(), pd.Timestamp("2016-04-30 23:00:00"))
            self.assertLessEqual(wtv.index.max(), pd.Timestamp("2017-04-30 23:00:00"))
            self.assertAlmostEqual(float(wt["cost_weight"].mean()), 1.0, places=5)
            self.assertAlmostEqual(float(wtv["cost_weight"].mean()), 1.0, places=5)

    def test_day_ahead_causal_perturbation_no_leakage(self) -> None:
        """Corrupt load/solar >= t0, ALL prices on days > day(t0), and ALL labels -> X[t0] identical!"""
        lp = pd.read_csv(SCEN_DIR / "spot_1x" / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
        X_orig = build_scenario_features(lp, "price_yen_kwh", "scaled_solar_kw", "opt_soc_start_pct")

        rng = np.random.default_rng(7)
        for pos in rng.choice(np.arange(200, len(lp) - 200), size=6, replace=False):
            t0 = lp.index[pos]
            day0 = t0.normalize()
            pert = lp.copy()
            # Corrupt load and solar at t >= t0
            pert.loc[pert.index >= t0, ["building_load_kw", "scaled_solar_kw", "solar_kw"]] = 9.99e6
            # Corrupt ALL prices strictly AFTER day(t0) (delivery day D+1 onward!)
            pert.loc[pert.index.normalize() > day0, "price_yen_kwh"] = 9999.0
            # Corrupt SOC strictly AFTER t0
            pert.loc[pert.index > t0, "opt_soc_start_pct"] = -999.0
            # Corrupt ALL labels
            pert["action_id"] = 99

            Xp = build_scenario_features(pert, "price_yen_kwh", "scaled_solar_kw", "opt_soc_start_pct")
            np.testing.assert_allclose(
                X_orig.loc[:t0].to_numpy(dtype=float),
                Xp.loc[:t0].to_numpy(dtype=float),
                rtol=0.0, atol=1e-12, equal_nan=True,
                err_msg=f"Leakage detected at {t0}!",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
