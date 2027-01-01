"""Automated verification tests for Stage 6 tuning loop & stopping rule."""

import json
import unittest

import pandas as pd

from src import config
from src.data_access import sha256_file


class TestStage6(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exp_df = pd.read_csv(config.STAGE6_EXPERIMENTS_CSV)
        cls.audit = json.loads(config.STAGE6_AUDIT_JSON.read_text(encoding="utf-8"))
        cls.frozen = json.loads(config.STAGE6_FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
        cls.lock = json.loads(config.STAGE4_TEST_LOCK_JSON.read_text(encoding="utf-8"))

    def test_experiments_logged_and_stopping_rule_respected(self) -> None:
        self.assertGreaterEqual(len(self.exp_df), 2)
        self.assertLessEqual(self.audit["rounds_executed"], 10)
        # Check stopping condition is valid
        self.assertTrue(
            self.audit["low_gain_streak_at_stop"] >= 2 or self.audit["rounds_executed"] == 10
        )

    def test_optuna_trials_saved(self) -> None:
        trials = pd.read_csv(config.STAGE6_OPTUNA_TRIALS_CSV)
        self.assertEqual(len(trials), 25)
        self.assertFalse(trials["wf_cv_macro_f1"].isna().any())

    def test_frozen_config_valid_and_no_worse_than_baseline(self) -> None:
        base_f1 = float(self.exp_df.loc[self.exp_df["round"] == 0, "val_macro_f1"].iloc[0])
        self.assertGreaterEqual(self.frozen["val_macro_f1"], base_f1)
        self.assertIn("lgbm_params", self.frozen)
        self.assertEqual(self.frozen["random_seed"], config.RANDOM_SEED)

    def test_locked_test_set_still_untouched(self) -> None:
        self.assertTrue(self.lock["locked"])
        for fname, meta in self.lock["files"].items():
            self.assertEqual(sha256_file(config.LOCKED_TEST_DIR / fname), meta["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
