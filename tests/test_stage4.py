"""Automated verification tests for Stage 4 chronological split & test lock."""

import json
import unittest

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_access import load_locked_test, load_train_val, sha256_file
from src.stage3_features import get_feature_columns


class TestStage4Split(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tv_unscaled = load_train_val(scaled=False)
        cls.tv_scaled = load_train_val(scaled=True)
        cls.scaler = joblib.load(config.SCALER_PATH)
        cls.lock = json.loads(config.STAGE4_TEST_LOCK_JSON.read_text(encoding="utf-8"))
        cls.audit = json.loads(config.STAGE4_AUDIT_JSON.read_text(encoding="utf-8"))

    def test_chronological_order_and_no_overlap(self) -> None:
        tr = self.tv_unscaled["X_train"].index
        va = self.tv_unscaled["X_val"].index
        self.assertTrue(tr.is_monotonic_increasing)
        self.assertTrue(va.is_monotonic_increasing)
        self.assertLess(tr.max(), va.min())
        self.assertGreaterEqual(tr.min(), pd.Timestamp(config.TRAIN_START))
        self.assertLessEqual(tr.max(), pd.Timestamp(config.TRAIN_END))
        self.assertGreaterEqual(va.min(), pd.Timestamp(config.VAL_START))
        self.assertLessEqual(va.max(), pd.Timestamp(config.VAL_END))
        # Verify test boundary via lock manifest without opening test labels
        self.assertGreaterEqual(pd.Timestamp(self.lock["date_start"]), pd.Timestamp(config.TEST_START))
        self.assertLessEqual(pd.Timestamp(self.lock["date_end"]), pd.Timestamp(config.TEST_END))
        self.assertLess(va.max(), pd.Timestamp(self.lock["date_start"]))

    def test_scaler_fit_strictly_on_train_only(self) -> None:
        X_tr = self.tv_unscaled["X_train"]
        X_tr_s = self.tv_scaled["X_train"]
        X_va = self.tv_unscaled["X_val"]
        X_va_s = self.tv_scaled["X_val"]

        # Train scaled must have exact mean=0 and std=1 (ddof=0)
        np.testing.assert_allclose(X_tr_s.mean().to_numpy(), 0.0, atol=1e-10)
        np.testing.assert_allclose(X_tr_s.std(ddof=0).to_numpy(), 1.0, atol=1e-10)

        # Scaler parameters must match X_train ONLY (not train+val)
        np.testing.assert_allclose(self.scaler.mean_, X_tr.mean().to_numpy(), atol=1e-10)
        np.testing.assert_allclose(self.scaler.scale_, X_tr.std(ddof=0).to_numpy(), atol=1e-10)
        self.assertGreater(float(np.abs(X_va_s.mean()).max()), 0.01)

        # Val scaled must equal manual transform using train mean/std
        expected_va = (X_va.to_numpy() - X_tr.mean().to_numpy()) / X_tr.std(ddof=0).to_numpy()
        np.testing.assert_allclose(X_va_s.to_numpy(), expected_va, atol=1e-10)

    def test_feature_columns_exact_match(self) -> None:
        cols = get_feature_columns()
        self.assertEqual(list(self.tv_unscaled["X_train"].columns), cols)
        self.assertEqual(list(self.tv_unscaled["X_val"].columns), cols)
        self.assertEqual(list(self.tv_scaled["X_train"].columns), cols)
        self.assertEqual(list(self.tv_scaled["X_val"].columns), cols)

    def test_test_set_is_locked_and_integrity_intact(self) -> None:
        self.assertTrue(self.lock["locked"])
        self.assertEqual(self.lock["locked_until_stage"], 7)
        with self.assertRaises(PermissionError):
            load_locked_test(scaled=False)
        with self.assertRaises(PermissionError):
            load_locked_test(scaled=True)
        # Verify SHA-256 hashes match files on disk without reading values
        for fname, meta in self.lock["files"].items():
            fpath = config.LOCKED_TEST_DIR / fname
            self.assertTrue(fpath.exists())
            self.assertEqual(sha256_file(fpath), meta["sha256"])

    def test_no_nans_in_splits(self) -> None:
        for k in ("X_train", "X_val", "y_train", "y_val"):
            self.assertFalse(self.tv_unscaled[k].isna().any().any() if hasattr(self.tv_unscaled[k], "columns") else self.tv_unscaled[k].isna().any())
            self.assertFalse(self.tv_scaled[k].isna().any().any() if hasattr(self.tv_scaled[k], "columns") else self.tv_scaled[k].isna().any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
