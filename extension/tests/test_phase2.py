"""Automated verification tests for Phase 2 JEPX Tokyo spot prices."""

import json
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "extension" / "reports" / "phase2"
PROC_CSV = PROJECT_ROOT / "extension" / "data" / "processed" / "jepx_tokyo_hourly_2015_2018.csv"


class TestPhase2JEPX(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads((OUT_DIR / "phase2_jepx_audit.json").read_text(encoding="utf-8"))
        cls.df = pd.read_csv(PROC_CSV, index_col="timestamp", parse_dates=True)

    def test_exact_project_alignment_zero_missing(self) -> None:
        s1 = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "stage1_hourly_clean.csv", index_col="timestamp", parse_dates=True)
        self.assertEqual(len(self.df), len(s1))
        self.assertTrue((self.df.index == s1.index).all())
        self.assertEqual(int(self.df["jepx_tokyo_yen_kwh"].isna().sum()), 0)
        self.assertTrue((self.df["n_half_hours"] == 2).all())

    def test_half_hour_averaging_spot_check(self) -> None:
        raw14 = pd.read_csv(PROJECT_ROOT / "extension" / "data" / "raw" / "jepx" / "spot_summary_2014.csv", encoding="cp932")
        sub = raw14[(raw14["受渡日"] == "2015/01/01") & (raw14["時刻コード"].isin([1, 2]))]
        expected = float(sub["エリアプライス東京(円/kWh)"].mean())
        self.assertAlmostEqual(float(self.df.loc["2015-01-01 00:00", "jepx_tokyo_yen_kwh"]), expected, places=6)

        raw18 = pd.read_csv(PROJECT_ROOT / "extension" / "data" / "raw" / "jepx" / "spot_summary_2018.csv", encoding="cp932")
        sub2 = raw18[(raw18["受渡日"] == "2018/04/24") & (raw18["時刻コード"].isin([47, 48]))]
        expected2 = float(sub2["エリアプライス東京(円/kWh)"].mean())
        self.assertAlmostEqual(float(self.df.loc["2018-04-24 23:00", "jepx_tokyo_yen_kwh"]), expected2, places=6)

    def test_all_five_fiscal_years_complete(self) -> None:
        self.assertEqual(len(self.audit["fiscal_year_files"]), 5)
        for f in self.audit["fiscal_year_files"]:
            self.assertEqual(f["rows_30m"], f["expected_rows_30m"])
            self.assertEqual(f["missing_tokyo_price"], 0)

    def test_credit_and_stage1_7_unchanged(self) -> None:
        self.assertIn("JEPX", self.audit["source_credit"])
        self.assertTrue(self.audit["stage1_7_unchanged_verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
