"""Automated verification tests for Stage 8 deliverables & reporting rules."""

import json
import py_compile
import unittest

import pandas as pd

from src import config


class TestStage8(unittest.TestCase):
    def test_posthoc_lookup_mhh_saved_and_unchanged_s7(self) -> None:
        meta = json.loads((config.REPORTS_DIR / "posthoc" / "lookup_month_hour_holiday_result.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "POST-HOC")
        self.assertTrue(meta["stage7_files_unchanged_verified"])
        self.assertEqual(meta["unseen_test_rows"], 0)
        self.assertTrue((config.REPORTS_DIR / "posthoc" / "lookup_table_month_hour_holiday.csv").exists())

    def test_shap_outputs_generated(self) -> None:
        self.assertTrue((config.STAGE8_REPORTS_DIR / "shap_summary.png").exists())
        self.assertTrue((config.STAGE8_REPORTS_DIR / "shap_class_importance.png").exists())
        imp = pd.read_csv(config.STAGE8_REPORTS_DIR / "shap_importance_cw_lgbm.csv")
        self.assertEqual(len(imp), 37)
        self.assertFalse(imp["mean_abs_shap_overall"].isna().any())
        meta = json.loads((config.STAGE8_REPORTS_DIR / "shap_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["stage7_files_unchanged_verified"])

    def test_paper_tables_and_required_disclaimers(self) -> None:
        for fname in ("paper_results_table.csv", "paper_results_table.md", "paper_results_table.tex"):
            self.assertTrue((config.STAGE8_REPORTS_DIR / fname).exists())
        df_p = pd.read_csv(config.STAGE8_REPORTS_DIR / "paper_results_table.csv")
        self.assertIn("Lookup Table (month, hour, holiday)", set(df_p["Model"]))
        self.assertTrue((df_p["Protocol"] == "POST-HOC").any())
        md = (config.STAGE8_REPORTS_DIR / "paper_results_table.md").read_text(encoding="utf-8").lower()
        self.assertIn("post-hoc", md)
        self.assertIn("closed-loop mode (b)", md)
        self.assertIn("calendar-driven", md)
        self.assertIn("likely cause", md)
        self.assertIn("not", md)

    def test_readme_and_streamlit_app_valid(self) -> None:
        py_compile.compile(str(config.PROJECT_ROOT / "app.py"), doraise=True)
        readme = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8").lower()
        self.assertIn("post-hoc", readme)
        self.assertIn("calendar-driven", readme)
        self.assertIn("closed-loop mode (b)", readme)
        self.assertIn("likely cause", readme)
        self.assertIn("requirements.txt", readme)
        req = (config.PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        for pkg in ("lightgbm", "shap", "streamlit", "optuna", "pulp", "highspy"):
            self.assertIn(pkg, req)


if __name__ == "__main__":
    unittest.main(verbosity=2)
