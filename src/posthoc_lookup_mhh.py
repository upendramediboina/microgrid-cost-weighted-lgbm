"""Post-hoc check: (month, hour, is_low_price_day) lookup table built from train+val only.

Strictly read-only against Stage 7 models/results. Saves under reports/posthoc/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data_access import load_locked_test, load_train_val, sha256_file
from src.evaluation import compute_classification_metrics, simulate_actions

POSTHOC_DIR = config.REPORTS_DIR / "posthoc"


def run_month_hour_holiday_lookup() -> dict:
    POSTHOC_DIR.mkdir(parents=True, exist_ok=True)

    # Snapshot Stage 7 hashes to prove zero modification
    stage7_files = [
        config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib",
        config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib",
        config.STAGE7_RESULTS_JSON,
        config.STAGE7_RESULTS_CSV,
    ]
    hashes_before = {p.name: sha256_file(p) for p in stage7_files}

    # Build lookup strictly from train+val
    tv = load_train_val(scaled=False)
    X_tv = pd.concat([tv["X_train"], tv["X_val"]], axis=0).sort_index()
    y_tv = pd.concat([tv["y_train"], tv["y_val"]], axis=0).sort_index().to_numpy(dtype=int)

    lu_df = X_tv[["month", "hour", "is_low_price_day"]].copy()
    lu_df["y"] = y_tv
    lookup = (
        lu_df.groupby(["month", "hour", "is_low_price_day"])["y"]
        .agg(lambda s: int(s.value_counts().idxmax()))
        .to_dict()
    )

    # Evaluate on test period closed-loop Mode (b)
    X_test, y_test_s = load_locked_test(
        scaled=False, allow_locked=True, reason="Post-hoc (month, hour, holiday) lookup table"
    )
    y_test = y_test_s.to_numpy(dtype=int)
    unseen_keys = 0
    preds = np.empty(len(X_test), dtype=int)
    for i, (m, h, hol) in enumerate(zip(X_test["month"], X_test["hour"], X_test["is_low_price_day"])):
        key = (int(m), int(h), int(hol))
        if key not in lookup:
            unseen_keys += 1
        preds[i] = lookup.get(key, 1)

    lp_full = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
    test_eval_df = lp_full.loc[config.TEST_START:config.TEST_END].copy()
    test_valid = test_eval_df["is_valid_label"] == 1
    lp_nobatt = float(test_eval_df.loc[test_valid, "no_batt_cost_yen"].sum())
    lp_purchase = float(test_eval_df.loc[test_valid, "opt_purchase_cost_yen"].sum())
    lp_wear = float(test_eval_df.loc[test_valid, "opt_wear_cost_yen"].sum())
    lp_net_sav = lp_nobatt - lp_purchase - lp_wear

    pred_series = pd.Series(1, index=test_eval_df.index, dtype=int)
    pred_series.loc[X_test.index] = preds
    sim_b = simulate_actions(test_eval_df, pred_series, closed_loop=True)
    cls = compute_classification_metrics(y_test, preds)

    # Save lookup CSV
    pd.DataFrame(
        [
            {
                "month": k[0],
                "hour": k[1],
                "is_low_price_day": k[2],
                "action_id": v,
                "action": config.ID_TO_ACTION[v],
            }
            for k, v in sorted(lookup.items())
        ]
    ).to_csv(POSTHOC_DIR / "lookup_table_month_hour_holiday.csv", index=False)

    # Verify Stage 7 hashes unchanged
    assert {p.name: sha256_file(p) for p in stage7_files} == hashes_before, "Stage 7 file modified!"

    new_row = {
        "model": "Lookup Table (month, hour, holiday)",
        "status": "POST-HOC",
        "closed_loop_accuracy": cls["accuracy"],
        "closed_loop_macro_f1": cls["macro_f1"],
        "f1_charge": cls["per_class"]["CHARGE"]["f1"],
        "f1_hold": cls["per_class"]["HOLD"]["f1"],
        "f1_discharge": cls["per_class"]["DISCHARGE"]["f1"],
        "purchase_cost_yen": sim_b["purchase_cost_yen"],
        "wear_cost_yen": sim_b["wear_cost_yen"],
        "net_savings_after_wear_yen": sim_b["net_savings_after_wear_yen"],
        "oracle_capture_pct": round(100.0 * sim_b["net_savings_after_wear_yen"] / max(lp_net_sav, 1.0), 2),
        "notes": f"Most common train+val action per (month, hour, is_low_price_day); {len(lookup)} cells, {unseen_keys} unseen test rows",
    }

    # Append/update row cleanly in reports/posthoc/posthoc_closed_loop_table.csv
    t_path = POSTHOC_DIR / "posthoc_closed_loop_table.csv"
    df_t = pd.read_csv(t_path)
    df_t = df_t[df_t["model"] != new_row["model"]]
    df_t = pd.concat([df_t, pd.DataFrame([new_row])], ignore_index=True)
    df_t.to_csv(t_path, index=False)

    out_json = {
        "status": "POST-HOC",
        "n_lookup_cells": len(lookup),
        "unseen_test_rows": unseen_keys,
        "result": new_row,
        "confusion_matrix": cls["confusion_matrix"],
        "per_class": cls["per_class"],
        "stage7_files_unchanged_verified": True,
    }
    (POSTHOC_DIR / "lookup_month_hour_holiday_result.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8"
    )
    return out_json


if __name__ == "__main__":
    res = run_month_hour_holiday_lookup()
    print("POST-HOC (month, hour, holiday) LOOKUP COMPLETE!")
    print(json.dumps(res, indent=2))
