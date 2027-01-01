"""Stage 3: Build strictly leak-free hourly features known BEFORE hour t starts."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src import config


# Exact list of feature columns returned by build_features (excluding metadata/target cols)
def get_feature_columns() -> list[str]:
    """Return canonical ordered list of Stage 3 model input feature columns."""
    cols: list[str] = []
    for base in ("load", "solar"):
        for lag in config.FEATURE_LAGS_HOURS:
            cols.append(f"{base}_lag_{lag}h")
        for w in config.FEATURE_ROLL_WINDOWS_HOURS:
            cols.append(f"{base}_roll_mean_{w}h")
            cols.append(f"{base}_roll_std_{w}h")
    cols.extend(
        [
            "hour",
            "weekday",
            "month",
            "hour_sin",
            "hour_cos",
            "weekday_sin",
            "weekday_cos",
            "month_sin",
            "month_cos",
            "is_national_holiday",
            "is_sunday",
            "is_low_price_day",
            "tariff_tier_id",
            "tariff_yen_kwh",
            "soc_start_pct",
        ]
    )
    return cols


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build Stage 3 features strictly using information known BEFORE hour t starts.

    Allowed inputs at hour t:
      - `building_load_kw` and `solar_kw` strictly at times <= t - 1 (lags & shifted rolling stats)
      - Calendar & published TOU tariff schedule at hour t
      - `opt_soc_start_pct` at the START of hour t (before hour t's decision)

    Explicitly NOT used:
      - Any future values (> t)
      - Any current-hour measurements (load[t], solar[t], grid[t], battery[t], irradiance[t], soc_end[t])
      - Any labels (`action`, `action_id`) past, present, or future
    """
    idx = df.index
    feats = pd.DataFrame(index=idx)

    # 1. Strictly past lags & rolling stats of building load and solar generation
    for base, src_col in (("load", "building_load_kw"), ("solar", "solar_kw")):
        s = df[src_col].astype(float)
        # Strictly shift by 1 hour BEFORE any rolling aggregation so index t is never included
        s_past = s.shift(1)
        for lag in config.FEATURE_LAGS_HOURS:
            feats[f"{base}_lag_{lag}h"] = s.shift(lag)
        for w in config.FEATURE_ROLL_WINDOWS_HOURS:
            # min_periods=1 for mean, min_periods=2 for sample std (ddof=1)
            feats[f"{base}_roll_mean_{w}h"] = s_past.rolling(window=w, min_periods=1).mean()
            feats[f"{base}_roll_std_{w}h"] = s_past.rolling(window=w, min_periods=2).std(ddof=1)

    # 2. Known calendar & published TOU tariff schedule for the current hour t
    hour = idx.hour.to_numpy(dtype=float)
    weekday = idx.day_of_week.to_numpy(dtype=float)  # Mon=0 .. Sun=6
    month = idx.month.to_numpy(dtype=float)

    feats["hour"] = hour.astype(int)
    feats["weekday"] = weekday.astype(int)
    feats["month"] = month.astype(int)

    feats["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feats["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    feats["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
    feats["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    feats["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)

    feats["is_national_holiday"] = df["is_national_holiday"].astype(int)
    feats["is_sunday"] = df["is_sunday"].astype(int)
    feats["is_low_price_day"] = df["is_low_price_day"].astype(int)
    feats["tariff_tier_id"] = df["tariff_tier"].map(config.TARIFF_TIER_TO_ID).astype(int)
    feats["tariff_yen_kwh"] = df["tariff_yen_kwh"].astype(float)

    # 3. Battery SOC at the START of hour t (before taking hour t's action)
    feats["soc_start_pct"] = df["opt_soc_start_pct"].astype(float)

    # Keep exact column order
    feature_cols = get_feature_columns()
    assert list(feats.columns) == feature_cols, "Feature column mismatch!"
    return feats


def run_stage3() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Stage 2 labeled dataset, construct leak-free features, save CSV & audit JSON."""
    config.STAGE3_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)

    feature_cols = get_feature_columns()
    X = build_features(df)

    # Combine features with target & split metadata (clearly separated by name; Stage 4+ selects feature_cols only)
    out = X.copy()
    out["is_valid_label"] = df["is_valid_label"].astype(int)
    out["has_complete_features"] = (~X.isna().any(axis=1)).astype(int)
    out["is_model_ready"] = ((out["is_valid_label"] == 1) & (out["has_complete_features"] == 1)).astype(int)
    out["action"] = df["action"]
    out["action_id"] = df["action_id"].astype(int)

    # Split readiness counts (descriptive only)
    split_summary: dict[str, dict[str, Any]] = {}
    for sname, s0, s1 in [
        ("train", config.TRAIN_START, config.TRAIN_END),
        ("val", config.VAL_START, config.VAL_END),
        ("test", config.TEST_START, config.TEST_END),
    ]:
        sub = out.loc[s0:s1]
        ready = sub.loc[sub["is_model_ready"] == 1]
        split_summary[sname] = {
            "total_rows": int(len(sub)),
            "valid_label_rows": int((sub["is_valid_label"] == 1).sum()),
            "model_ready_rows": int(len(ready)),
            "dropped_warmup_or_gap_lag_rows": int((sub["is_valid_label"] == 1).sum() - len(ready)),
            "class_counts_ready": (
                ready["action"].value_counts().reindex(config.ACTION_NAMES, fill_value=0).to_dict()
            ),
        }

    missing_per_feature = {c: int(X[c].isna().sum()) for c in feature_cols if X[c].isna().any()}

    audit = {
        "n_features": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "feature_groups": {
            "past_load_lags": [f"load_lag_{l}h" for l in config.FEATURE_LAGS_HOURS],
            "past_solar_lags": [f"solar_lag_{l}h" for l in config.FEATURE_LAGS_HOURS],
            "past_load_rolling": [
                f"load_roll_{stat}_{w}h"
                for w in config.FEATURE_ROLL_WINDOWS_HOURS
                for stat in ("mean", "std")
            ],
            "past_solar_rolling": [
                f"solar_roll_{stat}_{w}h"
                for w in config.FEATURE_ROLL_WINDOWS_HOURS
                for stat in ("mean", "std")
            ],
            "calendar_and_tariff_known_ahead": [
                "hour", "weekday", "month",
                "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin", "month_cos",
                "is_national_holiday", "is_sunday", "is_low_price_day",
                "tariff_tier_id", "tariff_yen_kwh",
            ],
            "state_at_start_of_hour": ["soc_start_pct"],
        },
        "total_rows": int(len(out)),
        "valid_label_rows": int((out["is_valid_label"] == 1).sum()),
        "complete_feature_rows": int((out["has_complete_features"] == 1).sum()),
        "model_ready_rows": int((out["is_model_ready"] == 1).sum()),
        "missing_counts_by_feature": missing_per_feature,
        "split_summary": split_summary,
    }

    out.to_csv(config.STAGE3_FEATURES_CSV)
    config.STAGE3_FEATURE_META_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return out, audit


if __name__ == "__main__":
    out_df, audit_out = run_stage3()
    print("STAGE 3 COMPLETE!")
    print(f"Saved features CSV: {config.STAGE3_FEATURES_CSV} ({out_df.shape})")
    print(f"Saved audit JSON:   {config.STAGE3_FEATURE_META_JSON}")
    print("\n--- STAGE 3 AUDIT SUMMARY ---")
    print(json.dumps(audit_out, indent=2))
