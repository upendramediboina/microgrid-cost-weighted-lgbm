"""Stage 4: Chronological train/val/test split, train-only scaling, and test lock."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config
from src.data_access import sha256_file
from src.stage3_features import get_feature_columns


def make_split_plot(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_path: Path = config.STAGE4_PLOT_PNG,
) -> None:
    """Create a 2-panel visualization of the chronological split and class distribution."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)

    # Panel 1: Chronological timeline of daily mean load colored by split
    ax = axes[0]
    daily_soc = full_df["soc_start_pct"].resample("D").mean()
    # Actually plot daily count of active (non-HOLD) hours to show seasonality without leaking test metrics
    for label, sub, color in [
        ("Train (2015-01 to 2016-04)", train_df, "#1f77b4"),
        ("Val (2016-05 to 2017-04)", val_df, "#ff7f0e"),
        ("Test — LOCKED (2017-05 to 2018-04-24)", test_df, "#d62728"),
    ]:
        # Plot shaded span and monthly row count
        ax.axvspan(sub.index.min(), sub.index.max(), alpha=0.22, color=color, label=label)
        monthly = sub["action_id"].resample("ME").count()
        ax.plot(monthly.index, monthly.values, color=color, lw=2.0, marker="o", ms=3.5)
    ax.set_title("Chronological Split — Model-Ready Hours / Month")
    ax.set_ylabel("Hours per month")
    ax.set_ylim(0, 820)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel 2: Class share (%) per split (verifies balanced seasonal representation)
    ax = axes[1]
    split_names = ["Train", "Validation", "Test (Locked)"]
    split_dfs = [train_df, val_df, test_df]
    x = np.arange(len(split_names))
    w = 0.25
    colors = ["#1f77b4", "#9e9e9e", "#d62728"]
    for i, (cls_id, cls_name) in enumerate(zip([0, 1, 2], config.ACTION_NAMES)):
        vals = [100.0 * (sdf["action_id"] == cls_id).mean() for sdf in split_dfs]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=colors[i], label=cls_name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(split_names)
    ax.set_ylabel("Share of model-ready hours (%)")
    ax.set_ylim(0, 95)
    ax.set_title("Class Balance Across Chronological Splits")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_stage4() -> dict[str, Any]:
    """Perform chronological split, fit StandardScaler on train only, lock test set."""
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOCKED_TEST_DIR.mkdir(parents=True, exist_ok=True)
    config.STAGE4_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.STAGE3_FEATURES_CSV, index_col="timestamp", parse_dates=True)
    feature_cols = get_feature_columns()

    # Ensure strictly sorted chronological order (NEVER shuffle!)
    df = df.sort_index()
    assert df.index.is_monotonic_increasing, "Index must be strictly monotonically increasing!"
    assert df.index.duplicated().sum() == 0, "Duplicate timestamps found!"

    # Select model-ready rows strictly within each chronological window
    ready = df.loc[df["is_model_ready"] == 1].copy()
    train_df = ready.loc[config.TRAIN_START:config.TRAIN_END].copy()
    val_df = ready.loc[config.VAL_START:config.VAL_END].copy()
    test_df = ready.loc[config.TEST_START:config.TEST_END].copy()

    # Strict chronological non-overlap assertions
    assert len(train_df) + len(val_df) + len(test_df) == len(ready), "Rows lost or double-counted across splits!"
    assert train_df.index.max() < val_df.index.min(), "Train/Val temporal overlap!"
    assert val_df.index.max() < test_df.index.min(), "Val/Test temporal overlap!"

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    y_train = train_df[["action", "action_id"]]
    y_val = val_df[["action", "action_id"]]
    y_test = test_df[["action", "action_id"]]

    # Fit StandardScaler strictly on TRAINING data ONLY
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        index=X_train.index,
        columns=feature_cols,
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        index=X_val.index,
        columns=feature_cols,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=feature_cols,
    )

    # Save scaler
    joblib.dump(scaler, config.SCALER_PATH)

    # Save train & validation splits
    X_train.to_csv(config.SPLITS_DIR / "train_unscaled.csv")
    X_train_scaled.to_csv(config.SPLITS_DIR / "train_scaled.csv")
    y_train.to_csv(config.SPLITS_DIR / "y_train.csv")

    X_val.to_csv(config.SPLITS_DIR / "val_unscaled.csv")
    X_val_scaled.to_csv(config.SPLITS_DIR / "val_scaled.csv")
    y_val.to_csv(config.SPLITS_DIR / "y_val.csv")

    # Save locked test set into dedicated locked_test folder with SHA-256 manifest
    test_unscaled_path = config.LOCKED_TEST_DIR / "test_unscaled.csv"
    test_scaled_path = config.LOCKED_TEST_DIR / "test_scaled.csv"
    y_test_path = config.LOCKED_TEST_DIR / "y_test.csv"

    X_test.to_csv(test_unscaled_path)
    X_test_scaled.to_csv(test_scaled_path)
    y_test.to_csv(y_test_path)

    lock_manifest = {
        "locked": True,
        "locked_until_stage": 7,
        "note": (
            "Test set is cryptographically fingerprinted and blocked by src.data_access.load_locked_test() "
            "until Stage 7 final evaluation. Dataset ends 2018-04-24 23:00 per Vink et al. (2019)."
        ),
        "date_start": test_df.index.min().strftime("%Y-%m-%d %H:%M"),
        "date_end": test_df.index.max().strftime("%Y-%m-%d %H:%M"),
        "n_rows": int(len(test_df)),
        "files": {
            p.name: {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
            for p in (test_unscaled_path, test_scaled_path, y_test_path)
        },
    }
    config.STAGE4_TEST_LOCK_JSON.write_text(json.dumps(lock_manifest, indent=2), encoding="utf-8")

    # Scaler verification stats (notice we only log train & val stats — NOT test feature stats!)
    audit = {
        "shuffled": False,
        "scaler_type": "sklearn.preprocessing.StandardScaler",
        "scaler_fit_on": "train_only",
        "n_features": int(len(feature_cols)),
        "splits": {
            "train": {
                "start": train_df.index.min().strftime("%Y-%m-%d %H:%M"),
                "end": train_df.index.max().strftime("%Y-%m-%d %H:%M"),
                "model_ready_rows": int(len(train_df)),
                "share_pct": round(100.0 * len(train_df) / len(ready), 2),
                "class_counts": train_df["action"].value_counts().reindex(config.ACTION_NAMES, fill_value=0).to_dict(),
                "scaled_mean_abs_max": float(f"{np.abs(X_train_scaled.mean()).max():.3e}"),
                "scaled_std_max_err": float(f"{np.abs(X_train_scaled.std(ddof=0) - 1.0).max():.3e}"),
            },
            "val": {
                "start": val_df.index.min().strftime("%Y-%m-%d %H:%M"),
                "end": val_df.index.max().strftime("%Y-%m-%d %H:%M"),
                "model_ready_rows": int(len(val_df)),
                "share_pct": round(100.0 * len(val_df) / len(ready), 2),
                "class_counts": val_df["action"].value_counts().reindex(config.ACTION_NAMES, fill_value=0).to_dict(),
                "scaled_mean_abs_max": round(float(np.abs(X_val_scaled.mean()).max()), 4),
                "scaled_std_max_err": round(float(np.abs(X_val_scaled.std(ddof=0) - 1.0).max()), 4),
            },
            "test_locked": {
                "start": test_df.index.min().strftime("%Y-%m-%d %H:%M"),
                "end": test_df.index.max().strftime("%Y-%m-%d %H:%M"),
                "model_ready_rows": int(len(test_df)),
                "share_pct": round(100.0 * len(test_df) / len(ready), 2),
                "status": "LOCKED until Stage 7 (see test_lock.json)",
            },
        },
        "total_model_ready_rows": int(len(ready)),
        "test_lock_manifest": str(config.STAGE4_TEST_LOCK_JSON),
    }
    config.STAGE4_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    make_split_plot(df, train_df, val_df, test_df)
    return audit


if __name__ == "__main__":
    audit_out = run_stage4()
    print("STAGE 4 COMPLETE!")
    print(json.dumps(audit_out, indent=2))
