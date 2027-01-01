"""Safe split loader that blocks test-set access until Stage 7."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src import config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_train_val(scaled: bool = False) -> dict[str, Any]:
    """Load strictly train and validation splits (never touches locked test set)."""
    suffix = "scaled" if scaled else "unscaled"
    X_train = pd.read_csv(config.SPLITS_DIR / f"train_{suffix}.csv", index_col="timestamp", parse_dates=True)
    y_train = pd.read_csv(config.SPLITS_DIR / "y_train.csv", index_col="timestamp", parse_dates=True)["action_id"]
    X_val = pd.read_csv(config.SPLITS_DIR / f"val_{suffix}.csv", index_col="timestamp", parse_dates=True)
    y_val = pd.read_csv(config.SPLITS_DIR / "y_val.csv", index_col="timestamp", parse_dates=True)["action_id"]
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "scaler": joblib.load(config.SCALER_PATH),
    }


def load_locked_test(scaled: bool = False, allow_locked: bool = False, reason: str = "") -> tuple[pd.DataFrame, pd.Series]:
    """Load the locked test set. Raises PermissionError unless explicitly unlocked in Stage 7."""
    if not allow_locked:
        raise PermissionError(
            "TEST SET IS LOCKED UNTIL STAGE 7! "
            "Do not inspect, tune, or evaluate on the test set during Stages 4–6."
        )
    lock_info = json.loads(config.STAGE4_TEST_LOCK_JSON.read_text(encoding="utf-8"))
    suffix = "scaled" if scaled else "unscaled"
    x_path = config.LOCKED_TEST_DIR / f"test_{suffix}.csv"
    y_path = config.LOCKED_TEST_DIR / "y_test.csv"

    # Verify cryptographic integrity against Stage 4 lock manifest
    assert sha256_file(x_path) == lock_info["files"][x_path.name]["sha256"], "Test feature hash mismatch!"
    assert sha256_file(y_path) == lock_info["files"][y_path.name]["sha256"], "Test label hash mismatch!"

    X_test = pd.read_csv(x_path, index_col="timestamp", parse_dates=True)
    y_test = pd.read_csv(y_path, index_col="timestamp", parse_dates=True)["action_id"]
    if reason:
        print(f"[TEST SET UNLOCKED] reason={reason}")
    return X_test, y_test
