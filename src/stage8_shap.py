"""Stage 8a: SHAP feature importance for final Stage 7 LightGBM models (read-only).

Strictly does NOT modify any Stage 7 model or result.
Saves SHAP tables & publication-ready plots to `reports/stage8/`.
"""

from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config
from src.data_access import load_locked_test, sha256_file


def _normalize_shap_values(raw_shap) -> list[np.ndarray]:
    """Normalize SHAP output across SHAP versions to a list of 3 arrays (n_samples, n_features)."""
    if isinstance(raw_shap, list):
        return [np.asarray(a) for a in raw_shap]
    arr = np.asarray(raw_shap)
    if arr.ndim == 3:
        # shape: (n_samples, n_features, n_classes)
        return [arr[:, :, c] for c in range(arr.shape[2])]
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def run_stage8_shap(n_sample: int = 2000) -> dict:
    out_dir = config.STAGE8_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot Stage 7 hashes to prove read-only access
    s7_files = [
        config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib",
        config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib",
        config.STAGE7_RESULTS_JSON,
        config.STAGE7_RESULTS_CSV,
    ]
    hashes_before = {p.name: sha256_file(p) for p in s7_files}

    m_cw = joblib.load(config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib")
    m_plain = joblib.load(config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib")

    X_test, _ = load_locked_test(
        scaled=False, allow_locked=True, reason="Stage 8 read-only SHAP feature attribution"
    )

    # Deterministic stratified/uniform sample across the full test year (fixed seed)
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx_pos = np.sort(rng.choice(len(X_test), size=min(n_sample, len(X_test)), replace=False))
    X_sample = X_test.iloc[idx_pos].copy()

    # Compute TreeSHAP for BOTH final models
    def compute_mean_abs(model):
        explainer = shap.TreeExplainer(model)
        sv_list = _normalize_shap_values(explainer.shap_values(X_sample))
        # Per-class mean |SHAP| and overall mean across classes
        df_imp = pd.DataFrame(index=X_sample.columns)
        for cid, cname in enumerate(config.ACTION_NAMES):
            df_imp[f"mean_abs_shap_{cname.lower()}"] = np.mean(np.abs(sv_list[cid]), axis=0)
        df_imp["mean_abs_shap_overall"] = df_imp[
            [f"mean_abs_shap_{c.lower()}" for c in config.ACTION_NAMES]
        ].mean(axis=1)
        df_imp = df_imp.sort_values("mean_abs_shap_overall", ascending=False)
        return df_imp, sv_list

    imp_cw, sv_cw = compute_mean_abs(m_cw)
    imp_plain, sv_plain = compute_mean_abs(m_plain)

    imp_cw.to_csv(out_dir / "shap_importance_cw_lgbm.csv", index_label="feature")
    imp_plain.to_csv(out_dir / "shap_importance_plain_lgbm.csv", index_label="feature")

    # Plot 1: Side-by-side Top-12 global SHAP importance (CW vs Plain)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    for ax, imp_df, title, color in [
        (axes[0], imp_cw, "Final CW-LightGBM (Stage 7) — Top 12 SHAP", "#d62728"),
        (axes[1], imp_plain, "Final Plain LightGBM (Stage 7) — Top 12 SHAP", "#1f77b4"),
    ]:
        top = imp_df.head(12).iloc[::-1]
        ax.barh(top.index, top["mean_abs_shap_overall"], color=color, alpha=0.88)
        ax.set_title(title)
        ax.set_xlabel("Mean |SHAP value| (avg across 3 classes)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Global SHAP Feature Importance (Fixed TOU Tariff -> Calendar-Driven)", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "shap_summary.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Per-class SHAP breakdown (stacked horizontal bar, Top 12 features of CW-LightGBM)
    top12 = imp_cw.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    c_vals = top12["mean_abs_shap_charge"].to_numpy()
    h_vals = top12["mean_abs_shap_hold"].to_numpy()
    d_vals = top12["mean_abs_shap_discharge"].to_numpy()
    ax.barh(top12.index, c_vals, color="#1f77b4", label="CHARGE")
    ax.barh(top12.index, h_vals, left=c_vals, color="#9e9e9e", label="HOLD")
    ax.barh(top12.index, d_vals, left=c_vals + h_vals, color="#d62728", label="DISCHARGE")
    ax.set_title("Per-Class Mean |SHAP| — Final CW-LightGBM (Stage 7, 2,000 test hours)")
    ax.set_xlabel("Sum of per-class mean |SHAP| (log-odds)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "shap_class_importance.png", bbox_inches="tight")
    plt.close(fig)

    # Verify Stage 7 untouched
    assert {p.name: sha256_file(p) for p in s7_files} == hashes_before, "Stage 7 file modified!"

    # Save concise JSON summary
    meta = {
        "n_test_rows_sampled": int(len(X_sample)),
        "random_seed": config.RANDOM_SEED,
        "stage7_files_unchanged_verified": True,
        "note": (
            "The fixed TOU tariff makes the prediction task largely calendar-driven. "
            "Do not claim cost-weighted LightGBM is best or significantly better."
        ),
        "top_10_cw_lgbm": imp_cw.head(10).round(5).to_dict(orient="index"),
        "top_10_plain_lgbm": imp_plain.head(10).round(5).to_dict(orient="index"),
    }
    (out_dir / "shap_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    out = run_stage8_shap()
    print("STAGE 8a SHAP COMPLETE! (Stage 7 SHA-256 verified UNCHANGED)")
    print("\nTop 10 CW-LightGBM features (mean |SHAP|):")
    print(pd.read_csv(config.STAGE8_REPORTS_DIR / "shap_importance_cw_lgbm.csv").head(10).to_string(index=False))
    print("\nTop 10 Plain LightGBM features (mean |SHAP|):")
    print(pd.read_csv(config.STAGE8_REPORTS_DIR / "shap_importance_plain_lgbm.csv").head(10).to_string(index=False))
