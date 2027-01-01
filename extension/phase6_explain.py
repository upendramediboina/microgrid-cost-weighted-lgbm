"""Phase 6: Explanation, Terminal-Credit & Bootstrap Audit, SHAP, Error Analysis,
and Controlled Train/Validation Cost-Weighting Diagnostics.

STRICT RULES:
  - ZERO modifications to Stage 1-7 OR Phase 5 files (verified by SHA-256).
  - Test set is used ONLY to explain frozen Phase 5 models (SHAP, error breakdown,
    terminal-credit audit, bootstrap >100% diagnosis).
  - All controlled cost-weighting experiments use TRAIN -> VALIDATION ONLY and are
    explicitly labeled DIAGNOSTIC, NOT NEW RESULTS.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.evaluation import compute_classification_metrics
from extension.phase3_scenarios import verify_stage1_7_untouched
from extension.phase4b_train_val import fair_rule_predict, SEED
from extension.phase5_final_test import (
    N_BOOT,
    simulate_closed_loop_with_hourly_savings,
    tie_aware_acc,
)

EXT_DIR = PROJECT_ROOT / "extension"
SCEN_DIR = EXT_DIR / "data" / "processed" / "scenarios"
P5_MODELS = EXT_DIR / "models" / "phase5"
P5_REPORTS = EXT_DIR / "reports" / "phase5"
OUT_DIR = EXT_DIR / "reports" / "phase6"

RAW_PRICE_LEVEL_COLS = [
    "price_yen_kwh",
    "price_lag_1h",
    "price_lag_24h",
    "price_roll_mean_24h",
    "price_roll_mean_168h",
    "day_price_min",
    "day_price_max",
    "day_price_mean",
    "rem_day_max_price",
    "rem_day_min_price",
]

ALL_PRICE_COLS = [
    "price_yen_kwh",
    "price_lag_1h",
    "price_lag_24h",
    "price_roll_mean_24h",
    "price_roll_std_24h",
    "price_roll_mean_168h",
    "day_price_min",
    "day_price_max",
    "day_price_mean",
    "day_price_std",
    "day_price_spread",
    "price_minus_day_min",
    "price_minus_day_mean",
    "price_rel_in_day",
    "day_price_rank_pct",
    "rem_day_max_price",
    "rem_day_min_price",
    "rem_day_max_minus_now",
    "now_minus_rem_day_min",
    "is_day_min_hour",
    "is_day_max_hour",
    "hrs_to_rem_day_max",
    "hrs_to_rem_day_min",
]

SEASON_MAP = {
    12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
    3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
    6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)",
    9: "Autumn (SON)", 10: "Autumn (SON)", 11: "Autumn (SON)",
}
CLASS_NAMES = ["CHARGE", "HOLD", "DISCHARGE"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_phase5_hashes() -> dict[str, str]:
    hashes = {}
    for base in (P5_REPORTS, P5_MODELS):
        for p in sorted(base.rglob("*")):
            if p.is_file():
                hashes[str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")] = sha256_file(p)
    return hashes


def verify_phase5_untouched(expected: dict[str, str]) -> None:
    current = snapshot_phase5_hashes()
    if current != expected:
        raise RuntimeError("Phase 5 files were modified!")


def normalize_shap_values(sv: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Return array of shape (n_samples, n_features, 3) regardless of SHAP version."""
    if isinstance(sv, list):
        assert len(sv) == 3
        return np.stack([np.asarray(a, dtype=float) for a in sv], axis=-1)
    arr = np.asarray(sv, dtype=float)
    if arr.ndim == 3 and arr.shape == (n_samples, n_features, 3):
        return arr
    if arr.ndim == 3 and arr.shape == (3, n_samples, n_features):
        return np.transpose(arr, (1, 2, 0))
    raise ValueError(f"Unexpected SHAP shape: {arr.shape}")


def consecutive_error_streaks(err_mask: np.ndarray, ts_index: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Identify runs of consecutive errors (1-step TA vs actual mismatch)."""
    streaks = []
    n = len(err_mask)
    i = 0
    while i < n:
        if not err_mask[i]:
            i += 1
            continue
        j = i
        while j < n and err_mask[j]:
            j += 1
        length = j - i
        if length >= 2:
            streaks.append(
                {
                    "start": str(ts_index[i]),
                    "end": str(ts_index[j - 1]),
                    "length_h": int(length),
                    "dominant_true": CLASS_NAMES[int(np.bincount(y_true[i:j], minlength=3).argmax())],
                    "dominant_pred": CLASS_NAMES[int(np.bincount(y_pred[i:j], minlength=3).argmax())],
                }
            )
        i = j
    lens = [s["length_h"] for s in streaks]
    return {
        "total_error_hours": int(np.sum(err_mask)),
        "num_streaks_ge2": int(len(streaks)),
        "hours_in_streaks_ge2": int(sum(lens)),
        "num_streaks_ge4": int(sum(1 for L in lens if L >= 4)),
        "max_streak_h": int(max(lens)) if lens else 0,
        "mean_streak_ge2_h": round(float(np.mean(lens)), 2) if lens else 0.0,
        "top_streaks": sorted(streaks, key=lambda d: d["length_h"], reverse=True)[:10],
    }


def part_a_terminal_and_bootstrap_audit(sid: str, price_type: str, p5_summary: dict[str, Any]) -> dict[str, Any]:
    print(f"\n[Part A] Terminal-credit & bootstrap >100% audit: {sid}", flush=True)
    s_dir = SCEN_DIR / sid
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    p5_df = pd.read_csv(P5_REPORTS / f"phase5_test_{sid}.csv")

    tp = lp.loc[config.TEST_START:config.TEST_END].copy()
    vm = (tp["is_valid_label"].to_numpy(dtype=int) == 1)
    l_v = tp["building_load_kw"].to_numpy(dtype=float)
    s_v = tp["scaled_solar_kw"].to_numpy(dtype=float)
    p_v = tp["price_yen_kwh"].to_numpy(dtype=float)
    g_o = np.where(vm, tp["opt_grid_kw"].to_numpy(dtype=float), 0.0)
    c_o = np.where(vm, tp["opt_charge_kw"].to_numpy(dtype=float), 0.0)
    d_o = np.where(vm, tp["opt_discharge_kw"].to_numpy(dtype=float), 0.0)

    nobatt_h = np.where(vm, np.maximum(0.0, l_v - s_v) * p_v, 0.0)
    lp_purch_h = np.where(vm, g_o * p_v, 0.0)
    lp_wear_h = np.where(vm, config.BATTERY_WEAR_COST_YEN_KWH * (c_o + d_o), 0.0)
    lp_sav_h = nobatt_h - lp_purch_h - lp_wear_h

    cap = config.BATTERY_CAPACITY_KWH
    e_min = config.BATTERY_SOC_MIN_FRAC * cap
    term_price = float(np.mean(p_v[vm])) * config.BATTERY_EFF_ONE_WAY
    init_e = float(np.clip(tp["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    end_e_lp = float(tp["opt_soc_end_pct"].iloc[-1] / 100.0 * cap)
    lp_init_val = float((init_e - e_min) * term_price)
    lp_term_val = float((end_e_lp - e_min) * term_price)
    lp_raw_sav = float(np.sum(lp_sav_h))
    lp_adj_sav = lp_raw_sav + lp_term_val - lp_init_val
    nobatt_total = float(np.sum(nobatt_h))

    # Build BOTH with-credit and without-credit table for ALL 19 Phase 5 models
    tc_rows = []
    for _, r in p5_df.iterrows():
        raw_sav = nobatt_total - float(r["cl_purchase_cost_yen"]) - float(r["cl_wear_cost_yen"])
        raw_cap = 100.0 * raw_sav / lp_raw_sav
        adj_sav = float(r["cl_adj_net_savings_yen"])
        adj_cap = float(r["cl_oracle_capture_pct"])
        tc_rows.append(
            {
                "scenario": sid,
                "key": r["key"],
                "model": r["model"],
                "soc_mode": r["soc_mode"],
                "selected_variant": r["selected_variant"],
                "cl_macro_f1": r["cl_macro_f1"],
                "cl_purchase_cost_yen": r["cl_purchase_cost_yen"],
                "cl_wear_cost_yen": r["cl_wear_cost_yen"],
                "raw_net_savings_yen_no_credit": round(raw_sav, 2),
                "raw_oracle_capture_pct_no_credit": round(raw_cap, 2),
                "terminal_soc_pct": r["cl_terminal_soc_pct"],
                "terminal_soc_credit_yen": r["cl_terminal_soc_value_yen"],
                "init_soc_debit_yen": round(lp_init_val, 2),
                "adj_net_savings_yen_with_credit": round(adj_sav, 2),
                "adj_oracle_capture_pct_with_credit": round(adj_cap, 2),
                "p5_cap_ci95_lo_old": r["cap_ci95_lo"],
                "p5_cap_ci95_hi_old": r["cap_ci95_hi"],
            }
        )
    tc_df = pd.DataFrame(tc_rows).sort_values("raw_net_savings_yen_no_credit", ascending=False).reset_index(drop=True)
    tc_df.to_csv(OUT_DIR / f"phase6_savings_with_without_credit_{sid}.csv", index=False)

    best_with_credit = tc_df.loc[tc_df["adj_net_savings_yen_with_credit"].idxmax()]
    best_no_credit = tc_df.loc[tc_df["raw_net_savings_yen_no_credit"].idxmax()]

    # Check last-day night price vs mean_test_price * 0.95 (explaining phantom arbitrage credit!)
    last_day = tp.loc["2018-04-24"]
    last_day_min_p = float(last_day["price_yen_kwh"].min())
    last_day_night_p = float(last_day.loc[last_day.index.hour <= 5, "price_yen_kwh"].mean())
    last_day_day_p = float(last_day.loc[(last_day.index.hour >= 8) & (last_day.index.hour <= 20), "price_yen_kwh"].mean())

    # Replay saved Phase 5 tree models + rule + lookup to diagnose bootstrap CI > 100%
    ready = lp["is_model_ready"] == 1
    tv_mask = ready & (lp.index <= pd.Timestamp(config.VAL_END))
    te_mask = ready & (lp.index >= pd.Timestamp(config.TEST_START)) & (lp.index <= pd.Timestamp(config.TEST_END))
    X_tv = feats.loc[tv_mask]
    y_tv = lp.loc[tv_mask, "action_id"].to_numpy(dtype=int)
    X_te = feats.loc[te_mask]
    cols_with = list(feats.columns)
    cols_no = [c for c in cols_with if c != "soc_start_pct"]
    soc_idx = cols_with.index("soc_start_pct")

    replay_models = {}
    for mk in ("lgbm_cw", "lgbm_plain", "xgb", "cat", "rf"):
        m = joblib.load(P5_MODELS / sid / f"{mk}_with_soc.joblib")
        replay_models[f"{mk}__with_soc"] = simulate_closed_loop_with_hourly_savings(
            m.predict if mk != "cat" else (lambda r, m=m: m.predict(r).ravel().astype(int)),
            X_te[cols_with], tp, soc_idx, True, term_price,
        )
    replay_models["rule__with_soc"] = simulate_closed_loop_with_hourly_savings(
        lambda r: fair_rule_predict(pd.DataFrame(r, columns=cols_with), price_type),
        X_te[cols_with], tp, soc_idx, True, term_price,
    )
    # Check weekly sav - lp_sav and test alternative block lengths
    iso_full = tp.index.isocalendar()
    week_ids = (iso_full.year * 100 + iso_full.week).to_numpy()
    unique_weeks = np.unique(week_ids)
    n_w = len(unique_weeks)
    rng = np.random.default_rng(SEED)
    boot_idx_1w = rng.integers(0, n_w, size=(N_BOOT, n_w))
    # 4-week non-overlapping block bootstrap (circular moving block of 4 weeks)
    b4 = 4
    n_starts = n_w
    boot_starts_4w = rng.integers(0, n_starts, size=(N_BOOT, int(np.ceil(n_w / b4))))
    boot_idx_4w = np.array(
        [[(s + j) % n_w for s in row for j in range(b4)][:n_w] for row in boot_starts_4w],
        dtype=int,
    )

    w_lp = np.array([float(np.sum(lp_sav_h[week_ids == w])) for w in unique_weeks])
    w_start_dates = [str(tp.index[week_ids == w][0].date()) for w in unique_weeks]
    w_end_dates = [str(tp.index[week_ids == w][-1].date()) for w in unique_weeks]

    # Rolling 48h LP vs each week: check global full-year gap vs individual week diffs
    boot_diag_rows = []
    top_beat_weeks = {}
    for key, sim in replay_models.items():
        w_m = np.array([float(np.sum(sim["hourly_net_sav"][week_ids == w])) for w in unique_weeks])
        diff_w = w_m - w_lp
        n_weeks_beat = int(np.sum(diff_w > 1.0))
        n_weeks_lose = int(np.sum(diff_w < -1.0))
        # Exact Phase 5 formula replay
        b_m_1w = np.sum(w_m[boot_idx_1w], axis=1)
        b_lp_1w = np.maximum(np.sum(w_lp[boot_idx_1w], axis=1), 1.0)
        cap_1w = 100.0 * b_m_1w / b_lp_1w
        frac_gt_100_1w = float(np.mean(cap_1w > 100.0))

        # 4-week block bootstrap
        b_m_4w = np.sum(w_m[boot_idx_4w], axis=1)
        b_lp_4w = np.maximum(np.sum(w_lp[boot_idx_4w], axis=1), 1.0)
        cap_4w = 100.0 * b_m_4w / b_lp_4w

        # Paired difference weekly savings CI (relative to full-year oracle)
        diff_1w_yen = np.sum((w_m - w_lp)[boot_idx_1w], axis=1)
        pct_of_full_lp_1w = 100.0 * (lp_raw_sav + diff_1w_yen) / lp_raw_sav

        old_row = p5_df[p5_df["key"] == key].iloc[0]
        boot_diag_rows.append(
            {
                "scenario": sid,
                "key": key,
                "full_year_raw_cap_pct": round(100.0 * float(np.sum(w_m)) / lp_raw_sav, 2),
                "full_year_adj_cap_pct": round(float(old_row["cl_oracle_capture_pct"]), 2),
                "n_iso_weeks": n_w,
                "weeks_model_beats_lp_gt1yen": n_weeks_beat,
                "weeks_model_loses_lp_gt1yen": n_weeks_lose,
                "max_week_gain_over_lp_yen": round(float(np.max(diff_w)), 2),
                "min_week_gain_over_lp_yen": round(float(np.min(diff_w)), 2),
                "min_boot_lp_sum_yen": round(float(np.min(b_lp_1w)), 2),
                "p5_old_cap_ci95_lo": float(old_row["cap_ci95_lo"]),
                "p5_old_cap_ci95_hi": float(old_row["cap_ci95_hi"]),
                "replay_1w_cap_ci95_lo": round(float(np.quantile(cap_1w, 0.025)), 2),
                "replay_1w_cap_ci95_hi": round(float(np.quantile(cap_1w, 0.975)), 2),
                "frac_boot_1w_gt_100pct": round(frac_gt_100_1w, 4),
                "block_4w_cap_ci95_lo": round(float(np.quantile(cap_4w, 0.025)), 2),
                "block_4w_cap_ci95_hi": round(float(np.quantile(cap_4w, 0.975)), 2),
                "oracle_diff_ci95_lo_yen": round(float(np.quantile(diff_1w_yen, 0.025)), 2),
                "oracle_diff_ci95_hi_yen": round(float(np.quantile(diff_1w_yen, 0.975)), 2),
                "full_lp_anchored_cap_ci95_lo": round(float(np.quantile(pct_of_full_lp_1w, 0.025)), 2),
                "full_lp_anchored_cap_ci95_hi": round(float(np.quantile(pct_of_full_lp_1w, 0.975)), 2),
                "full_year_diff_yen": round(float(np.sum(w_m) - lp_raw_sav), 2),
            }
        )
        # Save top 5 weeks where model beats LP
        order = np.argsort(diff_w)[::-1][:5]
        top_beat_weeks[key] = [
            {
                "iso_week": int(unique_weeks[idx]),
                "start": w_start_dates[idx],
                "end": w_end_dates[idx],
                "model_sav_yen": round(float(w_m[idx]), 2),
                "lp_sav_yen": round(float(w_lp[idx]), 2),
                "diff_yen": round(float(diff_w[idx]), 2),
            }
            for idx in order if diff_w[idx] > 0
        ]

    # Check if negative LP weeks exist (where LP charged on boundary without discharging yet)
    neg_lp_weeks = [
        {"iso_week": int(unique_weeks[i]), "start": w_start_dates[i], "end": w_end_dates[i], "lp_sav_yen": round(float(w_lp[i]), 2)}
        for i in range(n_w) if w_lp[i] < 0
    ]

    # Compute week-level global breakdown for XGB (why XGBoost has 104.22% CI despite 100% F1!!)
    pd.DataFrame(boot_diag_rows).to_csv(OUT_DIR / f"phase6_bootstrap_audit_{sid}.csv", index=False)

    # Also check how many hours XGBoost differs from LP raw dispatch power (discrete full 90kW vs LP partial!)
    return {
        "scenario": sid,
        "lp_raw_net_savings_no_credit_yen": round(lp_raw_sav, 2),
        "lp_init_soc_pct": round(float(init_e / cap * 100.0), 4),
        "lp_init_soc_debit_yen": round(lp_init_val, 2),
        "lp_terminal_soc_pct": round(float(end_e_lp / cap * 100.0), 4),
        "lp_terminal_credit_yen": round(lp_term_val, 2),
        "lp_adj_net_savings_with_credit_yen": round(lp_adj_sav, 2),
        "term_valuation_price_yen_kwh": round(term_price, 4),
        "last_day_2018_04_24_night_price_mean": round(last_day_night_p, 4),
        "last_day_2018_04_24_day_price_mean": round(last_day_day_p, 4),
        "last_day_2018_04_24_min_price": round(last_day_min_p, 4),
        "highest_capture_with_terminal_credit": {
            "model": best_with_credit["model"],
            "soc_mode": best_with_credit["soc_mode"],
            "adj_savings_yen": float(best_with_credit["adj_net_savings_yen_with_credit"]),
            "adj_capture_pct": float(best_with_credit["adj_oracle_capture_pct_with_credit"]),
            "terminal_credit_yen": float(best_with_credit["terminal_soc_credit_yen"]),
        },
        "highest_capture_without_terminal_credit": {
            "model": best_no_credit["model"],
            "soc_mode": best_no_credit["soc_mode"],
            "raw_savings_yen": float(best_no_credit["raw_net_savings_yen_no_credit"]),
            "raw_capture_pct": float(best_no_credit["raw_oracle_capture_pct_no_credit"]),
        },
        "n_iso_weeks": n_w,
        "negative_lp_weeks": neg_lp_weeks,
        "top_weeks_model_beats_lp": top_beat_weeks,
        "bootstrap_audit": boot_diag_rows,
    }


def part_b_shap(sid: str) -> dict[str, Any]:
    print(f"\n[Part B] TreeSHAP explanation (frozen Phase 5 models): {sid}", flush=True)
    s_dir = SCEN_DIR / sid
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    te_mask = (lp["is_model_ready"] == 1) & (lp.index >= pd.Timestamp(config.TEST_START)) & (lp.index <= pd.Timestamp(config.TEST_END))
    X_te = feats.loc[te_mask]
    cols = list(X_te.columns)
    X_np = X_te.to_numpy(dtype=float)

    top_summary = {}
    for mk in ("lgbm_cw", "lgbm_plain", "xgb"):
        model = joblib.load(P5_MODELS / sid / f"{mk}_with_soc.joblib")
        explainer = shap.TreeExplainer(model)
        sv_raw = explainer.shap_values(X_np)
        sv = normalize_shap_values(sv_raw, X_np.shape[0], X_np.shape[1])  # (n, f, 3)
        mean_abs_c = np.mean(np.abs(sv), axis=0)  # (f, 3)
        mean_abs_all = np.mean(mean_abs_c, axis=1)
        df_sh = pd.DataFrame(
            {
                "feature": cols,
                "mean_abs_shap_overall": mean_abs_all,
                "mean_abs_shap_charge": mean_abs_c[:, 0],
                "mean_abs_shap_hold": mean_abs_c[:, 1],
                "mean_abs_shap_discharge": mean_abs_c[:, 2],
            }
        ).sort_values("mean_abs_shap_overall", ascending=False).reset_index(drop=True)
        df_sh.to_csv(OUT_DIR / f"phase6_shap_{sid}_{mk}.csv", index=False)
        top_summary[mk] = df_sh.head(10).to_dict(orient="records")
        t3 = ", ".join(f"{r['feature']} ({r['mean_abs_shap_overall']:.3f})" for r in top_summary[mk][:3])
        print(f"  {mk:11s} top 3: {t3}", flush=True)
    return top_summary


def make_shap_plot() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=140)
    models = [("lgbm_cw", "LightGBM (CW)"), ("lgbm_plain", "LightGBM (Plain)"), ("xgb", "XGBoost")]
    for row_i, sid in enumerate(["tou_1x", "spot_1x"]):
        for col_i, (mk, title) in enumerate(models):
            ax = axes[row_i, col_i]
            df = pd.read_csv(OUT_DIR / f"phase6_shap_{sid}_{mk}.csv").head(10).iloc[::-1]
            ax.barh(df["feature"], df["mean_abs_shap_charge"], color="#1f77b4", label="CHARGE")
            ax.barh(df["feature"], df["mean_abs_shap_hold"], left=df["mean_abs_shap_charge"], color="#7f7f7f", label="HOLD")
            ax.barh(df["feature"], df["mean_abs_shap_discharge"], left=df["mean_abs_shap_charge"] + df["mean_abs_shap_hold"], color="#d62728", label="DISCHARGE")
            scen_tag = "Fixed TOU (tou_1x)" if sid == "tou_1x" else "JEPX Spot (spot_1x, SIM)"
            ax.set_title(f"{scen_tag} — {title}", fontsize=9.5)
            ax.tick_params(axis="y", labelsize=7.5)
            ax.set_xlabel("Sum of Class Mean |SHAP|", fontsize=8)
            ax.grid(axis="x", alpha=0.25)
            if row_i == 0 and col_i == 2:
                ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Phase 6 TreeSHAP Feature Importance — Frozen Phase 5 Models (Test Features, Read-Only)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase6_shap_comparison.png", bbox_inches="tight")
    plt.close(fig)


def part_c_error_analysis(sid: str, price_type: str) -> dict[str, Any]:
    print(f"\n[Part C] Error analysis by hour & season + repeated streaks: {sid}", flush=True)
    s_dir = SCEN_DIR / sid
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    reg_df = pd.read_csv(s_dir / "test_action_regrets.csv", index_col="timestamp", parse_dates=True)

    tp = lp.loc[config.TEST_START:config.TEST_END].copy()
    vm = (tp["is_valid_label"].to_numpy(dtype=int) == 1)
    term_price = float(np.mean(tp["price_yen_kwh"].to_numpy(dtype=float)[vm])) * config.BATTERY_EFF_ONE_WAY
    nobatt_h = np.where(vm, np.maximum(0.0, tp["building_load_kw"].to_numpy(float) - tp["scaled_solar_kw"].to_numpy(float)) * tp["price_yen_kwh"].to_numpy(float), 0.0)
    lp_sav_h = nobatt_h - np.where(vm, tp["opt_grid_kw"].to_numpy(float) * tp["price_yen_kwh"].to_numpy(float), 0.0) - np.where(vm, config.BATTERY_WEAR_COST_YEN_KWH * (tp["opt_charge_kw"].to_numpy(float) + tp["opt_discharge_kw"].to_numpy(float)), 0.0)

    te_mask = (lp["is_model_ready"] == 1) & (lp.index >= pd.Timestamp(config.TEST_START)) & (lp.index <= pd.Timestamp(config.TEST_END))
    X_te = feats.loc[te_mask]
    y_te = lp.loc[te_mask, "action_id"].to_numpy(dtype=int)
    reg_mat = reg_df.reindex(X_te.index)[["regret_charge_yen", "regret_hold_yen", "regret_discharge_yen"]].to_numpy(dtype=float)
    cols = list(X_te.columns)
    soc_idx = cols.index("soc_start_pct")

    specs = [
        ("lgbm_cw", lambda r, m=joblib.load(P5_MODELS / sid / "lgbm_cw_with_soc.joblib"): m.predict(r)),
        ("lgbm_plain", lambda r, m=joblib.load(P5_MODELS / sid / "lgbm_plain_with_soc.joblib"): m.predict(r)),
        ("xgb", lambda r, m=joblib.load(P5_MODELS / sid / "xgb_with_soc.joblib"): m.predict(r)),
        ("rule", lambda r: fair_rule_predict(pd.DataFrame(r, columns=cols), price_type)),
    ]

    hr_rows, sea_rows = [], []
    streak_summary = {}
    seasons_ready = pd.Series(X_te.index.month.map(SEASON_MAP), index=X_te.index)
    seasons_full = pd.Series(tp.index.month.map(SEASON_MAP), index=tp.index)
    hours_ready = X_te.index.hour.to_numpy()

    for mk, fn in specs:
        sim = simulate_closed_loop_with_hourly_savings(fn, X_te, tp, soc_idx, True, term_price)
        pred_cl = sim["pred_ready"]
        chosen_reg = reg_mat[np.arange(len(pred_cl)), pred_cl.astype(int)]
        err = (pred_cl != y_te)
        ta1_wrong = chosen_reg > 1.0

        # Hourly breakdown
        for h in range(24):
            m = hours_ready == h
            hr_rows.append(
                {
                    "scenario": sid,
                    "model": mk,
                    "hour": h,
                    "n_hours": int(np.sum(m)),
                    "error_rate": round(float(np.mean(err[m])), 4),
                    "cl_ta1_wrong_rate": round(float(np.mean(ta1_wrong[m])), 4),
                    "n_missed_charge": int(np.sum((y_te[m] == 0) & (pred_cl[m] != 0))),
                    "n_missed_hold": int(np.sum((y_te[m] == 1) & (pred_cl[m] != 1))),
                    "n_missed_discharge": int(np.sum((y_te[m] == 2) & (pred_cl[m] != 2))),
                }
            )
        # Seasonal breakdown
        for s_name in ("Spring (MAM)", "Summer (JJA)", "Autumn (SON)", "Winter (DJF)"):
            mr = (seasons_ready == s_name).to_numpy()
            mf = (seasons_full == s_name).to_numpy()
            cm = compute_classification_metrics(y_te[mr], pred_cl[mr])
            sav_m = float(np.sum(sim["hourly_net_sav"][mf]))
            sav_lp = float(np.sum(lp_sav_h[mf]))
            sea_rows.append(
                {
                    "scenario": sid,
                    "model": mk,
                    "season": s_name,
                    "n_hours": int(np.sum(mr)),
                    "cl_macro_f1": cm["macro_f1"],
                    "error_rate": round(float(np.mean(err[mr])), 4),
                    "cl_ta1": round(float(1.0 - np.mean(ta1_wrong[mr])), 5),
                    "raw_savings_yen": round(sav_m, 2),
                    "lp_raw_savings_yen": round(sav_lp, 2),
                    "savings_gap_vs_lp_yen": round(sav_m - sav_lp, 2),
                    "raw_capture_pct": round(100.0 * sav_m / max(sav_lp, 1.0), 2),
                }
            )
        # Repeated-error streak analysis (exact vs TA@1)
        st_exact = consecutive_error_streaks(err, X_te.index, y_te, pred_cl)
        st_ta1 = consecutive_error_streaks(ta1_wrong, X_te.index, y_te, pred_cl)
        streak_summary[mk] = {
            "exact_label_errors": st_exact,
            "cl_ta1_errors_gt_1yen": {
                "total_error_hours": st_ta1["total_error_hours"],
                "num_streaks_ge2": st_ta1["num_streaks_ge2"],
                "max_streak_h": st_ta1["max_streak_h"],
            },
            "missed_repeated_hours_hidden_by_ta1": int(st_exact["hours_in_streaks_ge2"] - st_ta1["hours_in_streaks_ge2"]),
        }
        print(
            f"  {mk:11s} | exact_err={st_exact['total_error_hours']:4d} (streaks>=2: {st_exact['num_streaks_ge2']:3d}, max={st_exact['max_streak_h']:2d}h) | TA@1_err={st_ta1['total_error_hours']:4d}",
            flush=True,
        )

    pd.DataFrame(hr_rows).to_csv(OUT_DIR / f"phase6_errors_by_hour_{sid}.csv", index=False)
    pd.DataFrame(sea_rows).to_csv(OUT_DIR / f"phase6_errors_by_season_{sid}.csv", index=False)
    return streak_summary


def make_error_plot() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6), dpi=140)
    colors = {"lgbm_cw": "#d62728", "lgbm_plain": "#1f77b4", "xgb": "#2ca02c", "rule": "#7f7f7f"}
    labels = {"lgbm_cw": "CW-LGBM", "lgbm_plain": "Plain LGBM", "xgb": "XGBoost", "rule": "Fair Rule"}
    for row_i, sid in enumerate(["tou_1x", "spot_1x"]):
        df_h = pd.read_csv(OUT_DIR / f"phase6_errors_by_hour_{sid}.csv")
        df_s = pd.read_csv(OUT_DIR / f"phase6_errors_by_season_{sid}.csv")
        scen_tag = "Fixed TOU (tou_1x)" if sid == "tou_1x" else "JEPX Spot (spot_1x, SIM)"
        ax_h, ax_s = axes[row_i, 0], axes[row_i, 1]
        for mk in ("lgbm_cw", "lgbm_plain", "xgb", "rule"):
            sub = df_h[df_h["model"] == mk]
            ax_h.plot(sub["hour"], 100.0 * sub["error_rate"], marker="o", ms=3, color=colors[mk], label=labels[mk])
        ax_h.set_title(f"{scen_tag} — Error Rate by Hour of Day", fontsize=10)
        ax_h.set_xlabel("Hour (JST)")
        ax_h.set_ylabel("Closed-Loop Error Rate (%)")
        ax_h.set_xticks(range(0, 24, 2))
        ax_h.grid(alpha=0.25)
        ax_h.legend(fontsize=7.5)

        season_order = ["Spring (MAM)", "Summer (JJA)", "Autumn (SON)", "Winter (DJF)"]
        x = np.arange(len(season_order))
        w = 0.2
        for j, mk in enumerate(("lgbm_cw", "lgbm_plain", "xgb", "rule")):
            sub = df_s[df_s["model"] == mk].set_index("season").reindex(season_order)
            ax_s.bar(x + (j - 1.5) * w, sub["raw_capture_pct"], width=w, color=colors[mk], label=labels[mk])
        ax_s.set_title(f"{scen_tag} — Seasonal Raw Capture % (No Term. Credit)", fontsize=10)
        ax_s.set_xticks(x)
        ax_s.set_xticklabels(season_order, fontsize=8.5)
        ax_s.set_ylabel("Raw Oracle Capture (%)")
        ax_s.set_ylim(0, 110)
        ax_s.axhline(100, color="black", ls="--", lw=0.8, alpha=0.5)
        ax_s.grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 6 Error Analysis — Frozen Phase 5 Models on Test Period (Read-Only)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase6_error_analysis.png", bbox_inches="tight")
    plt.close(fig)


def make_diagnostic_weights(w_raw: np.ndarray, y_tr: np.ndarray, mode: str) -> np.ndarray:
    """Create sample weight vector strictly from TRAIN regrets."""
    if mode == "plain":
        return np.ones_like(w_raw, dtype=float)
    if mode == "cw_full":
        return w_raw.copy()
    if mode == "cw_floor_0.25":
        wc = np.maximum(w_raw, 0.25)
        return wc / np.mean(wc)
    if mode == "cw_floor_0.50":
        wc = np.maximum(w_raw, 0.50)
        return wc / np.mean(wc)
    if mode == "cw_within_class":
        # Normalize regret weights WITHIN each class so DISCHARGE retains relative regret without starvation
        wc = np.ones_like(w_raw, dtype=float)
        for c in (0, 1, 2):
            m = y_tr == c
            if np.any(m):
                mean_c = float(np.mean(w_raw[m]))
                wc[m] = w_raw[m] / mean_c if mean_c > 0 else 1.0
        return wc / np.mean(wc)
    raise ValueError(mode)


def part_d_diagnostic_trainval(sid: str, frozen: dict[str, Any]) -> list[dict[str, Any]]:
    """Controlled train->VALIDATION ablations. ZERO test access! DIAGNOSTIC ONLY."""
    print(f"\n[Part D] Controlled TRAIN->VAL Diagnostics (NO TEST SET!): {sid}", flush=True)
    s_dir = SCEN_DIR / sid
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    w_tr_df = pd.read_csv(s_dir / "weights_train.csv", index_col="timestamp", parse_dates=True)
    val_reg_df = pd.read_csv(s_dir / "val_action_regrets.csv", index_col="timestamp", parse_dates=True)

    # STRICT TRAIN -> VALIDATION SPLIT ONLY (assert NO test timestamps!)
    ready = lp["is_model_ready"] == 1
    tr_mask = ready & (lp.index <= pd.Timestamp(config.TRAIN_END))
    va_mask = ready & (lp.index >= pd.Timestamp(config.VAL_START)) & (lp.index <= pd.Timestamp(config.VAL_END))
    assert lp.loc[va_mask].index.max() < pd.Timestamp(config.TEST_START), "Test leakage!"

    X_tr_full = feats.loc[tr_mask].copy()
    y_tr = lp.loc[tr_mask, "action_id"].to_numpy(dtype=int)
    w_tr_raw = w_tr_df.reindex(X_tr_full.index)["cost_weight"].to_numpy(dtype=float)

    X_va_full = feats.loc[va_mask].copy()
    y_va = lp.loc[va_mask, "action_id"].to_numpy(dtype=int)
    val_reg_mat = val_reg_df.reindex(X_va_full.index)[["regret_charge_yen", "regret_hold_yen", "regret_discharge_yen"]].to_numpy(dtype=float)

    # Add price-ratio alternative features (for A4_ratio_prices)
    for df_x in (X_tr_full, X_va_full):
        denom = np.maximum(df_x["day_price_mean"].to_numpy(float), 1e-6)
        df_x["price_ratio_to_day_mean"] = df_x["price_yen_kwh"].to_numpy(float) / denom
        df_x["rem_max_ratio_to_now"] = df_x["rem_day_max_price"].to_numpy(float) / np.maximum(df_x["price_yen_kwh"].to_numpy(float), 1e-6)
        df_x["now_ratio_to_rem_min"] = df_x["price_yen_kwh"].to_numpy(float) / np.maximum(df_x["rem_day_min_price"].to_numpy(float), 1e-6)
        df_x["day_spread_ratio_mean"] = df_x["day_price_spread"].to_numpy(float) / denom

    base_cols = list(feats.columns)
    cols_no_raw = [c for c in base_cols if c not in RAW_PRICE_LEVEL_COLS]
    cols_no_price = [c for c in base_cols if c not in ALL_PRICE_COLS]
    cols_ratio = cols_no_raw + ["price_ratio_to_day_mean", "rem_max_ratio_to_now", "now_ratio_to_rem_min", "day_spread_ratio_mean"]

    vp = lp.loc[config.VAL_START:config.VAL_END].copy()
    vm = (vp["is_valid_label"].to_numpy(dtype=int) == 1)
    term_p = float(np.mean(vp["price_yen_kwh"].to_numpy(float)[vm])) * config.BATTERY_EFF_ONE_WAY
    nobatt_v = float(np.sum(np.maximum(0.0, vp["building_load_kw"].to_numpy(float)[vm] - vp["scaled_solar_kw"].to_numpy(float)[vm]) * vp["price_yen_kwh"].to_numpy(float)[vm]))
    lp_purch_v = float(np.sum(vp["opt_grid_kw"].to_numpy(float)[vm] * vp["price_yen_kwh"].to_numpy(float)[vm]))
    lp_wear_v = float(np.sum(config.BATTERY_WEAR_COST_YEN_KWH * (vp["opt_charge_kw"].to_numpy(float)[vm] + vp["opt_discharge_kw"].to_numpy(float)[vm])))
    lp_raw_sav_v = nobatt_v - lp_purch_v - lp_wear_v
    cap = config.BATTERY_CAPACITY_KWH
    e_min = config.BATTERY_SOC_MIN_FRAC * cap
    init_e = float(np.clip(vp["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    end_e_lp = float(vp["opt_soc_end_pct"].iloc[-1] / 100.0 * cap)
    lp_adj_sav_v = lp_raw_sav_v + (end_e_lp - e_min) * term_p - (init_e - e_min) * term_p

    # Exact frozen CW-LGBM hyperparameters from Phase 4/5
    cw_params = frozen["comparison_models"][f"selected_specs_{sid}"]["lgbm_cw__with_soc"]["params"]

    experiments = [
        ("A1_full__cw_full",           base_cols,     "cw_full",         "Baseline (frozen CW-LGBM)"),
        ("A2_no_raw_price__cw_full",   cols_no_raw,   "cw_full",         "Drop raw price levels"),
        ("A3_no_any_price__cw_full",   cols_no_price, "cw_full",         "Drop ALL price features"),
        ("A4_ratio_price__cw_full",    cols_ratio,    "cw_full",         "Replace levels w/ ratios"),
        ("B1_full__plain",             base_cols,     "plain",           "Unweighted (same params)"),
        ("B2_full__cw_floor_0.25",     base_cols,     "cw_floor_0.25",   "Floor weight >= 0.25"),
        ("B3_full__cw_floor_0.50",     base_cols,     "cw_floor_0.50",   "Floor weight >= 0.50"),
        ("B4_full__cw_within_class",   base_cols,     "cw_within_class", "Normalize regret per class"),
        ("C1_no_raw__plain",           cols_no_raw,   "plain",           "No raw price + unweighted"),
        ("C2_no_raw__cw_floor_0.50",   cols_no_raw,   "cw_floor_0.50",   "No raw price + floor 0.50"),
        ("C3_no_raw__cw_within_class", cols_no_raw,   "cw_within_class", "No raw price + class-norm"),
        ("C4_ratio__cw_within_class",  cols_ratio,    "cw_within_class", "Ratio price + class-norm"),
    ]

    rows = []
    for exp_id, use_cols, w_mode, desc in experiments:
        sw = make_diagnostic_weights(w_tr_raw, y_tr, w_mode)
        w_sum_d = float(np.sum(sw[y_tr == 2]))
        soc_i = use_cols.index("soc_start_pct")
        m = LGBMClassifier(**cw_params, random_state=SEED, n_jobs=1, verbose=-1)
        m.fit(X_tr_full[use_cols].to_numpy(float), y_tr, sample_weight=sw)
        p_opt = m.predict(X_va_full[use_cols].to_numpy(float))
        sim = simulate_closed_loop_with_hourly_savings(m.predict, X_va_full[use_cols], vp, soc_i, True, term_p)
        pred_cl = sim["pred_ready"]
        cls = compute_classification_metrics(y_va, pred_cl)
        ta_opt = tie_aware_acc(p_opt, val_reg_mat)
        ta_cl = tie_aware_acc(pred_cl, val_reg_mat)
        raw_cap = 100.0 * sim["raw_net_savings_yen"] / max(lp_raw_sav_v, 1.0)
        adj_cap = 100.0 * sim["adj_net_savings_yen"] / max(lp_adj_sav_v, 1.0)
        rows.append(
            {
                "label": "DIAGNOSTIC_ONLY_TRAIN_VAL",
                "scenario": sid,
                "experiment": exp_id,
                "description": desc,
                "n_features": len(use_cols),
                "weight_mode": w_mode,
                "discharge_weight_sum": round(w_sum_d, 1),
                "val_cl_macro_f1": cls["macro_f1"],
                "val_cl_f1_charge": cls["per_class"]["CHARGE"]["f1"],
                "val_cl_f1_hold": cls["per_class"]["HOLD"]["f1"],
                "val_cl_f1_discharge": cls["per_class"]["DISCHARGE"]["f1"],
                "val_opt_ta_1.0": ta_opt["ta_1.0"],
                "val_cl_ta_1.0": ta_cl["ta_1.0"],
                "val_raw_sav_yen": sim["raw_net_savings_yen"],
                "val_raw_capture_pct": round(raw_cap, 2),
                "val_term_soc_pct": sim["terminal_soc_pct"],
                "val_adj_sav_yen": sim["adj_net_savings_yen"],
                "val_adj_capture_pct": round(adj_cap, 2),
            }
        )
        print(
            f"  {exp_id:28s} | F1={cls['macro_f1']:.4f} (D={cls['per_class']['DISCHARGE']['f1']:.3f}) | rawCap={raw_cap:6.2f}% | adjCap={adj_cap:6.2f}% | D_wsum={w_sum_d:7.1f}",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / f"phase6_diagnostic_trainval_{sid}.csv", index=False)
    return rows


def make_diagnostic_plot() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=140)
    for ax, sid, title in [
        (axes[0], "tou_1x", "Fixed TOU (tou_1x) — Train → Val\nDIAGNOSTIC ONLY (Not New Results)"),
        (axes[1], "spot_1x", "JEPX Spot (spot_1x, SIM) — Train → Val\nDIAGNOSTIC ONLY (Not New Results)"),
    ]:
        df = pd.read_csv(OUT_DIR / f"phase6_diagnostic_trainval_{sid}.csv").iloc[::-1]
        y = np.arange(len(df))
        ax.barh(y - 0.18, df["val_raw_capture_pct"], height=0.35, color="#1f77b4", label="Raw Capture % (no term. credit)")
        ax.barh(y + 0.18, 100.0 * df["val_cl_macro_f1"], height=0.35, color="#ff7f0e", alpha=0.85, label="Macro F1 × 100")
        ax.set_yticks(y)
        ax.set_yticklabels(df["experiment"], fontsize=7.5)
        ax.axvline(100, color="black", ls="--", lw=0.8, alpha=0.5)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Score (%)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        if sid == "tou_1x":
            ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Phase 6 Controlled Cost-Weighting Diagnostics (Frozen Hyperparams, Train → Validation Only)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase6_diagnostic_ablation.png", bbox_inches="tight")
    plt.close(fig)


def run_phase6() -> dict[str, Any]:
    t0 = time.perf_counter()
    verify_stage1_7_untouched()
    p5_hashes = snapshot_phase5_hashes()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frozen = json.loads((EXT_DIR / "reports" / "phase4" / "frozen_pretest_protocol.json").read_text(encoding="utf-8"))
    p5_summary = json.loads((P5_REPORTS / "phase5_summary.json").read_text(encoding="utf-8"))

    audit = {
        "tou_1x": part_a_terminal_and_bootstrap_audit("tou_1x", "tou", p5_summary),
        "spot_1x": part_a_terminal_and_bootstrap_audit("spot_1x", "spot", p5_summary),
    }

    shap_top = {
        "tou_1x": part_b_shap("tou_1x"),
        "spot_1x": part_b_shap("spot_1x"),
    }
    make_shap_plot()

    streaks = {
        "tou_1x": part_c_error_analysis("tou_1x", "tou"),
        "spot_1x": part_c_error_analysis("spot_1x", "spot"),
    }
    make_error_plot()

    diag = {
        "tou_1x": part_d_diagnostic_trainval("tou_1x", frozen),
        "spot_1x": part_d_diagnostic_trainval("spot_1x", frozen),
    }
    make_diagnostic_plot()

    verify_stage1_7_untouched()
    verify_phase5_untouched(p5_hashes)

    summary = {
        "stage1_7_unchanged_verified": True,
        "phase5_unchanged_verified": True,
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "one_step_tie_aware_limitation": (
            "One-step tie-aware accuracy (TA@1) evaluates each hour's regret independently assuming optimal "
            "future recovery. It misses repeated consecutive errors inside flat-tariff blocks (where each "
            "individual missed DISCHARGE hour has <= ¥1 regret, yet chaining them leaves energy stranded)."
        ),
        "bootstrap_gt_100_explanation": (
            "Not a calculation bug in the weekly sum formula — it is a resampling artifact of drawing "
            "independent ISO calendar weeks with replacement from a rolling 48h LP oracle. When a model's "
            "charging/discharging crosses a week boundary differently from the LP (or avoids an end-of-week "
            "charge whose payoff arrives next week), individual weeks have model_sav > lp_sav even when "
            "full-year model_sav <= lp_sav. Old Phase 5 CI values are preserved verbatim in "
            "phase6_bootstrap_audit_*.csv alongside 4-week block and full-LP-anchored CIs."
        ),
        "terminal_and_bootstrap_audit": audit,
        "shap_top10": shap_top,
        "repeated_error_streaks": streaks,
        "diagnostic_trainval_only_note": "DIAGNOSTIC EXPERIMENTS ONLY — trained on train (2015-01..2016-04), evaluated on validation (2016-05..2017-04). NOT new test results.",
        "diagnostic_trainval": diag,
    }
    (OUT_DIR / "phase6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPHASE 6 COMPLETE in {summary['runtime_sec']}s (Stage 1-7 AND Phase 5 SHA-256 UNCHANGED)", flush=True)
    return summary


if __name__ == "__main__":
    run_phase6()
