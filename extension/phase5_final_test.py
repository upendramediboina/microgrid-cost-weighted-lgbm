"""Phase 5: Final frozen-protocol test evaluation on `tou_1x` and `spot_1x`.

STRICT RULES:
  - Loads `extension/reports/phase4/frozen_pretest_protocol.json` verbatim.
  - ZERO changes to models, features, or settings after viewing test results.
  - All costs from CLOSED-LOOP Mode (b) ONLY with uniform terminal SOC valuation.
  - Tie-aware accuracy (0.1, 1.0, 10.0 yen) reported TWO ways:
      (i)  at optimizer's SOC (`opt_soc`)
      (ii) closed-loop (`cl`) — explicitly noting it can penalize harmless timing shifts
           because the model's evolving SOC differs from the optimizer's.
  - Weekly block bootstrap 95% CIs (B=2,000, seed=42) + paired differences highlighted for:
      main model (CW-LightGBM with_soc) vs XGBoost, Plain LightGBM, and Fair Domain Rule.
  - Spearman rank correlation & scatter plot: Macro F1 vs Adjusted Net Savings / Oracle Capture.
  - Sensitivity analysis on battery capacity, efficiency, and wear cost.
  - Reports ALL results honestly including poor ones. Stage 1–7 SHA-256 verified unchanged.
"""

from __future__ import annotations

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
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.evaluation import compute_classification_metrics
from extension.phase3_scenarios import solve_window_lp_fast, verify_stage1_7_untouched
from extension.phase4b_train_val import (
    ExtLSTM,
    SEED,
    SEQ_LEN,
    build_causal_seqs,
    fair_rule_predict,
    fit_lstm,
)

EXT_DIR = PROJECT_ROOT / "extension"
SCEN_DIR = EXT_DIR / "data" / "processed" / "scenarios"
OUT_DIR = EXT_DIR / "reports" / "phase5"
MODELS_DIR = EXT_DIR / "models" / "phase5"
N_BOOT = 2000


def compute_test_regret_matrix(sid: str, lp: pd.DataFrame) -> pd.DataFrame:
    """Compute exact 3-action counterfactual LP regret matrix on test hours (for tie-aware metric ONLY)."""
    out_csv = SCEN_DIR / sid / "test_action_regrets.csv"
    if out_csv.exists():
        return pd.read_csv(out_csv, index_col="timestamp", parse_dates=True)

    t0 = time.perf_counter()
    load_arr = lp["building_load_kw"].to_numpy(dtype=float)
    solar_arr = lp["scaled_solar_kw"].to_numpy(dtype=float)
    price_arr = lp["price_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (lp["is_valid_label"].to_numpy(dtype=int) == 1)
    soc_s_arr = lp["opt_soc_start_pct"].to_numpy(dtype=float) / 100.0
    test_mask = (lp["is_model_ready"].to_numpy(dtype=int) == 1) & (lp.index >= pd.Timestamp(config.TEST_START))
    positions = np.where(test_mask)[0]
    y_true = lp["action_id"].to_numpy(dtype=int)[positions]
    reg_mat = np.full((len(positions), 3), np.inf, dtype=float)
    n_total = len(lp)

    for i, (pos, opt_a) in enumerate(zip(positions, y_true)):
        end_w = min(int(pos) + config.LP_HORIZON_HOURS, n_total)
        l_w, s_w, p_w, v_w = load_arr[pos:end_w], solar_arr[pos:end_w], price_arr[pos:end_w], valid_arr[pos:end_w]
        e0 = float(soc_s_arr[pos])
        base = solve_window_lp_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=None)
        if not base["feasible"]:
            continue
        reg_mat[i, int(opt_a)] = 0.0
        for a in (0, 1, 2):
            if a == int(opt_a):
                continue
            sol_a = solve_window_lp_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=a)
            if sol_a["feasible"]:
                reg_mat[i, a] = max(0.0, sol_a["econ_cost_yen"] - base["econ_cost_yen"])

    df_reg = pd.DataFrame(
        {"action_id": y_true, "regret_charge_yen": reg_mat[:, 0], "regret_hold_yen": reg_mat[:, 1], "regret_discharge_yen": reg_mat[:, 2]},
        index=lp.index[positions],
    )
    df_reg.index.name = "timestamp"
    df_reg.to_csv(out_csv)
    print(f"  Computed {sid} test regret matrix ({len(df_reg)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_reg


def tie_aware_acc(preds: np.ndarray, reg_mat: np.ndarray) -> dict[str, float]:
    chosen = reg_mat[np.arange(len(preds)), preds.astype(int)]
    return {
        "ta_0.1": round(float(np.mean(chosen <= 0.1)), 5),
        "ta_1.0": round(float(np.mean(chosen <= 1.0)), 5),
        "ta_10.0": round(float(np.mean(chosen <= 10.0)), 5),
    }


def simulate_closed_loop_with_hourly_savings(
    predict_row_fn,
    X_test: pd.DataFrame,
    test_period_df: pd.DataFrame,
    soc_col_idx: int | None,
    has_soc: bool,
    term_price_per_kwh: float,
    capacity_kwh: float = config.BATTERY_CAPACITY_KWH,
    max_power_kw: float = config.BATTERY_MAX_POWER_KW,
    eta: float = config.BATTERY_EFF_ONE_WAY,
    wear_cost: float = config.BATTERY_WEAR_COST_YEN_KWH,
) -> dict[str, Any]:
    """Closed-loop Mode (b) simulation returning hourly net savings array for block bootstrap."""
    e_min = config.BATTERY_SOC_MIN_FRAC * capacity_kwh
    e_max = config.BATTERY_SOC_MAX_FRAC * capacity_kwh
    load = test_period_df["building_load_kw"].to_numpy(dtype=float)
    solar = test_period_df["scaled_solar_kw"].to_numpy(dtype=float)
    price = test_period_df["price_yen_kwh"].to_numpy(dtype=float)
    valid = (test_period_df["is_valid_label"].to_numpy(dtype=int) == 1)
    init_e = float(np.clip(test_period_df["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * capacity_kwh
    curr_e = init_e

    n = len(test_period_df)
    X_arr = X_test.to_numpy(dtype=float)
    ts_to_row = {ts: i for i, ts in enumerate(X_test.index)}
    preds_full = np.ones(n, dtype=int)
    c_arr, d_arr, g_arr = np.zeros(n), np.zeros(n), np.zeros(n)

    batch_preds = None
    if not has_soc or soc_col_idx is None:
        batch_preds = np.asarray(predict_row_fn(X_arr), dtype=int)

    for t, ts in enumerate(test_period_df.index):
        if not valid[t]:
            preds_full[t] = -1
            continue
        r_idx = ts_to_row.get(ts)
        if r_idx is not None:
            if batch_preds is not None:
                act = int(batch_preds[r_idx])
            else:
                rv = X_arr[r_idx].copy()
                rv[soc_col_idx] = curr_e / capacity_kwh * 100.0
                act = int(predict_row_fn(rv[None, :])[0])
        else:
            act = 1
        preds_full[t] = act

        if act == 0:
            c_t = min(max_power_kw, max(0.0, (e_max - curr_e) / eta))
            d_t = 0.0
        elif act == 2:
            c_t = 0.0
            d_t = min(max_power_kw, max(0.0, (curr_e - e_min) * eta))
        else:
            c_t = 0.0
            d_t = 0.0
        curr_e = float(np.clip(curr_e + eta * c_t - d_t / eta, e_min, e_max))
        g_arr[t] = max(0.0, load[t] - solar[t] + c_t - d_t)
        c_arr[t], d_arr[t] = c_t, d_t

    nobatt_h = np.where(valid, np.maximum(0.0, load - solar) * price, 0.0)
    purch_h = np.where(valid, g_arr * price, 0.0)
    wear_h = np.where(valid, wear_cost * (c_arr + d_arr), 0.0)
    net_sav_h = nobatt_h - purch_h - wear_h

    # Uniform terminal SOC energy valuation (same formula for EVERY model & LP Oracle!)
    init_val = (init_e - e_min) * term_price_per_kwh
    term_val = (curr_e - e_min) * term_price_per_kwh
    adj_net_sav = float(np.sum(net_sav_h) + term_val - init_val)

    ps = pd.Series(preds_full, index=test_period_df.index, dtype=int)
    return {
        "pred_ready": ps.reindex(X_test.index).to_numpy(dtype=int),
        "purchase_cost_yen": round(float(np.sum(purch_h)), 2),
        "wear_cost_yen": round(float(np.sum(wear_h)), 2),
        "terminal_soc_pct": round(float(curr_e / capacity_kwh * 100.0), 4),
        "terminal_soc_value_yen": round(float(term_val), 2),
        "init_soc_value_yen": round(float(init_val), 2),
        "raw_net_savings_yen": round(float(np.sum(net_sav_h)), 2),
        "adj_net_savings_yen": round(adj_net_sav, 2),
        "hourly_net_sav": net_sav_h,
    }


def lstm_closed_loop_test(
    model: ExtLSTM,
    dev: torch.device,
    scaler: StandardScaler,
    X_tv_raw: np.ndarray,
    X_test: pd.DataFrame,
    test_period_df: pd.DataFrame,
    soc_idx: int | None,
    has_soc: bool,
    term_price_per_kwh: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return BOTH opt-SOC predictions and closed-loop Mode (b) simulation for LSTM."""
    X_tv_s = scaler.transform(X_tv_raw)
    X_te_s = scaler.transform(X_test.to_numpy(dtype=float))
    seqs_opt = build_causal_seqs(X_te_s, SEQ_LEN, X_prefix=X_tv_s)
    with torch.no_grad():
        pred_opt = torch.argmax(model(torch.from_numpy(seqs_opt).to(dev)), dim=-1).cpu().numpy()

    if not has_soc or soc_idx is None:
        sim = simulate_closed_loop_with_hourly_savings(lambda arr: pred_opt, X_test, test_period_df, None, False, term_price_per_kwh)
        return pred_opt, sim

    cap, p_max, eta, wear = config.BATTERY_CAPACITY_KWH, config.BATTERY_MAX_POWER_KW, config.BATTERY_EFF_ONE_WAY, config.BATTERY_WEAR_COST_YEN_KWH
    e_min, e_max = config.BATTERY_SOC_MIN_FRAC * cap, config.BATTERY_SOC_MAX_FRAC * cap
    sc_mean, sc_scale = scaler.mean_, scaler.scale_
    buf = list(X_tv_raw[-(SEQ_LEN - 1):])
    X_arr = X_test.to_numpy(dtype=float)
    ts_to_row = {ts: i for i, ts in enumerate(X_test.index)}
    load = test_period_df["building_load_kw"].to_numpy(dtype=float)
    solar = test_period_df["scaled_solar_kw"].to_numpy(dtype=float)
    price = test_period_df["price_yen_kwh"].to_numpy(dtype=float)
    valid = (test_period_df["is_valid_label"].to_numpy(dtype=int) == 1)
    init_e = float(np.clip(test_period_df["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    curr_e = init_e
    n = len(test_period_df)
    preds_full = np.ones(n, dtype=int)
    c_arr, d_arr, g_arr = np.zeros(n), np.zeros(n), np.zeros(n)

    with torch.no_grad():
        for t, ts in enumerate(test_period_df.index):
            if not valid[t]:
                preds_full[t] = -1
                continue
            r_idx = ts_to_row.get(ts)
            if r_idx is not None:
                rv = X_arr[r_idx].copy()
                rv[soc_idx] = curr_e / cap * 100.0
                buf.append(rv)
                win_s = ((np.array(buf[-SEQ_LEN:], dtype=float) - sc_mean) / sc_scale).astype(np.float32)
                act = int(torch.argmax(model(torch.from_numpy(win_s[None, :, :]).to(dev)), dim=-1).item())
            else:
                act = 1
            preds_full[t] = act
            if act == 0:
                c_t = min(p_max, max(0.0, (e_max - curr_e) / eta))
                d_t = 0.0
            elif act == 2:
                c_t = 0.0
                d_t = min(p_max, max(0.0, (curr_e - e_min) * eta))
            else:
                c_t = 0.0
                d_t = 0.0
            curr_e = float(np.clip(curr_e + eta * c_t - d_t / eta, e_min, e_max))
            g_arr[t] = max(0.0, load[t] - solar[t] + c_t - d_t)
            c_arr[t], d_arr[t] = c_t, d_t

    nobatt_h = np.where(valid, np.maximum(0.0, load - solar) * price, 0.0)
    purch_h = np.where(valid, g_arr * price, 0.0)
    wear_h = np.where(valid, wear * (c_arr + d_arr), 0.0)
    net_sav_h = nobatt_h - purch_h - wear_h
    init_val = (init_e - e_min) * term_price_per_kwh
    term_val = (curr_e - e_min) * term_price_per_kwh
    ps = pd.Series(preds_full, index=test_period_df.index, dtype=int)
    sim = {
        "pred_ready": ps.reindex(X_test.index).to_numpy(dtype=int),
        "purchase_cost_yen": round(float(np.sum(purch_h)), 2),
        "wear_cost_yen": round(float(np.sum(wear_h)), 2),
        "terminal_soc_pct": round(float(curr_e / cap * 100.0), 4),
        "terminal_soc_value_yen": round(float(term_val), 2),
        "init_soc_value_yen": round(float(init_val), 2),
        "raw_net_savings_yen": round(float(np.sum(net_sav_h)), 2),
        "adj_net_savings_yen": round(float(np.sum(net_sav_h) + term_val - init_val), 2),
        "hourly_net_sav": net_sav_h,
    }
    return pred_opt, sim


def weekly_block_bootstrap(
    week_ids_full: np.ndarray,
    week_ids_ready: np.ndarray,
    y_true: np.ndarray,
    pred_dict: dict[str, np.ndarray],
    sav_h_dict: dict[str, np.ndarray],
    lp_sav_h: np.ndarray,
    main_key: str,
    compare_keys: list[str],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Weekly block bootstrap (B=2000) for absolute 95% CIs and paired model differences."""
    rng = np.random.default_rng(seed)
    unique_weeks = np.unique(week_ids_full)
    n_w = len(unique_weeks)
    w_to_idx = {w: i for i, w in enumerate(unique_weeks)}

    # Pre-aggregate weekly net savings per model (exact linearity!)
    def weekly_sum(arr: np.ndarray) -> np.ndarray:
        out = np.zeros(n_w)
        for i, w in enumerate(unique_weeks):
            out[i] = float(np.sum(arr[week_ids_full == w]))
        return out

    w_lp = weekly_sum(lp_sav_h)
    w_sav = {k: weekly_sum(v) for k, v in sav_h_dict.items()}

    # Pre-aggregate weekly 3x3 confusion counts per model (exact & 100x faster bootstrap macro F1!)
    def weekly_cm(preds: np.ndarray) -> np.ndarray:
        cms = np.zeros((n_w, 3, 3), dtype=np.int64)
        for i, w in enumerate(unique_weeks):
            m = week_ids_ready == w
            if np.any(m):
                np.add.at(cms[i], (y_true[m], preds[m]), 1)
        return cms

    def macro_f1_from_cm(cm: np.ndarray) -> float:
        tp = np.diag(cm).astype(float)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = 2 * tp + fp + fn
        f1s = np.where(denom > 0, 2 * tp / np.maximum(denom, 1.0), 0.0)
        return float(np.mean(f1s))

    w_cms = {k: weekly_cm(v) for k, v in pred_dict.items()}
    boot_idx = rng.integers(0, n_w, size=(n_boot, n_w))

    boot_sav = {k: np.sum(w_sav[k][boot_idx], axis=1) for k in sav_h_dict}
    boot_lp = np.maximum(np.sum(w_lp[boot_idx], axis=1), 1.0)
    boot_cap = {k: 100.0 * boot_sav[k] / boot_lp for k in sav_h_dict}
    boot_f1 = {}
    for k, cms in w_cms.items():
        arr = np.empty(n_boot)
        for b in range(n_boot):
            arr[b] = macro_f1_from_cm(cms[boot_idx[b]].sum(axis=0))
        boot_f1[k] = arr

    def ci95(arr: np.ndarray) -> list[float]:
        return [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)]

    abs_cis = {
        k: {
            "sav_ci95_yen": [round(float(np.quantile(boot_sav[k], 0.025)), 2), round(float(np.quantile(boot_sav[k], 0.975)), 2)],
            "capture_ci95_pct": [round(float(np.quantile(boot_cap[k], 0.025)), 2), round(float(np.quantile(boot_cap[k], 0.975)), 2)],
            "macro_f1_ci95": ci95(boot_f1[k]),
        }
        for k in sav_h_dict
    }

    paired = []
    for ck in compare_keys:
        if ck not in sav_h_dict:
            continue
        d_sav = boot_sav[main_key] - boot_sav[ck]
        d_cap = boot_cap[main_key] - boot_cap[ck]
        d_f1 = boot_f1[main_key] - boot_f1[ck]
        obs_sav = float(np.sum(w_sav[main_key]) - np.sum(w_sav[ck]))
        obs_cap = float(100.0 * obs_sav / max(float(np.sum(w_lp)), 1.0))
        obs_f1 = macro_f1_from_cm(w_cms[main_key].sum(axis=0)) - macro_f1_from_cm(w_cms[ck].sum(axis=0))
        lo_s, hi_s = float(np.quantile(d_sav, 0.025)), float(np.quantile(d_sav, 0.975))
        lo_f, hi_f = float(np.quantile(d_f1, 0.025)), float(np.quantile(d_f1, 0.975))
        paired.append(
            {
                "main_model": main_key,
                "comparison_model": ck,
                "diff_net_savings_yen": round(obs_sav, 2),
                "diff_sav_ci95_yen": [round(lo_s, 2), round(hi_s, 2)],
                "sav_ci_excludes_zero": bool(lo_s > 0 or hi_s < 0),
                "diff_oracle_capture_pp": round(obs_cap, 2),
                "diff_capture_ci95_pp": [round(float(np.quantile(d_cap, 0.025)), 2), round(float(np.quantile(d_cap, 0.975)), 2)],
                "diff_macro_f1": round(obs_f1, 5),
                "diff_f1_ci95": [round(lo_f, 5), round(hi_f, 5)],
                "f1_ci_excludes_zero": bool(lo_f > 0 or hi_f < 0),
            }
        )
    return abs_cis, paired


def run_sensitivity(sid: str, main_model, X_test: pd.DataFrame, lp: pd.DataFrame) -> list[dict[str, Any]]:
    """Sensitivity analysis on battery capacity, one-way efficiency, and wear cost (test period)."""
    tp = lp.loc[config.TEST_START:config.TEST_END].copy()
    l_arr = tp["building_load_kw"].to_numpy(dtype=float)
    s_arr = tp["scaled_solar_kw"].to_numpy(dtype=float)
    p_arr = tp["price_yen_kwh"].to_numpy(dtype=float)
    v_arr = (tp["is_valid_label"].to_numpy(dtype=int) == 1)
    term_p = float(np.mean(p_arr[v_arr])) * 0.95
    nobatt = float(np.sum(np.maximum(0.0, l_arr[v_arr] - s_arr[v_arr]) * p_arr[v_arr]))
    soc_idx = list(X_test.columns).index("soc_start_pct")

    configs = [
        ("capacity_0.5x", 163.0, 0.95, 0.50),
        ("baseline",      326.0, 0.95, 0.50),
        ("capacity_2.0x", 652.0, 0.95, 0.50),
        ("eff_0.90",      326.0, 0.90, 0.50),
        ("eff_0.98",      326.0, 0.98, 0.50),
        ("wear_0.00",     326.0, 0.95, 0.00),
        ("wear_1.00",     326.0, 0.95, 1.00),
        ("wear_2.00",     326.0, 0.95, 2.00),
    ]
    rows = []
    for cname, cap, eff, wear in configs:
        # Solve rolling 48h/24h LP on test period
        n = len(tp)
        e_min = config.BATTERY_SOC_MIN_FRAC * cap
        curr_soc = float(np.clip(tp["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC))
        init_e = curr_soc * cap
        opt_g, opt_c, opt_d = np.zeros(n), np.zeros(n), np.zeros(n)
        for start in range(0, n, config.LP_APPLY_HOURS):
            end_w = min(start + config.LP_HORIZON_HOURS, n)
            end_a = min(start + config.LP_APPLY_HOURS, n)
            ka = end_a - start
            sol = solve_window_lp_fast(
                l_arr[start:end_w], s_arr[start:end_w], p_arr[start:end_w], v_arr[start:end_w], curr_soc,
                capacity_kwh=cap, eta=eff, wear=wear,
            )
            opt_g[start:end_a] = sol["g"][:ka]
            opt_c[start:end_a] = sol["c"][:ka]
            opt_d[start:end_a] = sol["d"][:ka]
            curr_soc = float(sol["e"][ka - 1] / cap)
        tp_price = float(np.mean(p_arr[v_arr])) * eff
        lp_purch = float(np.sum(opt_g[v_arr] * p_arr[v_arr]))
        lp_wear = float(np.sum(wear * (opt_c[v_arr] + opt_d[v_arr])))
        lp_adj_sav = nobatt - lp_purch - lp_wear + (curr_soc * cap - e_min) * tp_price - (init_e - e_min) * tp_price
        eq_cycles = float(np.sum(opt_c[v_arr] + opt_d[v_arr]) / (2.0 * cap))

        sim_m = simulate_closed_loop_with_hourly_savings(
            main_model.predict, X_test, tp, soc_idx, True, tp_price,
            capacity_kwh=cap, eta=eff, wear_cost=wear,
        )
        rows.append(
            {
                "scenario": sid,
                "setting": cname,
                "capacity_kwh": cap,
                "eff_one_way": eff,
                "wear_cost_yen_kwh": wear,
                "lp_oracle_adj_sav_yen": round(lp_adj_sav, 2),
                "lp_eq_cycles": round(eq_cycles, 1),
                "cw_lgbm_adj_sav_yen": sim_m["adj_net_savings_yen"],
                "cw_lgbm_capture_pct": round(100.0 * sim_m["adj_net_savings_yen"] / max(lp_adj_sav, 1.0), 2),
            }
        )
    return rows


def run_scenario_phase5(sid: str, price_type: str, frozen: dict[str, Any]) -> dict[str, Any]:
    print(f"\n================ PHASE 5 TEST: {sid} ================", flush=True)
    s_dir = SCEN_DIR / sid
    m_dir = MODELS_DIR / sid
    m_dir.mkdir(parents=True, exist_ok=True)

    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    w_tv_df = pd.read_csv(s_dir / "weights_trainval.csv", index_col="timestamp", parse_dates=True)
    test_reg_df = compute_test_regret_matrix(sid, lp)

    ready = lp["is_model_ready"] == 1
    tv_mask = ready & (lp.index <= pd.Timestamp(config.VAL_END))
    te_mask = ready & (lp.index >= pd.Timestamp(config.TEST_START)) & (lp.index <= pd.Timestamp(config.TEST_END))

    X_tv_full = feats.loc[tv_mask]
    y_tv = lp.loc[tv_mask, "action_id"].to_numpy(dtype=int)
    w_tv = w_tv_df.reindex(X_tv_full.index)["cost_weight"].to_numpy(dtype=float)

    X_te_full = feats.loc[te_mask]
    y_te = lp.loc[te_mask, "action_id"].to_numpy(dtype=int)
    test_reg_mat = test_reg_df.reindex(X_te_full.index)[["regret_charge_yen", "regret_hold_yen", "regret_discharge_yen"]].to_numpy(dtype=float)

    tp = lp.loc[config.TEST_START:config.TEST_END].copy()
    vm = (tp["is_valid_label"].to_numpy(dtype=int) == 1)
    l_v = tp["building_load_kw"].to_numpy(dtype=float)
    s_v = tp["scaled_solar_kw"].to_numpy(dtype=float)
    p_v = tp["price_yen_kwh"].to_numpy(dtype=float)
    g_o = np.where(vm, tp["opt_grid_kw"].to_numpy(dtype=float), 0.0)
    c_o = np.where(vm, tp["opt_charge_kw"].to_numpy(dtype=float), 0.0)
    d_o = np.where(vm, tp["opt_discharge_kw"].to_numpy(dtype=float), 0.0)
    term_price = float(np.mean(p_v[vm])) * config.BATTERY_EFF_ONE_WAY
    cap = config.BATTERY_CAPACITY_KWH
    e_min = config.BATTERY_SOC_MIN_FRAC * cap
    init_e = float(np.clip(tp["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    end_e_lp = float(tp["opt_soc_end_pct"].iloc[-1] / 100.0 * cap)
    lp_nobatt_h = np.where(vm, np.maximum(0.0, l_v - s_v) * p_v, 0.0)
    lp_purch_h = np.where(vm, g_o * p_v, 0.0)
    lp_wear_h = np.where(vm, config.BATTERY_WEAR_COST_YEN_KWH * (c_o + d_o), 0.0)
    lp_sav_h = lp_nobatt_h - lp_purch_h - lp_wear_h
    lp_init_val = (init_e - e_min) * term_price
    lp_term_val = (end_e_lp - e_min) * term_price
    lp_adj_sav = float(np.sum(lp_sav_h) + lp_term_val - lp_init_val)

    cols_with = list(feats.columns)
    cols_no = [c for c in cols_with if c != "soc_start_pct"]
    soc_idx = cols_with.index("soc_start_pct")
    sc_with = StandardScaler().fit(X_tv_full[cols_with].to_numpy(dtype=float))
    sc_no = StandardScaler().fit(X_tv_full[cols_no].to_numpy(dtype=float))

    specs = frozen["comparison_models"][f"selected_specs_{sid}"]

    rows: list[dict[str, Any]] = []
    pred_dict_cl: dict[str, np.ndarray] = {}
    sav_h_dict: dict[str, np.ndarray] = {}
    models_with_soc: dict[str, Any] = {}

    def record(key: str, name: str, soc_mode: str, variant: str, pred_opt: np.ndarray, sim_cl: dict[str, Any]) -> None:
        pred_cl = sim_cl["pred_ready"]
        cls_cl = compute_classification_metrics(y_te, pred_cl)
        ta_opt = tie_aware_acc(pred_opt, test_reg_mat)
        ta_cl = tie_aware_acc(pred_cl, test_reg_mat)
        pred_dict_cl[key] = pred_cl
        sav_h_dict[key] = sim_cl["hourly_net_sav"]
        rows.append(
            {
                "scenario": sid,
                "key": key,
                "model": name,
                "soc_mode": soc_mode,
                "selected_variant": variant,
                "cl_macro_f1": cls_cl["macro_f1"],
                "cl_accuracy": cls_cl["accuracy"],
                "cl_f1_charge": cls_cl["per_class"]["CHARGE"]["f1"],
                "cl_f1_hold": cls_cl["per_class"]["HOLD"]["f1"],
                "cl_f1_discharge": cls_cl["per_class"]["DISCHARGE"]["f1"],
                "opt_soc_ta_0.1": ta_opt["ta_0.1"],
                "opt_soc_ta_1.0": ta_opt["ta_1.0"],
                "opt_soc_ta_10.0": ta_opt["ta_10.0"],
                "cl_ta_0.1": ta_cl["ta_0.1"],
                "cl_ta_1.0": ta_cl["ta_1.0"],
                "cl_ta_10.0": ta_cl["ta_10.0"],
                "cl_purchase_cost_yen": sim_cl["purchase_cost_yen"],
                "cl_wear_cost_yen": sim_cl["wear_cost_yen"],
                "cl_terminal_soc_pct": sim_cl["terminal_soc_pct"],
                "cl_terminal_soc_value_yen": sim_cl["terminal_soc_value_yen"],
                "cl_adj_net_savings_yen": sim_cl["adj_net_savings_yen"],
                "cl_oracle_capture_pct": round(100.0 * sim_cl["adj_net_savings_yen"] / max(lp_adj_sav, 1.0), 2),
            }
        )
        print(f"  [{soc_mode:8s}] {name:28s} | F1={cls_cl['macro_f1']:.4f} | TA@1(opt/cl)={ta_opt['ta_1.0']:.4f}/{ta_cl['ta_1.0']:.4f} | Cap={rows[-1]['cl_oracle_capture_pct']:6.2f}% | AdjSav=¥{sim_cl['adj_net_savings_yen']:,.0f}", flush=True)

    # 1. Fair Domain Rule
    p_rule_opt = fair_rule_predict(X_te_full[cols_with], price_type)
    sim_rule = simulate_closed_loop_with_hourly_savings(
        lambda r: fair_rule_predict(pd.DataFrame(r, columns=cols_with), price_type),
        X_te_full[cols_with], tp, soc_idx, True, term_price,
    )
    record("rule__with_soc", "Fair Domain Rule", "with_soc", "fixed_baseline", p_rule_opt, sim_rule)

    # 2. Lookup (month, hour, hol)
    lu_df = X_tv_full[["month", "hour", "is_low_price_day"]].copy()
    lu_df["y"] = y_tv
    lookup = lu_df.groupby(["month", "hour", "is_low_price_day"])["y"].agg(lambda s: int(s.value_counts().idxmax())).to_dict()
    m_i, h_i, hol_i = cols_no.index("month"), cols_no.index("hour"), cols_no.index("is_low_price_day")
    lu_fn = lambda arr: np.array([lookup.get((int(r[m_i]), int(r[h_i]), int(r[hol_i])), 1) for r in arr], dtype=int)
    p_lu = lu_fn(X_te_full[cols_no].to_numpy(dtype=float))
    sim_lu = simulate_closed_loop_with_hourly_savings(lu_fn, X_te_full[cols_no], tp, None, False, term_price)
    record("lookup__no_soc", "Lookup (month, hour, hol)", "no_soc", "fixed_baseline", p_lu, sim_lu)

    # 3. Retrain every frozen ML spec on TRAIN + VAL
    for spec_key, sp in specs.items():
        mk, m_name, sm, var, params = sp["model_key"], sp["model"], sp["soc_mode"], sp["selected_variant"], sp["params"]
        has_soc = sm == "with_soc"
        use_cols = cols_with if has_soc else cols_no
        X_tv_np = X_tv_full[use_cols].to_numpy(dtype=float)
        X_te_df = X_te_full[use_cols]
        X_te_np = X_te_df.to_numpy(dtype=float)
        sc = (sc_with if has_soc else sc_no) if mk in ("knn", "lstm") else None
        s_i = soc_idx if has_soc else None

        if mk == "dt":
            m = DecisionTreeClassifier(**params, random_state=SEED).fit(X_tv_np, y_tv)
            p_opt = m.predict(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(m.predict, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "knn":
            m = KNeighborsClassifier(**params, n_jobs=1).fit(sc.transform(X_tv_np), y_tv)
            sm_, ss_ = sc.mean_, sc.scale_
            fn = lambda r, m=m, sm_=sm_, ss_=ss_: m.predict((r - sm_) / ss_)
            p_opt = fn(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(fn, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "rf":
            m = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(X_tv_np, y_tv)
            m.n_jobs = 1
            p_opt = m.predict(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(m.predict, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "xgb":
            m = XGBClassifier(**params, tree_method="hist", random_state=SEED, n_jobs=1, eval_metric="mlogloss").fit(X_tv_np, y_tv)
            p_opt = m.predict(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(m.predict, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "cat":
            m = CatBoostClassifier(**params, random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=1).fit(X_tv_np, y_tv)
            fn = lambda r, m=m: m.predict(r).ravel().astype(int)
            p_opt = fn(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(fn, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "lgbm_plain":
            m = LGBMClassifier(**params, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tv_np, y_tv)
            p_opt = m.predict(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(m.predict, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "lgbm_cw":
            m = LGBMClassifier(**params, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tv_np, y_tv, sample_weight=w_tv)
            p_opt = m.predict(X_te_np)
            sim = simulate_closed_loop_with_hourly_savings(m.predict, X_te_df, tp, s_i, has_soc, term_price)
        elif mk == "lstm":
            m, dev = fit_lstm(sc.transform(X_tv_np), y_tv, params, epochs=16, seed=SEED)
            p_opt, sim = lstm_closed_loop_test(m, dev, sc, X_tv_np, X_te_df, tp, s_i, has_soc, term_price)
        else:
            raise ValueError(mk)

        if has_soc and mk in ("lgbm_plain", "xgb", "cat", "rf", "lgbm_cw"):
            models_with_soc[mk] = m
            joblib.dump(m, m_dir / f"{mk}_with_soc.joblib")
        record(spec_key, m_name, sm, var, p_opt, sim)

    # 4. Soft-Vote Ensemble (4 selected trees)
    ens_members = [models_with_soc["lgbm_plain"], models_with_soc["xgb"], models_with_soc["cat"], models_with_soc["rf"]]
    ens_fn = lambda r: np.argmax(sum(m.predict_proba(r) for m in ens_members) / len(ens_members), axis=1)
    p_ens_opt = ens_fn(X_te_full[cols_with].to_numpy(dtype=float))
    sim_ens = simulate_closed_loop_with_hourly_savings(ens_fn, X_te_full[cols_with], tp, soc_idx, True, term_price)
    record("soft_vote__with_soc", "Soft-Vote Ensemble (4 trees)", "with_soc", "ensemble_of_selected", p_ens_opt, sim_ens)

    # Weekly block bootstrap 95% CIs + paired differences vs main model
    iso_full = tp.index.isocalendar()
    week_ids_full = (iso_full.year * 100 + iso_full.week).to_numpy()
    iso_ready = X_te_full.index.isocalendar()
    week_ids_ready = (iso_ready.year * 100 + iso_ready.week).to_numpy()

    abs_cis, paired = weekly_block_bootstrap(
        week_ids_full, week_ids_ready, y_te, pred_dict_cl, sav_h_dict, lp_sav_h,
        main_key="lgbm_cw__with_soc",
        compare_keys=["xgb__with_soc", "lgbm_plain__with_soc", "rule__with_soc", "soft_vote__with_soc", "lookup__no_soc"],
        n_boot=N_BOOT, seed=SEED,
    )

    for r in rows:
        ci = abs_cis[r["key"]]
        r["f1_ci95_lo"], r["f1_ci95_hi"] = ci["macro_f1_ci95"]
        r["sav_ci95_lo"], r["sav_ci95_hi"] = ci["sav_ci95_yen"]
        r["cap_ci95_lo"], r["cap_ci95_hi"] = ci["capture_ci95_pct"]

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / f"phase5_test_{sid}.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT_DIR / f"phase5_paired_diffs_{sid}.csv", index=False)

    # Spearman rank correlation: Macro F1 vs Adjusted Net Savings / Oracle Capture
    rho_all, p_all = spearmanr(df_res["cl_macro_f1"], df_res["cl_adj_net_savings_yen"])
    ws = df_res[df_res["soc_mode"] == "with_soc"]
    rho_ws, p_ws = spearmanr(ws["cl_macro_f1"], ws["cl_adj_net_savings_yen"])

    # Sensitivity analysis on battery size, efficiency, wear cost
    print(f"  Running sensitivity analysis (8 configs) for {sid}...", flush=True)
    sens = run_sensitivity(sid, models_with_soc["lgbm_cw"], X_te_full[cols_with], lp)
    pd.DataFrame(sens).to_csv(OUT_DIR / f"phase5_sensitivity_{sid}.csv", index=False)

    return {
        "scenario": sid,
        "test_period": f"{tp.index.min()} to {tp.index.max()}",
        "test_model_ready_rows": int(len(X_te_full)),
        "terminal_valuation_price_yen_kwh": round(term_price, 4),
        "lp_oracle_test": {
            "no_battery_cost_yen": round(float(np.sum(lp_nobatt_h)), 2),
            "purchase_cost_yen": round(float(np.sum(lp_purch_h)), 2),
            "wear_cost_yen": round(float(np.sum(lp_wear_h)), 2),
            "terminal_soc_pct": round(float(tp["opt_soc_end_pct"].iloc[-1]), 4),
            "terminal_soc_value_yen": round(lp_term_val, 2),
            "adj_net_savings_yen": round(lp_adj_sav, 2),
        },
        "spearman_f1_vs_savings_all": {"rho": round(float(rho_all), 4), "p_value": round(float(p_all), 5)},
        "spearman_f1_vs_savings_with_soc": {"rho": round(float(rho_ws), 4), "p_value": round(float(p_ws), 5)},
        "paired_differences": paired,
        "sensitivity": sens,
    }


def make_phase5_plots(df_tou: pd.DataFrame, df_spot: pd.DataFrame, s_tou: dict, s_spot: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=140)
    for ax, df_s, meta, title in [
        (axes[0], df_tou, s_tou, f"Fixed TOU (tou_1x) — Test\nSpearman ρ={meta['spearman_f1_vs_savings_all']['rho']:.3f} (p={meta['spearman_f1_vs_savings_all']['p_value']:.4f})" if False else f"Fixed TOU (tou_1x) — Test\nSpearman ρ={s_tou['spearman_f1_vs_savings_all']['rho']:.3f} (p={s_tou['spearman_f1_vs_savings_all']['p_value']:.4f})"),
        (axes[1], df_spot, s_spot, f"JEPX Spot (spot_1x, SIMULATED) — Test\nSpearman ρ={s_spot['spearman_f1_vs_savings_all']['rho']:.3f} (p={s_spot['spearman_f1_vs_savings_all']['p_value']:.4f})"),
    ]:
        for sm, mk, col in [("with_soc", "o", "#d62728"), ("no_soc", "s", "#1f77b4")]:
            sub = df_s[df_s["soc_mode"] == sm]
            ax.scatter(sub["cl_macro_f1"], sub["cl_oracle_capture_pct"], s=65, marker=mk, color=col, alpha=0.88, label=sm)
            for _, r in sub.iterrows():
                ax.annotate(r["model"], (r["cl_macro_f1"], r["cl_oracle_capture_pct"]), fontsize=6.0, xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("Closed-Loop Macro F1")
        ax.set_ylabel("Adjusted Oracle Capture (%)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.25)
    fig.suptitle("Phase 5 Final Test (Closed-Loop Mode b): Does Higher Macro F1 Mean Lower Cost?", y=1.01, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase5_f1_vs_cost.png", bbox_inches="tight")
    plt.close(fig)


def run_phase5() -> dict[str, Any]:
    verify_stage1_7_untouched()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((EXT_DIR / "reports" / "phase4" / "frozen_pretest_protocol.json").read_text(encoding="utf-8"))

    res_tou = run_scenario_phase5("tou_1x", "tou", frozen)
    res_spot = run_scenario_phase5("spot_1x", "spot", frozen)

    df_tou = pd.read_csv(OUT_DIR / "phase5_test_tou_1x.csv")
    df_spot = pd.read_csv(OUT_DIR / "phase5_test_spot_1x.csv")
    pd.concat([df_tou, df_spot], ignore_index=True).to_csv(OUT_DIR / "phase5_test_all.csv", index=False)
    make_phase5_plots(df_tou, df_spot, res_tou, res_spot)

    verify_stage1_7_untouched()
    summary = {
        "stage1_7_unchanged_verified": True,
        "frozen_protocol_used": "extension/reports/phase4/frozen_pretest_protocol.json",
        "prior_test_exposure_disclosure": frozen["prior_test_exposure_disclosure"],
        "n_bootstrap_weeks": N_BOOT,
        "tie_aware_note": (
            "Closed-loop tie-aware accuracy can penalize harmless timing shifts because the model's evolving SOC "
            "differs from the optimizer's SOC used to construct the regret matrix."
        ),
        "price_shift_note": (
            "On tou_1x, the FIT surcharge level shift in May 2016 (combined with low DISCHARGE sample weights) "
            "is a likely explanation for LightGBM's validation/test drop, not a proven causal claim."
        ),
        "tou_1x": res_tou,
        "spot_1x": res_spot,
    }
    (OUT_DIR / "phase5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_phase5()
    print("\nPHASE 5 FINAL TEST COMPLETE! (Stage 1–7 SHA-256 UNCHANGED)")
    for sid in ("tou_1x", "spot_1x"):
        print(f"\n=== PAIRED DIFFERENCES (MAIN CW-LGBM with_soc MINUS COMPARATOR) — {sid} ===")
        print(pd.read_csv(OUT_DIR / f"phase5_paired_diffs_{sid}.csv").to_string(index=False))
        print(f"\nSpearman F1 vs Savings ({sid}): all={s[sid]['spearman_f1_vs_savings_all']} | with_soc={s[sid]['spearman_f1_vs_savings_with_soc']}")
