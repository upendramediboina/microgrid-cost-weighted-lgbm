"""POST-HOC CHECKS (requested between Stage 7 and Stage 8).

Strictly read-only with respect to Stage 7 models & results!
Saves all outputs ONLY under `reports/posthoc/`.

Checks implemented (all evaluated on the exact Stage 7 test period
2017-05-01 to 2018-04-24 using realistic CLOSED-LOOP Mode (b) rollout):
  1. Depth-4 Decision Tree using ONLY ['hour', 'is_low_price_day', 'soc_start_pct']
  2. Lookup table: most common action per (hour, is_low_price_day)
  3. LightGBM WITHOUT 'soc_start_pct' (plain & cost-weighted)
  4. All Stage 5 baselines retrained on train+val with their validation-only settings:
     Majority Class, Simple Rule (Naive TOU), k-NN, Random Forest, XGBoost, CatBoost, LSTM
  + Read-only comparison with Stage 7's saved LightGBM (plain) & LightGBM (cost-weighted)
  + Explicit energy-balance audit of the cost simulator & exact Mode (a) reset-discard math
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src import config
from src.data_access import load_locked_test, load_train_val, sha256_file
from src.evaluation import (
    compute_classification_metrics,
    naive_tou_rule_predict,
    simulate_actions,
)
from src.stage5_models import BatteryLSTM, build_causal_sequences, set_all_seeds
from src.stage7_final_test import run_closed_loop_rollout

POSTHOC_DIR = config.REPORTS_DIR / "posthoc"


def _rollout_fast(
    predict_batch_or_row,
    X_test_ready: pd.DataFrame,
    test_eval_df: pd.DataFrame,
    has_soc_col: bool = True,
) -> dict[str, Any]:
    """Closed-loop rollout returning metrics, costs, and full traces.

    When has_soc_col=False (e.g., Lookup table, LightGBM w/o SOC), predictions don't
    depend on SOC so we predict all rows in one vectorized batch and simulate closed-loop!
    When has_soc_col=True, we step hour-by-hour feeding the model's OWN simulated SOC!
    """
    if not has_soc_col:
        pred_ready = np.asarray(predict_batch_or_row(X_test_ready), dtype=int)
        pred_series = pd.Series(1, index=test_eval_df.index, dtype=int)
        pred_series.loc[X_test_ready.index] = pred_ready
        sim = simulate_actions(test_eval_df, pred_series, closed_loop=True)
        sim["pred_ready"] = pred_ready
        sim["pred_full"] = pred_series
        return sim

    # Step-by-step closed-loop rollout with model's OWN SOC
    return run_closed_loop_rollout(predict_batch_or_row, X_test_ready, test_eval_df)


def _train_lstm_tv(
    X_tv_s: np.ndarray,
    y_tv: np.ndarray,
    X_test_s: np.ndarray,
    seq_len: int = 24,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = config.RANDOM_SEED,
) -> tuple[BatteryLSTM, torch.device]:
    """Train exact Stage 5 LSTM architecture on train+val (scaled with train+val scaler)."""
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_tr = build_causal_sequences(X_tv_s, seq_len=seq_len)
    ds_tr = TensorDataset(torch.from_numpy(seq_tr), torch.from_numpy(y_tv.astype(np.int64)))
    gen = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    model = BatteryLSTM(n_features=X_tv_s.shape[1], hidden_size=64, num_layers=2, dropout=0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model, device


def _lstm_closed_loop_rollout(
    model: BatteryLSTM,
    device: torch.device,
    scaler: StandardScaler,
    X_tv_raw: pd.DataFrame,
    X_test_ready: pd.DataFrame,
    test_eval_df: pd.DataFrame,
    seq_len: int = 24,
) -> dict[str, Any]:
    """Step-by-step causal closed-loop rollout for LSTM using its OWN evolving SOC."""
    cap = config.BATTERY_CAPACITY_KWH
    p_max = config.BATTERY_MAX_POWER_KW
    e_min = config.BATTERY_SOC_MIN_FRAC * cap
    e_max = config.BATTERY_SOC_MAX_FRAC * cap
    eta = config.BATTERY_EFF_ONE_WAY
    wear = config.BATTERY_WEAR_COST_YEN_KWH

    col_list = list(X_test_ready.columns)
    soc_idx = col_list.index("soc_start_pct")
    sc_mean = scaler.mean_
    sc_scale = scaler.scale_

    # Seed rolling 24h raw buffer with last 23 rows of train+val
    buf_raw = list(X_tv_raw.iloc[-(seq_len - 1) :].to_numpy(dtype=float))
    ready_set = set(X_test_ready.index)
    X_arr = X_test_ready.to_numpy(dtype=float)
    ts_to_row = {ts: i for i, ts in enumerate(X_test_ready.index)}

    load = test_eval_df["building_load_kw"].to_numpy(dtype=float)
    solar = test_eval_df["solar_kw"].to_numpy(dtype=float)
    tariff = test_eval_df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid = (test_eval_df["is_valid_label"].to_numpy(dtype=int) == 1)

    curr_e = float(np.clip(test_eval_df["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    n = len(test_eval_df)
    preds_full = np.ones(n, dtype=int)
    c_arr, d_arr, g_arr, e_start, e_end = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)

    with torch.no_grad():
        for t, ts in enumerate(test_eval_df.index):
            e_start[t] = curr_e
            if not valid[t]:
                e_end[t] = curr_e
                preds_full[t] = -1
                continue
            if ts in ready_set:
                row_vec = X_arr[ts_to_row[ts]].copy()
                row_vec[soc_idx] = curr_e / cap * 100.0
                buf_raw.append(row_vec)
                win_raw = np.array(buf_raw[-seq_len:], dtype=float)
                win_s = ((win_raw - sc_mean) / sc_scale).astype(np.float32)
                inp = torch.from_numpy(win_s[None, :, :]).to(device)
                act = int(torch.argmax(model(inp), dim=-1).item())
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
            next_e = float(np.clip(curr_e + eta * c_t - d_t / eta, e_min, e_max))
            g_t = max(0.0, load[t] - solar[t] + c_t - d_t)
            c_arr[t], d_arr[t], g_arr[t], e_end[t] = c_t, d_t, g_t, next_e
            curr_e = next_e

    purchase = float(np.sum(g_arr[valid] * tariff[valid]))
    wear_tot = float(np.sum(wear * (c_arr[valid] + d_arr[valid])))
    no_batt = float(np.sum(np.maximum(0.0, load[valid] - solar[valid]) * tariff[valid]))
    ps = pd.Series(preds_full, index=test_eval_df.index, dtype=int)
    return {
        "pred_ready": ps.reindex(X_test_ready.index).to_numpy(dtype=int),
        "purchase_cost_yen": round(purchase, 2),
        "wear_cost_yen": round(wear_tot, 2),
        "net_savings_after_wear_yen": round(no_batt - purchase - wear_tot, 2),
        "min_soc_pct": round(float(min(e_start.min(), e_end.min()) / cap * 100.0), 4),
        "max_soc_pct": round(float(max(e_start.max(), e_end.max()) / cap * 100.0), 4),
        "charge_kw_trace": c_arr,
        "discharge_kw_trace": d_arr,
        "grid_kw_trace": g_arr,
        "soc_start_pct_trace": e_start / cap * 100.0,
        "soc_end_pct_trace": e_end / cap * 100.0,
    }


def audit_simulator_energy_balance_and_mode_a_discard(
    test_eval_df: pd.DataFrame,
    X_test: pd.DataFrame,
    stage7_cw_model,
) -> dict[str, Any]:
    """Verify exact energy balance in simulator AND quantify Mode (a) reset energy discard."""
    cap = config.BATTERY_CAPACITY_KWH
    eta = config.BATTERY_EFF_ONE_WAY
    valid = (test_eval_df["is_valid_label"].to_numpy(dtype=int) == 1)
    load = test_eval_df["building_load_kw"].to_numpy(dtype=float)
    solar = test_eval_df["solar_kw"].to_numpy(dtype=float)
    tariff = test_eval_df["tariff_yen_kwh"].to_numpy(dtype=float)

    # Mode (a) using Stage 7 saved CW-LightGBM (read-only)
    pred_a = stage7_cw_model.predict(X_test)
    ps_a = pd.Series(1, index=test_eval_df.index, dtype=int)
    ps_a.loc[X_test.index] = pred_a
    sim_a = simulate_actions(test_eval_df, ps_a, closed_loop=False)
    sim_b = simulate_actions(test_eval_df, ps_a, closed_loop=True)  # fixed preds, closed-loop energy

    def check_bal(sim: dict[str, Any]) -> dict[str, float]:
        c = sim["charge_kw_trace"]
        d = sim["discharge_kw_trace"]
        g = sim["grid_kw_trace"]
        es = sim["soc_start_pct_trace"] / 100.0 * cap
        ee = sim["soc_end_pct_trace"] / 100.0 * cap
        ac_res = np.abs((g[valid] + solar[valid] + d[valid]) - (load[valid] + c[valid]))
        soc_res = np.abs(ee[valid] - (es[valid] + eta * c[valid] - d[valid] / eta))
        # Hour-to-hour SOC continuity (ee[t-1] - es[t])
        jump_kwh = es[1:] - ee[:-1]
        # Energy discarded = negative jump (reset threw away stored energy)
        discarded_kwh = float(np.sum(np.maximum(0.0, -jump_kwh)))
        injected_kwh = float(np.sum(np.maximum(0.0, jump_kwh)))
        # Exact tariff-weighted cost of thrown-away energy (approximate using tariff at t-1 / eta)
        n_jump_hours = int(np.sum(np.abs(jump_kwh) > 1e-4))
        return {
            "max_ac_power_balance_residual_kw": float(f"{ac_res.max():.3e}"),
            "max_soc_dynamics_residual_kwh": float(f"{soc_res.max():.3e}"),
            "max_soc_continuity_jump_kwh": float(f"{np.abs(jump_kwh).max():.3e}"),
            "n_hours_with_soc_reset_jump": n_jump_hours,
            "energy_discarded_by_reset_kwh": round(discarded_kwh, 2),
            "energy_injected_by_reset_kwh": round(injected_kwh, 2),
            "purchase_cost_yen": sim["purchase_cost_yen"],
            "wear_cost_yen": sim["wear_cost_yen"],
            "net_savings_after_wear_yen": sim["net_savings_after_wear_yen"],
        }

    # Detailed partial-hour breakdown in Mode (a)
    opt_batt = test_eval_df["opt_battery_kw"].fillna(0.0).to_numpy(dtype=float)
    sim_a_batt = sim_a["battery_kw_trace"]
    diff_mask = valid & (np.abs(opt_batt - sim_a_batt) > 1.0)
    delta_purchase_by_hour = (sim_a["grid_kw_trace"] - test_eval_df["opt_grid_kw"].fillna(0.0).to_numpy()) * tariff
    n_partial_charge_overcharge = int(np.sum(diff_mask & (opt_batt < -1.0) & (sim_a_batt < opt_batt - 1.0)))
    overcharge_cost_yen = float(np.sum(delta_purchase_by_hour[diff_mask & (opt_batt < -1.0) & (sim_a_batt < opt_batt - 1.0)]))

    # Sample day showing the exact 05:00/06:00/07:00 mechanic
    sample_day = test_eval_df.loc["2017-05-08 04:00":"2017-05-08 09:00", ["action", "opt_soc_start_pct", "opt_soc_end_pct", "opt_battery_kw", "tariff_yen_kwh"]].copy()
    idx_pos = test_eval_df.index.get_indexer(sample_day.index)
    sample_day["mode_a_sim_start_soc"] = sim_a["soc_start_pct_trace"][idx_pos].round(2)
    sample_day["mode_a_sim_end_soc"] = sim_a["soc_end_pct_trace"][idx_pos].round(2)
    sample_day["mode_a_sim_batt_kw"] = sim_a["battery_kw_trace"][idx_pos].round(2)
    sample_day["mode_a_extra_cost_yen"] = delta_purchase_by_hour[idx_pos].round(2)

    return {
        "mode_b_closed_loop_energy_audit": check_bal(sim_b),
        "mode_a_opt_soc_reset_energy_audit": check_bal(sim_a),
        "partial_hour_overcharge_count": n_partial_charge_overcharge,
        "partial_hour_overcharge_extra_cost_yen": round(overcharge_cost_yen, 2),
        "total_mode_a_vs_lp_purchase_diff_yen": round(
            sim_a["purchase_cost_yen"] - float(test_eval_df.loc[valid, "opt_purchase_cost_yen"].sum()), 2
        ),
        "sample_day_2017_05_08": sample_day.reset_index().to_dict(orient="records"),
    }


def run_posthoc() -> dict[str, Any]:
    POSTHOC_DIR.mkdir(parents=True, exist_ok=True)
    set_all_seeds(config.RANDOM_SEED)

    # Snapshot Stage 7 file hashes BEFORE to prove zero Stage 7 files are touched
    stage7_files = [
        config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib",
        config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib",
        config.STAGE7_RESULTS_JSON,
        config.STAGE7_RESULTS_CSV,
    ]
    hashes_before = {p.name: sha256_file(p) for p in stage7_files}

    # Load exact same splits as Stage 7
    tv = load_train_val(scaled=False)
    X_tv = pd.concat([tv["X_train"], tv["X_val"]], axis=0).sort_index()
    y_tv = pd.concat([tv["y_train"], tv["y_val"]], axis=0).sort_index().to_numpy(dtype=int)

    w_tv_df = pd.read_csv(config.STAGE7_TRAINVAL_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)
    w_tv = w_tv_df.reindex(X_tv.index)["cost_weight"].to_numpy(dtype=float)

    X_test, y_test_s = load_locked_test(scaled=False, allow_locked=True, reason="Post-hoc read-only checks")
    y_test = y_test_s.to_numpy(dtype=int)

    lp_full = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
    test_eval_df = lp_full.loc[config.TEST_START:config.TEST_END].copy()
    test_valid = test_eval_df["is_valid_label"] == 1
    lp_nobatt = float(test_eval_df.loc[test_valid, "no_batt_cost_yen"].sum())
    lp_hist = float((test_eval_df.loc[test_valid, "grid_purchase_kw"] * test_eval_df.loc[test_valid, "tariff_yen_kwh"]).sum())
    lp_purchase = float(test_eval_df.loc[test_valid, "opt_purchase_cost_yen"].sum())
    lp_wear = float(test_eval_df.loc[test_valid, "opt_wear_cost_yen"].sum())
    lp_net_sav = lp_nobatt - lp_purchase - lp_wear

    # Fit StandardScaler strictly on TRAIN+VAL (for k-NN and LSTM)
    scaler_tv = StandardScaler()
    X_tv_s = scaler_tv.fit_transform(X_tv)
    X_test_s = scaler_tv.transform(X_test)

    # Load frozen Stage 6 hyperparams & read-only Stage 7 models
    frozen = json.loads(config.STAGE6_FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
    lgbm_params = dict(frozen["lgbm_params"])
    s7_plain = joblib.load(config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib")
    s7_cw = joblib.load(config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib")
    s7_res = json.loads(config.STAGE7_RESULTS_JSON.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []

    def add_row(label: str, source: str, sim_b: dict[str, Any], pred_ready: np.ndarray, notes: str = "") -> None:
        cls = compute_classification_metrics(y_test, pred_ready)
        rows.append(
            {
                "model": label,
                "status": source,
                "closed_loop_accuracy": cls["accuracy"],
                "closed_loop_macro_f1": cls["macro_f1"],
                "f1_charge": cls["per_class"]["CHARGE"]["f1"],
                "f1_hold": cls["per_class"]["HOLD"]["f1"],
                "f1_discharge": cls["per_class"]["DISCHARGE"]["f1"],
                "purchase_cost_yen": sim_b["purchase_cost_yen"],
                "wear_cost_yen": sim_b["wear_cost_yen"],
                "net_savings_after_wear_yen": sim_b["net_savings_after_wear_yen"],
                "oracle_capture_pct": round(100.0 * sim_b["net_savings_after_wear_yen"] / max(lp_net_sav, 1.0), 2),
                "notes": notes,
            }
        )

    # --- Reference: Stage 7 saved models (read-only) ---
    for m_name, m_obj in [("LightGBM (plain) [Stage 7]", s7_plain), ("LightGBM (cost-weighted) [Stage 7]", s7_cw)]:
        s7_key = "LightGBM (plain)" if "plain" in m_name else "LightGBM (cost-weighted)"
        s7_entry = next(r for r in s7_res["models"] if r["model"] == s7_key)["mode_b_closed_loop"]
        rows.append(
            {
                "model": m_name,
                "status": "STAGE 7 (read-only)",
                "closed_loop_accuracy": s7_entry["accuracy"],
                "closed_loop_macro_f1": s7_entry["macro_f1"],
                "f1_charge": s7_entry["per_class"]["CHARGE"]["f1"],
                "f1_hold": s7_entry["per_class"]["HOLD"]["f1"],
                "f1_discharge": s7_entry["per_class"]["DISCHARGE"]["f1"],
                "purchase_cost_yen": s7_entry["purchase_cost_yen"],
                "wear_cost_yen": s7_entry["wear_cost_yen"],
                "net_savings_after_wear_yen": s7_entry["net_savings_after_wear_yen"],
                "oracle_capture_pct": s7_entry["savings_capture_pct"],
                "notes": "Unchanged Stage 7 one-shot result",
            }
        )

    # --- CHECK 1: Depth-4 Decision Tree (hour, is_low_price_day, soc_start_pct) ---
    print("[1/5] Depth-4 Decision Tree...", flush=True)
    dt_cols = ["hour", "is_low_price_day", "soc_start_pct"]
    m_dt = DecisionTreeClassifier(max_depth=4, random_state=config.RANDOM_SEED)
    m_dt.fit(X_tv[dt_cols].to_numpy(dtype=float), y_tv)
    tree_text = export_text(m_dt, feature_names=dt_cols)
    (POSTHOC_DIR / "depth4_tree_rules.txt").write_text(tree_text, encoding="utf-8")
    # Fast numpy rollout for tree (uses only [hour, is_low_price_day, soc_start_pct])
    h_idx, hol_idx, soc_i = list(X_test.columns).index("hour"), list(X_test.columns).index("is_low_price_day"), list(X_test.columns).index("soc_start_pct")
    sim_dt = _rollout_fast(lambda df_in: m_dt.predict(df_in[dt_cols].to_numpy(dtype=float)), X_test, test_eval_df, has_soc_col=True)
    add_row(
        "Decision Tree (depth=4, 3 feats)",
        "POST-HOC",
        sim_dt,
        sim_dt["pred_ready"],
        "Only ['hour', 'is_low_price_day', 'soc_start_pct']",
    )
    print("[2/5] Lookup table & LightGBM no-SOC...", flush=True)

    # --- CHECK 2: Lookup table (most common action per hour & holiday flag) ---
    lu_df = X_tv[["hour", "is_low_price_day"]].copy()
    lu_df["y"] = y_tv
    lookup = lu_df.groupby(["hour", "is_low_price_day"])["y"].agg(lambda s: int(s.value_counts().idxmax())).to_dict()

    def predict_lookup(df_in: pd.DataFrame) -> np.ndarray:
        return np.array(
            [lookup.get((int(h), int(hol)), 1) for h, hol in zip(df_in["hour"], df_in["is_low_price_day"])],
            dtype=int,
        )

    sim_lu = _rollout_fast(predict_lookup, X_test, test_eval_df, has_soc_col=False)
    # Save lookup table CSV for transparency
    pd.DataFrame(
        [{"hour": k[0], "is_low_price_day": k[1], "action_id": v, "action": config.ID_TO_ACTION[v]} for k, v in sorted(lookup.items())]
    ).to_csv(POSTHOC_DIR / "lookup_table.csv", index=False)
    add_row(
        "Lookup Table (hour, holiday)",
        "POST-HOC",
        sim_lu,
        sim_lu["pred_ready"],
        "Most common train+val action per (hour, is_low_price_day)",
    )

    # --- CHECK 3: LightGBM WITHOUT SOC (plain & cost-weighted) ---
    no_soc_cols = [c for c in X_tv.columns if c != "soc_start_pct"]
    m_lgb_ns_p = LGBMClassifier(**lgbm_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
    m_lgb_ns_p.fit(X_tv[no_soc_cols], y_tv)
    sim_nsp = _rollout_fast(lambda df_in: m_lgb_ns_p.predict(df_in[no_soc_cols]), X_test, test_eval_df, has_soc_col=False)
    add_row("LightGBM plain (no SOC)", "POST-HOC", sim_nsp, sim_nsp["pred_ready"], "36 features (soc_start_pct removed)")

    m_lgb_ns_cw = LGBMClassifier(**lgbm_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
    m_lgb_ns_cw.fit(X_tv[no_soc_cols], y_tv, sample_weight=w_tv)
    sim_nscw = _rollout_fast(lambda df_in: m_lgb_ns_cw.predict(df_in[no_soc_cols]), X_test, test_eval_df, has_soc_col=False)
    add_row("LightGBM CW (no SOC)", "POST-HOC", sim_nscw, sim_nscw["pred_ready"], "36 features (soc_start_pct removed), cost-weighted")

    # --- CHECK 4: All Stage 5 baselines retrained on train+val (exact Stage 5 settings) ---
    # Majority Class
    m_maj = DummyClassifier(strategy="most_frequent").fit(X_tv, y_tv)
    sim_maj = _rollout_fast(m_maj.predict, X_test, test_eval_df, has_soc_col=False)
    add_row("Majority Class", "POST-HOC (Stage 5 spec)", sim_maj, sim_maj["pred_ready"], "Built in Stage 5; always HOLD")

    # Simple Rule (Naive TOU)
    sim_rule = _rollout_fast(naive_tou_rule_predict, X_test, test_eval_df, has_soc_col=True)
    add_row("Simple Rule (Naive TOU)", "POST-HOC (Stage 5 spec)", sim_rule, sim_rule["pred_ready"], "Built in Stage 5; charges early night")

    # Also wrap fast numpy single-row rollout (avoids sklearn DataFrame + n_jobs=-1 overhead!)
    def fast_numpy_rollout(predict_np_fn) -> dict[str, Any]:
        cap = config.BATTERY_CAPACITY_KWH
        p_max = config.BATTERY_MAX_POWER_KW
        e_min = config.BATTERY_SOC_MIN_FRAC * cap
        e_max = config.BATTERY_SOC_MAX_FRAC * cap
        eta = config.BATTERY_EFF_ONE_WAY
        wear = config.BATTERY_WEAR_COST_YEN_KWH
        col_list = list(X_test.columns)
        soc_idx = col_list.index("soc_start_pct")
        ready_set = set(X_test.index)
        X_arr = X_test.to_numpy(dtype=float)
        ts_to_row = {ts: i for i, ts in enumerate(X_test.index)}
        load = test_eval_df["building_load_kw"].to_numpy(dtype=float)
        solar = test_eval_df["solar_kw"].to_numpy(dtype=float)
        tariff = test_eval_df["tariff_yen_kwh"].to_numpy(dtype=float)
        valid = (test_eval_df["is_valid_label"].to_numpy(dtype=int) == 1)
        curr_e = float(np.clip(test_eval_df["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
        n = len(test_eval_df)
        preds_full = np.ones(n, dtype=int)
        c_arr, d_arr, g_arr, e_start, e_end = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for t, ts in enumerate(test_eval_df.index):
            e_start[t] = curr_e
            if not valid[t]:
                e_end[t] = curr_e
                preds_full[t] = -1
                continue
            if ts in ready_set:
                row_vec = X_arr[ts_to_row[ts]].copy()
                row_vec[soc_idx] = curr_e / cap * 100.0
                act = int(predict_np_fn(row_vec[None, :]))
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
            next_e = float(np.clip(curr_e + eta * c_t - d_t / eta, e_min, e_max))
            g_t = max(0.0, load[t] - solar[t] + c_t - d_t)
            c_arr[t], d_arr[t], g_arr[t], e_end[t] = c_t, d_t, g_t, next_e
            curr_e = next_e
        purchase = float(np.sum(g_arr[valid] * tariff[valid]))
        wear_tot = float(np.sum(wear * (c_arr[valid] + d_arr[valid])))
        no_batt = float(np.sum(np.maximum(0.0, load[valid] - solar[valid]) * tariff[valid]))
        ps = pd.Series(preds_full, index=test_eval_df.index, dtype=int)
        return {
            "pred_ready": ps.reindex(X_test.index).to_numpy(dtype=int),
            "purchase_cost_yen": round(purchase, 2),
            "wear_cost_yen": round(wear_tot, 2),
            "net_savings_after_wear_yen": round(no_batt - purchase - wear_tot, 2),
        }

    # k-NN (k=11, distance weights, scaled)
    print("[3/5] k-NN, RF, XGBoost, CatBoost...", flush=True)
    m_knn = KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=1).fit(X_tv_s, y_tv)
    sc_mean, sc_scale = scaler_tv.mean_, scaler_tv.scale_
    sim_knn = fast_numpy_rollout(lambda r: m_knn.predict((r - sc_mean) / sc_scale)[0])
    add_row("k-NN (k=11, scaled)", "POST-HOC (Stage 5 spec)", sim_knn, sim_knn["pred_ready"], "Built in Stage 5; train+val scaler")

    # Random Forest (300 trees)
    m_rf = RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_SEED, n_jobs=-1).fit(X_tv.to_numpy(dtype=float), y_tv)
    m_rf.n_jobs = 1  # avoid thread-pool spawn per single-row inference
    sim_rf = fast_numpy_rollout(lambda r: m_rf.predict(r)[0])
    add_row("Random Forest (300 trees)", "POST-HOC (Stage 5 spec)", sim_rf, sim_rf["pred_ready"], "Built in Stage 5")

    # XGBoost
    m_xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        random_state=config.RANDOM_SEED, n_jobs=1, eval_metric="mlogloss",
    ).fit(X_tv.to_numpy(dtype=float), y_tv)
    sim_xgb = fast_numpy_rollout(lambda r: m_xgb.predict(r)[0])
    add_row("XGBoost", "POST-HOC (Stage 5 spec)", sim_xgb, sim_xgb["pred_ready"], "Built in Stage 5")

    # CatBoost
    m_cat = CatBoostClassifier(
        iterations=300, depth=6, learning_rate=0.05,
        random_seed=config.RANDOM_SEED, verbose=False, allow_writing_files=False,
    ).fit(X_tv.to_numpy(dtype=float), y_tv)
    sim_cat = fast_numpy_rollout(lambda r: int(m_cat.predict(r).ravel()[0]))
    add_row("CatBoost", "POST-HOC (Stage 5 spec)", sim_cat, sim_cat["pred_ready"], "Built in Stage 5")

    # LSTM (24h causal seq, 2-layer 64-unit, 18 epochs, scaled)
    print("[4/5] LSTM training & closed-loop rollout...", flush=True)
    m_lstm, dev = _train_lstm_tv(X_tv_s, y_tv, X_test_s)
    sim_lstm = _lstm_closed_loop_rollout(m_lstm, dev, scaler_tv, X_tv, X_test, test_eval_df)
    add_row("LSTM (24h seq, scaled)", "POST-HOC (Stage 5 spec)", sim_lstm, sim_lstm["pred_ready"], "Built in Stage 5; train+val scaler")
    print("[5/5] Energy balance & Mode (a) audit...", flush=True)

    # Energy balance audit & Mode (a) discard explanation
    eb_audit = audit_simulator_energy_balance_and_mode_a_discard(test_eval_df, X_test, s7_cw)

    # Verify Stage 7 files are 100% UNCHANGED
    hashes_after = {p.name: sha256_file(p) for p in stage7_files}
    assert hashes_before == hashes_after, "STAGE 7 FILE WAS MODIFIED!"

    table_df = pd.DataFrame(rows)
    table_df.to_csv(POSTHOC_DIR / "posthoc_closed_loop_table.csv", index=False)

    summary = {
        "warning": "ALL NEW EVALUATIONS BELOW ARE POST-HOC. Stage 7 models & results are completely unchanged (SHA-256 verified).",
        "stage7_files_unchanged_verified": True,
        "test_period": f"{test_eval_df.index.min()} to {test_eval_df.index.max()}",
        "test_model_ready_hours": int(len(X_test)),
        "baselines_cost_test": {
            "no_battery_purchase_cost_yen": round(lp_nobatt, 2),
            "historical_actual_purchase_cost_yen": round(lp_hist, 2),
            "lp_oracle_purchase_cost_yen": round(lp_purchase, 2),
            "lp_oracle_wear_cost_yen": round(lp_wear, 2),
            "lp_oracle_net_savings_after_wear_yen": round(lp_net_sav, 2),
        },
        "models_already_built_in_stage5": [
            "Majority Class", "Simple Rule (Naive TOU)", "k-NN (k=11, scaled)",
            "Random Forest", "XGBoost", "CatBoost", "LSTM (24h seq, scaled)",
        ],
        "energy_balance_and_mode_a_audit": eb_audit,
        "depth4_tree_rules": tree_text,
        "posthoc_results": rows,
    }
    (POSTHOC_DIR / "posthoc_results.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_posthoc()
    print("POST-HOC CHECKS COMPLETE! (Stage 7 SHA-256 verified UNCHANGED)")
    df_t = pd.read_csv(POSTHOC_DIR / "posthoc_closed_loop_table.csv")
    print("\n=== POST-HOC CLOSED-LOOP (MODE b) COMPARISON TABLE ===")
    print(df_t[["model", "status", "closed_loop_accuracy", "closed_loop_macro_f1", "purchase_cost_yen", "wear_cost_yen", "net_savings_after_wear_yen", "oracle_capture_pct"]].to_string(index=False))
    print("\n=== DEPTH-4 TREE RULES ===")
    print(res["depth4_tree_rules"])
    print("=== ENERGY BALANCE & MODE (a) DISCARD AUDIT ===")
    eb = res["energy_balance_and_mode_a_audit"]
    print("Mode (b) closed-loop audit:", json.dumps(eb["mode_b_closed_loop_energy_audit"], indent=2))
    print("Mode (a) reset-SOC audit:  ", json.dumps(eb["mode_a_opt_soc_reset_energy_audit"], indent=2))
    print("Partial-hour overcharges:  ", eb["partial_hour_overcharge_count"], "hours | extra cost: ¥", eb["partial_hour_overcharge_extra_cost_yen"])
    print("Total Mode (a) vs LP purchase diff: ¥", eb["total_mode_a_vs_lp_purchase_diff_yen"])
    print("\nSample day (2017-05-08 04:00–09:00):")
    print(pd.DataFrame(eb["sample_day_2017_05_08"]).to_string(index=False))
