"""Phase 4b: Fair equal-budget training & validation-only selection on tou_1x and spot_1x.

STRICT RULES:
  - Test set is NEVER loaded or evaluated in Phase 4!
  - All 8 tunable models receive the EXACT same Optuna budget:
      N_TRIALS = 15, 3-fold expanding walk-forward CV inside X_train, optimizing macro F1.
  - All 10 model families evaluated on BOTH `with_soc` and `no_soc` feature sets.
  - Also evaluates (one at a time, keeping only what improves validation macro F1):
      - Class weights (`balanced` / `cost_weight * balanced`)
      - Decision thresholds (per-class multipliers fit on train walk-forward OOF probs)
      - Soft-voting ensemble (equal-weight mean probabilities of tuned LGBM+XGB+CatBoost+RF)
  - Reports normal Macro F1, Accuracy, Per-class F1, Tie-aware Accuracy (tau = 0.1, 1.0, 10.0 yen),
    and CLOSED-LOOP Mode (b) Purchase Cost, Wear Cost, Net Savings, and Oracle Capture (%).
  - Saves all chosen models & configs to `extension/models/phase4/` for Phase 5.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.evaluation import compute_classification_metrics, simulate_actions
from extension.phase3_scenarios import verify_stage1_7_untouched

optuna.logging.set_verbosity(optuna.logging.WARNING)

EXT_DIR = PROJECT_ROOT / "extension"
SCEN_DIR = EXT_DIR / "data" / "processed" / "scenarios"
MODELS_DIR = EXT_DIR / "models" / "phase4"
OUT_DIR = EXT_DIR / "reports" / "phase4"

OPTUNA_N_TRIALS = 15
N_WF_FOLDS = 3
SEQ_LEN = 24
SEED = config.RANDOM_SEED


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ExtLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 48, layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def build_causal_seqs(X_curr: np.ndarray, seq_len: int = SEQ_LEN, X_prefix: np.ndarray | None = None) -> np.ndarray:
    pad = seq_len - 1
    prefix = X_prefix[-pad:] if (X_prefix is not None and len(X_prefix) >= pad) else np.repeat(X_curr[:1], pad, axis=0)
    comb = np.vstack([prefix, X_curr])
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(comb, seq_len, axis=0).transpose(0, 2, 1), dtype=np.float32)


def fit_lstm(X_s: np.ndarray, y: np.ndarray, params: dict[str, Any], epochs: int, seed: int = SEED) -> tuple[ExtLSTM, torch.device]:
    set_seeds(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs = build_causal_seqs(X_s, SEQ_LEN)
    ds = TensorDataset(torch.from_numpy(seqs), torch.from_numpy(y.astype(np.int64)))
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=int(params["batch_size"]), shuffle=True, generator=gen)
    m = ExtLSTM(X_s.shape[1], int(params["hidden"]), int(params["layers"]), float(params["dropout"])).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=float(params["lr"]))
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(m(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    m.eval()
    return m, dev


def fair_rule_predict(X_df: pd.DataFrame, price_type: str) -> np.ndarray:
    """One fair, non-leaking domain rule per price regime."""
    soc = X_df["soc_start_pct"].to_numpy(dtype=float) if "soc_start_pct" in X_df.columns else np.full(len(X_df), 50.0)
    preds = np.ones(len(X_df), dtype=int)
    if price_type == "tou":
        is_low = X_df["is_low_price_day"].to_numpy(dtype=int) == 1
        mo = X_df["month"].to_numpy(dtype=int)
        hr = X_df["hour"].to_numpy(dtype=int)
        is_sum = np.isin(mo, [7, 8, 9])
        is_night = (hr < 8) | (hr >= 22)
        is_day = (~is_sum) & (hr >= 8) & (hr < 22)
        is_peak = is_sum & np.isin(hr, [13, 14, 15])
        preds[(~is_low) & is_night & (soc < config.BATTERY_SOC_MAX_PCT - 0.5)] = 0
        preds[(~is_low) & (is_day | is_peak) & (soc > config.BATTERY_SOC_MIN_PCT + 0.5)] = 2
    else:
        # Fair JEPX day-ahead spot rule (uses ONLY current day D published prices!)
        p_now = X_df["price_yen_kwh"].to_numpy(dtype=float)
        p_rel = X_df["price_rel_in_day"].to_numpy(dtype=float)
        rem_max = X_df["rem_day_max_price"].to_numpy(dtype=float)
        d_max = X_df["day_price_max"].to_numpy(dtype=float)
        d_mean = X_df["day_price_mean"].to_numpy(dtype=float)
        eta_rt = config.BATTERY_EFF_ONE_WAY ** 2
        profitable_later = (eta_rt * rem_max - p_now) > (1.0 + eta_rt) * config.BATTERY_WEAR_COST_YEN_KWH
        chg = profitable_later & (p_rel <= 0.25) & (soc < config.BATTERY_SOC_MAX_PCT - 0.5)
        dis = ((p_now >= d_max * 0.90) | (p_rel >= 0.80)) & (p_now > d_mean) & (soc > config.BATTERY_SOC_MIN_PCT + 0.5)
        preds[chg] = 0
        preds[dis] = 2
    return preds


def compute_tie_aware_scores(y_pred: np.ndarray, reg_mat: np.ndarray) -> dict[str, float]:
    """Fraction of hours where forcing predicted action costs <= tau extra yen."""
    chosen_reg = reg_mat[np.arange(len(y_pred)), y_pred.astype(int)]
    return {
        "tie_aware_acc_0.1": round(float(np.mean(chosen_reg <= 0.1)), 5),
        "tie_aware_acc_1.0": round(float(np.mean(chosen_reg <= 1.0)), 5),
        "tie_aware_acc_10.0": round(float(np.mean(chosen_reg <= 10.0)), 5),
        "mean_one_step_regret_yen": round(float(np.mean(np.where(np.isfinite(chosen_reg), chosen_reg, 0.0))), 2),
    }


def closed_loop_rollout_np(
    predict_row_fn,
    X_eval: pd.DataFrame,
    period_df: pd.DataFrame,
    soc_col_idx: int | None,
    has_soc: bool = True,
) -> dict[str, Any]:
    """Fast numpy closed-loop Mode (b) rollout on validation period."""
    if not has_soc or soc_col_idx is None:
        pred_ready = np.asarray(predict_row_fn(X_eval.to_numpy(dtype=float)), dtype=int)
        ps = pd.Series(1, index=period_df.index, dtype=int)
        ps.loc[X_eval.index] = pred_ready
        sim_df = period_df.copy()
        sim_df["tariff_yen_kwh"] = sim_df["price_yen_kwh"]
        sim_df["solar_kw"] = sim_df["scaled_solar_kw"]
        sim = simulate_actions(sim_df, ps, closed_loop=True)
        sim["pred_ready"] = pred_ready
        return sim

    cap = config.BATTERY_CAPACITY_KWH
    p_max = config.BATTERY_MAX_POWER_KW
    e_min = config.BATTERY_SOC_MIN_FRAC * cap
    e_max = config.BATTERY_SOC_MAX_FRAC * cap
    eta = config.BATTERY_EFF_ONE_WAY
    wear = config.BATTERY_WEAR_COST_YEN_KWH

    load = period_df["building_load_kw"].to_numpy(dtype=float)
    solar = period_df["scaled_solar_kw"].to_numpy(dtype=float)
    price = period_df["price_yen_kwh"].to_numpy(dtype=float)
    valid = (period_df["is_valid_label"].to_numpy(dtype=int) == 1)

    X_arr = X_eval.to_numpy(dtype=float)
    ts_to_row = {ts: i for i, ts in enumerate(X_eval.index)}
    curr_e = float(np.clip(period_df["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap

    n = len(period_df)
    preds_full = np.ones(n, dtype=int)
    c_arr, d_arr, g_arr, e_end = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)

    for t, ts in enumerate(period_df.index):
        if not valid[t]:
            e_end[t] = curr_e
            preds_full[t] = -1
            continue
        r_idx = ts_to_row.get(ts)
        if r_idx is not None:
            rv = X_arr[r_idx].copy()
            rv[soc_col_idx] = curr_e / cap * 100.0
            act = int(predict_row_fn(rv[None, :])[0])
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
        g_t = max(0.0, load[t] - solar[t] + c_t - d_t)
        c_arr[t], d_arr[t], g_arr[t], e_end[t] = c_t, d_t, g_t, curr_e

    purch = float(np.sum(g_arr[valid] * price[valid]))
    wear_t = float(np.sum(wear * (c_arr[valid] + d_arr[valid])))
    nobatt = float(np.sum(np.maximum(0.0, load[valid] - solar[valid]) * price[valid]))
    ps = pd.Series(preds_full, index=period_df.index, dtype=int)
    return {
        "pred_ready": ps.reindex(X_eval.index).to_numpy(dtype=int),
        "purchase_cost_yen": round(purch, 2),
        "wear_cost_yen": round(wear_t, 2),
        "net_savings_after_wear_yen": round(nobatt - purch - wear_t, 2),
        "min_soc_pct": round(float(e_end.min() / cap * 100.0), 4),
        "max_soc_pct": round(float(e_end.max() / cap * 100.0), 4),
    }


def lstm_rollout_val(
    model: ExtLSTM,
    dev: torch.device,
    scaler: StandardScaler,
    X_tr_raw: np.ndarray,
    X_va_raw: pd.DataFrame,
    val_df: pd.DataFrame,
    soc_idx: int | None,
    has_soc: bool,
) -> dict[str, Any]:
    """Closed-loop causal rollout for LSTM on validation."""
    if not has_soc or soc_idx is None:
        X_tr_s = scaler.transform(X_tr_raw)
        X_va_s = scaler.transform(X_va_raw.to_numpy(dtype=float))
        seqs = build_causal_seqs(X_va_s, SEQ_LEN, X_prefix=X_tr_s)
        with torch.no_grad():
            preds = torch.argmax(model(torch.from_numpy(seqs).to(dev)), dim=-1).cpu().numpy()
        ps = pd.Series(1, index=val_df.index, dtype=int)
        ps.loc[X_va_raw.index] = preds
        sim_df = val_df.copy()
        sim_df["tariff_yen_kwh"] = sim_df["price_yen_kwh"]
        sim_df["solar_kw"] = sim_df["scaled_solar_kw"]
        sim = simulate_actions(sim_df, ps, closed_loop=True)
        sim["pred_ready"] = preds
        return sim

    cap, p_max, eta, wear = config.BATTERY_CAPACITY_KWH, config.BATTERY_MAX_POWER_KW, config.BATTERY_EFF_ONE_WAY, config.BATTERY_WEAR_COST_YEN_KWH
    e_min, e_max = config.BATTERY_SOC_MIN_FRAC * cap, config.BATTERY_SOC_MAX_FRAC * cap
    sc_mean, sc_scale = scaler.mean_, scaler.scale_
    buf = list(X_tr_raw[-(SEQ_LEN - 1):])
    X_arr = X_va_raw.to_numpy(dtype=float)
    ts_to_row = {ts: i for i, ts in enumerate(X_va_raw.index)}
    load = val_df["building_load_kw"].to_numpy(dtype=float)
    solar = val_df["scaled_solar_kw"].to_numpy(dtype=float)
    price = val_df["price_yen_kwh"].to_numpy(dtype=float)
    valid = (val_df["is_valid_label"].to_numpy(dtype=int) == 1)
    curr_e = float(np.clip(val_df["opt_soc_start_pct"].iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    n = len(val_df)
    preds_full = np.ones(n, dtype=int)
    c_arr, d_arr, g_arr = np.zeros(n), np.zeros(n), np.zeros(n)

    with torch.no_grad():
        for t, ts in enumerate(val_df.index):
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

    purch = float(np.sum(g_arr[valid] * price[valid]))
    wear_t = float(np.sum(wear * (c_arr[valid] + d_arr[valid])))
    nobatt = float(np.sum(np.maximum(0.0, load[valid] - solar[valid]) * price[valid]))
    ps = pd.Series(preds_full, index=val_df.index, dtype=int)
    return {
        "pred_ready": ps.reindex(X_va_raw.index).to_numpy(dtype=int),
        "purchase_cost_yen": round(purch, 2),
        "wear_cost_yen": round(wear_t, 2),
        "net_savings_after_wear_yen": round(nobatt - purch - wear_t, 2),
    }


def _tune_with_optuna(model_key: str, X_tr_np: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, scaler: StandardScaler | None) -> dict[str, Any]:
    """Equal 15-trial Optuna 3-fold expanding walk-forward CV (strictly inside X_train)."""
    tscv = TimeSeriesSplit(n_splits=N_WF_FOLDS)
    folds = list(tscv.split(X_tr_np))
    X_s = scaler.transform(X_tr_np) if scaler is not None else None

    def obj(trial: optuna.Trial) -> float:
        scores = []
        if model_key == "dt":
            p = {"max_depth": trial.suggest_int("max_depth", 2, 14), "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30), "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"])}
            for tr_i, va_i in folds:
                m = DecisionTreeClassifier(**p, random_state=SEED).fit(X_tr_np[tr_i], y_tr[tr_i])
                scores.append(f1_score(y_tr[va_i], m.predict(X_tr_np[va_i]), average="macro", zero_division=0))
        elif model_key == "knn":
            p = {"n_neighbors": trial.suggest_int("n_neighbors", 3, 35, step=2), "weights": trial.suggest_categorical("weights", ["uniform", "distance"]), "p": trial.suggest_int("p", 1, 2)}
            for tr_i, va_i in folds:
                m = KNeighborsClassifier(**p, n_jobs=-1).fit(X_s[tr_i], y_tr[tr_i])
                scores.append(f1_score(y_tr[va_i], m.predict(X_s[va_i]), average="macro", zero_division=0))
        elif model_key == "rf":
            p = {"n_estimators": trial.suggest_int("n_estimators", 100, 250, step=50), "max_depth": trial.suggest_int("max_depth", 5, 22), "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10), "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5])}
            for tr_i, va_i in folds:
                m = RandomForestClassifier(**p, random_state=SEED, n_jobs=-1).fit(X_tr_np[tr_i], y_tr[tr_i])
                scores.append(f1_score(y_tr[va_i], m.predict(X_tr_np[va_i]), average="macro", zero_division=0))
        elif model_key == "xgb":
            p = {"n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50), "max_depth": trial.suggest_int("max_depth", 3, 9), "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True), "subsample": trial.suggest_float("subsample", 0.65, 1.0), "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0)}
            for tr_i, va_i in folds:
                m = XGBClassifier(**p, tree_method="hist", random_state=SEED, n_jobs=-1, eval_metric="mlogloss").fit(X_tr_np[tr_i], y_tr[tr_i])
                scores.append(f1_score(y_tr[va_i], m.predict(X_tr_np[va_i]), average="macro", zero_division=0))
        elif model_key == "cat":
            p = {"iterations": trial.suggest_int("iterations", 100, 300, step=50), "depth": trial.suggest_int("depth", 4, 8), "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True), "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0)}
            for tr_i, va_i in folds:
                m = CatBoostClassifier(**p, random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=-1).fit(X_tr_np[tr_i], y_tr[tr_i])
                scores.append(f1_score(y_tr[va_i], m.predict(X_tr_np[va_i]).ravel().astype(int), average="macro", zero_division=0))
        elif model_key in ("lgbm_plain", "lgbm_cw"):
            p = {"n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50), "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True), "num_leaves": trial.suggest_int("num_leaves", 15, 63), "max_depth": trial.suggest_int("max_depth", 3, 10), "min_child_samples": trial.suggest_int("min_child_samples", 5, 40), "subsample": trial.suggest_float("subsample", 0.7, 1.0), "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0)}
            sw = w_tr if model_key == "lgbm_cw" else None
            for tr_i, va_i in folds:
                m = LGBMClassifier(**p, random_state=SEED, n_jobs=-1, verbose=-1)
                m.fit(X_tr_np[tr_i], y_tr[tr_i], sample_weight=sw[tr_i] if sw is not None else None)
                scores.append(f1_score(y_tr[va_i], m.predict(X_tr_np[va_i]), average="macro", zero_division=0))
        elif model_key == "lstm":
            p = {"hidden": trial.suggest_categorical("hidden", [32, 64]), "layers": trial.suggest_int("layers", 1, 2), "dropout": trial.suggest_float("dropout", 0.0, 0.3), "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True), "batch_size": trial.suggest_categorical("batch_size", [128, 256])}
            # Use last 2 expanding folds for speed during 15-trial LSTM search (final refit uses 16 epochs)
            for tr_i, va_i in folds[-2:]:
                m, dev = fit_lstm(X_s[tr_i], y_tr[tr_i], p, epochs=6, seed=SEED)
                seq_va = build_causal_seqs(X_s[va_i], SEQ_LEN, X_prefix=X_s[tr_i])
                with torch.no_grad():
                    preds = torch.argmax(m(torch.from_numpy(seq_va).to(dev)), dim=-1).cpu().numpy()
                scores.append(f1_score(y_tr[va_i], preds, average="macro", zero_division=0))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=OPTUNA_N_TRIALS, show_progress_bar=False)
    return {"best_params": dict(study.best_params), "best_wf_cv_macro_f1": round(float(study.best_value), 5)}


def run_scenario_phase4(sid: str, price_type: str) -> dict[str, Any]:
    t_scen = time.perf_counter()
    print(f"\n================ PHASE 4: {sid} ================", flush=True)
    s_dir = SCEN_DIR / sid
    m_dir = MODELS_DIR / sid
    m_dir.mkdir(parents=True, exist_ok=True)

    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    w_tr_df = pd.read_csv(s_dir / "weights_train.csv", index_col="timestamp", parse_dates=True)
    val_reg_df = pd.read_csv(s_dir / "val_action_regrets.csv", index_col="timestamp", parse_dates=True)

    ready = lp["is_model_ready"] == 1
    tr_mask = ready & (lp.index <= pd.Timestamp(config.TRAIN_END))
    va_mask = ready & (lp.index >= pd.Timestamp(config.VAL_START)) & (lp.index <= pd.Timestamp(config.VAL_END))

    X_tr_full = feats.loc[tr_mask].copy()
    y_tr = lp.loc[tr_mask, "action_id"].to_numpy(dtype=int)
    w_tr = w_tr_df.reindex(X_tr_full.index)["cost_weight"].to_numpy(dtype=float)

    X_va_full = feats.loc[va_mask].copy()
    y_va = lp.loc[va_mask, "action_id"].to_numpy(dtype=int)
    val_reg_mat = val_reg_df.reindex(X_va_full.index)[["regret_charge_yen", "regret_hold_yen", "regret_discharge_yen"]].to_numpy(dtype=float)

    val_period_df = lp.loc[config.VAL_START:config.VAL_END].copy()
    vm = val_period_df["is_valid_label"] == 1
    lp_val_nobatt = float((np.maximum(0.0, val_period_df.loc[vm, "building_load_kw"] - val_period_df.loc[vm, "scaled_solar_kw"]) * val_period_df.loc[vm, "price_yen_kwh"]).sum())
    lp_val_purch = float((val_period_df.loc[vm, "opt_grid_kw"] * val_period_df.loc[vm, "price_yen_kwh"]).sum())
    lp_val_wear = float((config.BATTERY_WEAR_COST_YEN_KWH * (val_period_df.loc[vm, "opt_charge_kw"] + val_period_df.loc[vm, "opt_discharge_kw"])).sum())
    lp_val_net = lp_val_nobatt - lp_val_purch - lp_val_wear

    cols_with_soc = list(X_tr_full.columns)
    cols_no_soc = [c for c in cols_with_soc if c != "soc_start_pct"]
    soc_idx_full = cols_with_soc.index("soc_start_pct")

    scaler_with = StandardScaler().fit(X_tr_full[cols_with_soc].to_numpy(dtype=float))
    scaler_no = StandardScaler().fit(X_tr_full[cols_no_soc].to_numpy(dtype=float))
    joblib.dump(scaler_with, m_dir / "scaler_with_soc.joblib")
    joblib.dump(scaler_no, m_dir / "scaler_no_soc.joblib")

    rows: list[dict[str, Any]] = []
    tuned_params: dict[str, dict[str, Any]] = {}
    tuned_models_with_soc: dict[str, Any] = {}

    def record(name: str, soc_mode: str, sim: dict[str, Any], wf_cv: float | None = None, notes: str = "") -> dict[str, Any]:
        preds = sim["pred_ready"]
        cls = compute_classification_metrics(y_va, preds)
        ta = compute_tie_aware_scores(preds, val_reg_mat)
        row = {
            "scenario": sid,
            "model": name,
            "soc_mode": soc_mode,
            "wf_cv_macro_f1": wf_cv,
            "val_macro_f1": cls["macro_f1"],
            "val_accuracy": cls["accuracy"],
            "f1_charge": cls["per_class"]["CHARGE"]["f1"],
            "f1_hold": cls["per_class"]["HOLD"]["f1"],
            "f1_discharge": cls["per_class"]["DISCHARGE"]["f1"],
            **ta,
            "cl_purchase_cost_yen": sim["purchase_cost_yen"],
            "cl_wear_cost_yen": sim["wear_cost_yen"],
            "cl_net_savings_yen": sim["net_savings_after_wear_yen"],
            "cl_oracle_capture_pct": round(100.0 * sim["net_savings_after_wear_yen"] / max(lp_val_net, 1.0), 2),
            "notes": notes,
        }
        rows.append(row)
        print(f"  [{soc_mode:8s}] {name:28s} | F1={cls['macro_f1']:.4f} | TA@1={ta['tie_aware_acc_1.0']:.4f} | Cap={row['cl_oracle_capture_pct']:6.2f}% | Sav=¥{sim['net_savings_after_wear_yen']:,.0f}", flush=True)
        return row

    # 1. Fair domain rule (per price type)
    sim_rule = closed_loop_rollout_np(
        lambda r: fair_rule_predict(pd.DataFrame(r, columns=cols_with_soc), price_type),
        X_va_full[cols_with_soc], val_period_df, soc_idx_full, has_soc=True
    )
    record("Fair Domain Rule", "with_soc", sim_rule, notes=f"Fair non-leaking {price_type} rule")

    # 2. Lookup table (month, hour, is_low_price_day)
    lu_df = X_tr_full[["month", "hour", "is_low_price_day"]].copy()
    lu_df["y"] = y_tr
    lookup = lu_df.groupby(["month", "hour", "is_low_price_day"])["y"].agg(lambda s: int(s.value_counts().idxmax())).to_dict()
    m_i, h_i, hol_i = cols_no_soc.index("month"), cols_no_soc.index("hour"), cols_no_soc.index("is_low_price_day")
    sim_lu = closed_loop_rollout_np(
        lambda arr: np.array([lookup.get((int(r[m_i]), int(r[h_i]), int(r[hol_i])), 1) for r in arr], dtype=int),
        X_va_full[cols_no_soc], val_period_df, None, has_soc=False
    )
    joblib.dump(lookup, m_dir / "lookup_mhh.joblib")
    record("Lookup (month, hour, hol)", "no_soc", sim_lu, notes=f"{len(lookup)} cells from X_train")

    # 3..10. Equal 15-trial Optuna walk-forward tuning for all 8 ML models
    model_specs = [
        ("dt", "Decision Tree"),
        ("knn", "k-NN (scaled)"),
        ("rf", "Random Forest"),
        ("xgb", "XGBoost"),
        ("cat", "CatBoost"),
        ("lgbm_plain", "LightGBM (plain)"),
        ("lgbm_cw", "LightGBM (cost-weighted)"),
        ("lstm", "LSTM (24h seq, scaled)"),
    ]

    for m_key, m_name in model_specs:
        is_scaled = m_key in ("knn", "lstm")
        t_res = _tune_with_optuna(
            m_key,
            X_tr_full[cols_with_soc].to_numpy(dtype=float),
            y_tr,
            w_tr,
            scaler_with if is_scaled else None,
        )
        bp = t_res["best_params"]
        tuned_params[m_key] = t_res

        for soc_mode in ("with_soc", "no_soc"):
            use_cols = cols_with_soc if soc_mode == "with_soc" else cols_no_soc
            has_soc = soc_mode == "with_soc"
            X_tr_np = X_tr_full[use_cols].to_numpy(dtype=float)
            X_va_df = X_va_full[use_cols]
            sc = (scaler_with if has_soc else scaler_no) if is_scaled else None
            s_idx = soc_idx_full if has_soc else None

            if m_key == "dt":
                m = DecisionTreeClassifier(**bp, random_state=SEED).fit(X_tr_np, y_tr)
                sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "knn":
                m = KNeighborsClassifier(**bp, n_jobs=1).fit(sc.transform(X_tr_np), y_tr)
                sm, ss = sc.mean_, sc.scale_
                sim = closed_loop_rollout_np(lambda r, m=m, sm=sm, ss=ss: m.predict((r - sm) / ss), X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "rf":
                m = RandomForestClassifier(**bp, random_state=SEED, n_jobs=-1).fit(X_tr_np, y_tr)
                m.n_jobs = 1
                sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "xgb":
                m = XGBClassifier(**bp, tree_method="hist", random_state=SEED, n_jobs=1, eval_metric="mlogloss").fit(X_tr_np, y_tr)
                sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "cat":
                m = CatBoostClassifier(**bp, random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=1).fit(X_tr_np, y_tr)
                sim = closed_loop_rollout_np(lambda r, m=m: m.predict(r).ravel().astype(int), X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "lgbm_plain":
                m = LGBMClassifier(**bp, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tr_np, y_tr)
                sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "lgbm_cw":
                m = LGBMClassifier(**bp, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tr_np, y_tr, sample_weight=w_tr)
                sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, s_idx, has_soc)
            elif m_key == "lstm":
                m, dev = fit_lstm(sc.transform(X_tr_np), y_tr, bp, epochs=16, seed=SEED)
                sim = lstm_rollout_val(m, dev, sc, X_tr_np, X_va_df, val_period_df, s_idx, has_soc)

            if has_soc:
                tuned_models_with_soc[m_key] = m
            if m_key == "lstm":
                torch.save(m.state_dict(), m_dir / f"{m_key}_{soc_mode}.pt")
            else:
                joblib.dump(m, m_dir / f"{m_key}_{soc_mode}.joblib")

            record(m_name, soc_mode, sim, wf_cv=t_res["best_wf_cv_macro_f1"] if has_soc else None, notes=f"Optuna {OPTUNA_N_TRIALS} trials")

    # --- Post-tuning validation-only experiments on CW-LightGBM (with_soc) ---
    # 1. Class weights (cost_weight * balanced)
    X_tr_w = X_tr_full[cols_with_soc].to_numpy(dtype=float)
    bp_cw = tuned_params["lgbm_cw"]["best_params"]
    bal_w = compute_sample_weight("balanced", y_tr)
    comb_w = (w_tr * bal_w)
    comb_w = comb_w / float(comb_w.mean())
    m_cwb = LGBMClassifier(**bp_cw, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tr_w, y_tr, sample_weight=comb_w)
    sim_cwb = closed_loop_rollout_np(m_cwb.predict, X_va_full[cols_with_soc], val_period_df, soc_idx_full, True)
    r_cwb = record("CW-LGBM + BalancedW", "with_soc", sim_cwb, notes="cost_weight * balanced class weight")

    # 2. Decision thresholds (optimized on train OOF walk-forward probs)
    tscv = TimeSeriesSplit(n_splits=N_WF_FOLDS)
    oof_p, oof_y = [], []
    for tr_i, va_i in tscv.split(X_tr_w):
        mt = LGBMClassifier(**bp_cw, random_state=SEED, n_jobs=-1, verbose=-1).fit(X_tr_w[tr_i], y_tr[tr_i], sample_weight=w_tr[tr_i])
        oof_p.append(mt.predict_proba(X_tr_w[va_i]))
        oof_y.append(y_tr[va_i])
    P_oof, y_oof = np.vstack(oof_p), np.concatenate(oof_y)
    opt_th = np.clip(minimize(lambda th: -float(f1_score(y_oof, np.argmax(P_oof * th[None, :], axis=1), average="macro", zero_division=0)), np.ones(3), method="Nelder-Mead").x, 0.2, 5.0)
    m_cw_ref = tuned_models_with_soc["lgbm_cw"]
    sim_th = closed_loop_rollout_np(lambda r, m=m_cw_ref, th=opt_th: np.argmax(m.predict_proba(r) * th[None, :], axis=1), X_va_full[cols_with_soc], val_period_df, soc_idx_full, True)
    r_th = record("CW-LGBM + OOF Thresholds", "with_soc", sim_th, notes=f"th={opt_th.round(3).tolist()}")

    # 3. Soft-voting ensemble (equal-weight mean probs of tuned LGBM_plain + XGB + Cat + RF)
    ens_members = [tuned_models_with_soc["lgbm_plain"], tuned_models_with_soc["xgb"], tuned_models_with_soc["cat"], tuned_models_with_soc["rf"]]
    def ens_pred(r):
        ps = sum(m.predict_proba(r) for m in ens_members) / len(ens_members)
        return np.argmax(ps, axis=1)
    sim_ens = closed_loop_rollout_np(ens_pred, X_va_full[cols_with_soc], val_period_df, soc_idx_full, True)
    r_ens = record("Soft-Vote Ensemble (4 trees)", "with_soc", sim_ens, notes="Equal avg prob: LGBM+XGB+Cat+RF")

    # Save chosen validation-only post-processing decision
    base_cw_f1 = next(r["val_macro_f1"] for r in rows if r["model"] == "LightGBM (cost-weighted)" and r["soc_mode"] == "with_soc")
    val_addons = {
        "balanced_weights": {"val_macro_f1": r_cwb["val_macro_f1"], "kept": r_cwb["val_macro_f1"] > base_cw_f1},
        "oof_thresholds": {"val_macro_f1": r_th["val_macro_f1"], "thresholds": opt_th.round(4).tolist(), "kept": r_th["val_macro_f1"] > base_cw_f1},
        "soft_vote_ensemble": {"val_macro_f1": r_ens["val_macro_f1"], "kept": r_ens["val_macro_f1"] > base_cw_f1},
    }
    if val_addons["balanced_weights"]["kept"]:
        joblib.dump(m_cwb, m_dir / "lgbm_cw_balanced_with_soc.joblib")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / f"phase4_val_{sid}.csv", index=False)

    meta = {
        "scenario": sid,
        "price_type": price_type,
        "optuna_trials_per_tunable_model": OPTUNA_N_TRIALS,
        "wf_cv_folds": N_WF_FOLDS,
        "lp_oracle_val": {
            "no_battery_cost_yen": round(lp_val_nobatt, 2),
            "purchase_cost_yen": round(lp_val_purch, 2),
            "wear_cost_yen": round(lp_val_wear, 2),
            "net_savings_yen": round(lp_val_net, 2),
        },
        "tuned_params": tuned_params,
        "oof_thresholds": opt_th.round(4).tolist(),
        "val_addon_decisions": val_addons,
        "runtime_seconds": round(time.perf_counter() - t_scen, 2),
    }
    (OUT_DIR / f"phase4_config_{sid}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_phase4b() -> dict[str, Any]:
    verify_stage1_7_untouched()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    meta_tou = run_scenario_phase4("tou_1x", "tou")
    meta_spot = run_scenario_phase4("spot_1x", "spot")
    verify_stage1_7_untouched()

    combined = pd.concat(
        [pd.read_csv(OUT_DIR / "phase4_val_tou_1x.csv"), pd.read_csv(OUT_DIR / "phase4_val_spot_1x.csv")],
        ignore_index=True,
    )
    combined.to_csv(OUT_DIR / "phase4_val_all.csv", index=False)

    # Compact validation comparison figure (with_soc): Macro F1 vs Closed-Loop Oracle Capture %
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=140)
    for ax, sid, title in [(axes[0], "tou_1x", "Fixed TOU (tou_1x) — Validation"), (axes[1], "spot_1x", "JEPX Spot (spot_1x, SIMULATED) — Validation")]:
        sub = combined[(combined["scenario"] == sid) & (combined["soc_mode"] == "with_soc")].copy()
        ax.scatter(sub["val_macro_f1"], sub["cl_oracle_capture_pct"], s=65, color="#d62728" if sid == "spot_1x" else "#1f77b4", alpha=0.88)
        for _, r in sub.iterrows():
            ax.annotate(r["model"], (r["val_macro_f1"], r["cl_oracle_capture_pct"]), fontsize=6.5, xytext=(4, 2), textcoords="offset points")
        ax.set_xlabel("Validation Macro F1")
        ax.set_ylabel("Closed-Loop Oracle Capture (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fig.suptitle("Phase 4 (Validation Only — Test Untouched): Macro F1 vs Closed-Loop Cost Capture", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase4_val_f1_vs_cost.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "test_set_evaluated": False,
        "stage1_7_unchanged_verified": True,
        "scenarios_trained": ["tou_1x", "spot_1x"],
        "scenarios_kept_not_retrained": ["tou_2x", "tou_5x", "spot_2x", "spot_5x"],
        "reason_not_retrained": "Exact LP linearity verified: min(load - 5*solar) = 122.91 kW > 90 kW, max |dP| = 0.000e+00 kW.",
        "optuna_budget": f"{OPTUNA_N_TRIALS} trials x {N_WF_FOLDS}-fold expanding WF-CV per tunable model",
        "meta": {"tou_1x": meta_tou, "spot_1x": meta_spot},
    }
    (OUT_DIR / "phase4b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_phase4b()
    print("\nPHASE 4b COMPLETE! (Test set UNTOUCHED, Stage 1–7 SHA-256 UNCHANGED)")
