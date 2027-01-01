"""Shared classification metrics and physical battery dispatch simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src import config


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute macro F1, accuracy, per-class P/R/F1, and 3x3 confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = [0, 1, 2]

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for i, name in enumerate(config.ACTION_NAMES):
        per_class[name] = {
            "precision": round(float(prec[i]), 5),
            "recall": round(float(rec[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(sup[i]),
        }

    return {
        "macro_f1": round(macro_f1, 5),
        "accuracy": round(acc, 5),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def simulate_actions(
    eval_df: pd.DataFrame,
    pred_action_ids: np.ndarray | pd.Series,
    closed_loop: bool = True,
    init_soc_frac: float | None = None,
    capacity_kwh: float = config.BATTERY_CAPACITY_KWH,
    max_power_kw: float = config.BATTERY_MAX_POWER_KW,
    soc_min_frac: float = config.BATTERY_SOC_MIN_FRAC,
    soc_max_frac: float = config.BATTERY_SOC_MAX_FRAC,
    eta_one_way: float = config.BATTERY_EFF_ONE_WAY,
    wear_cost: float = config.BATTERY_WEAR_COST_YEN_KWH,
) -> dict[str, Any]:
    """Simulate executing discrete actions (0=CHARGE, 1=HOLD, 2=DISCHARGE) on a timeline.

    When closed_loop=True, battery SOC evolves solely from the model's own earlier actions
    (realistic deployment mode).
    When closed_loop=False, each hour starts from `eval_df['opt_soc_start_pct']` (optimizer SOC).

    Execution rule respecting physical limits:
      - CHARGE (0)    : c = min(max_power_kw, (E_max - E) / eta_c), d = 0
      - HOLD (1)      : c = 0, d = 0
      - DISCHARGE (2) : d = min(max_power_kw, (E - E_min) * eta_d), c = 0
    """
    if isinstance(pred_action_ids, pd.Series):
        preds = pred_action_ids.reindex(eval_df.index).to_numpy(dtype=int)
    else:
        preds = np.asarray(pred_action_ids, dtype=int)

    assert len(preds) == len(eval_df), "Prediction length must match eval_df!"

    e_min = soc_min_frac * capacity_kwh
    e_max = soc_max_frac * capacity_kwh
    load = eval_df["building_load_kw"].to_numpy(dtype=float)
    solar = eval_df["solar_kw"].to_numpy(dtype=float)
    tariff = eval_df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid = (~np.isnan(load)) & (~np.isnan(solar)) & (~np.isnan(tariff))
    opt_soc_start = eval_df["opt_soc_start_pct"].to_numpy(dtype=float) / 100.0

    if init_soc_frac is None:
        init_soc_frac = float(np.clip(opt_soc_start[0], soc_min_frac, soc_max_frac))

    n = len(eval_df)
    c_arr = np.zeros(n)
    d_arr = np.zeros(n)
    g_arr = np.zeros(n)
    w_arr = np.zeros(n)
    e_start = np.zeros(n)
    e_end = np.zeros(n)

    curr_e = float(np.clip(init_soc_frac, soc_min_frac, soc_max_frac)) * capacity_kwh
    for t in range(n):
        if not closed_loop:
            curr_e = float(np.clip(opt_soc_start[t], soc_min_frac, soc_max_frac)) * capacity_kwh
        e_start[t] = curr_e

        if not valid[t]:
            e_end[t] = curr_e
            continue

        act = int(preds[t])
        if act == 0:  # CHARGE
            c_t = min(max_power_kw, max(0.0, (e_max - curr_e) / eta_one_way))
            d_t = 0.0
        elif act == 2:  # DISCHARGE
            c_t = 0.0
            d_t = min(max_power_kw, max(0.0, (curr_e - e_min) * eta_one_way))
        else:  # HOLD (or -1 / gap)
            c_t = 0.0
            d_t = 0.0

        next_e = curr_e + eta_one_way * c_t - d_t / eta_one_way
        # Numerical guard only
        next_e = float(np.clip(next_e, e_min, e_max))

        net_need = load[t] - solar[t] + c_t - d_t
        g_t = max(0.0, net_need)
        w_t = max(0.0, -net_need)

        c_arr[t] = c_t
        d_arr[t] = d_t
        g_arr[t] = g_t
        w_arr[t] = w_t
        e_end[t] = next_e
        curr_e = next_e

    purchase_cost = float(np.sum(g_arr[valid] * tariff[valid]))
    wear_cost_total = float(np.sum(wear_cost * (c_arr[valid] + d_arr[valid])))
    no_batt_cost = float(np.sum(np.maximum(0.0, load[valid] - solar[valid]) * tariff[valid]))
    throughput = float(np.sum(c_arr[valid] + d_arr[valid]))

    return {
        "mode": "closed_loop" if closed_loop else "optimizer_soc",
        "purchase_cost_yen": round(purchase_cost, 2),
        "wear_cost_yen": round(wear_cost_total, 2),
        "total_cost_incl_wear_yen": round(purchase_cost + wear_cost_total, 2),
        "no_battery_cost_yen": round(no_batt_cost, 2),
        "purchase_savings_vs_no_batt_yen": round(no_batt_cost - purchase_cost, 2),
        "net_savings_after_wear_yen": round(no_batt_cost - purchase_cost - wear_cost_total, 2),
        "throughput_kwh": round(throughput, 2),
        "min_soc_pct": round(float(min(e_start.min(), e_end.min()) / capacity_kwh * 100.0), 4),
        "max_soc_pct": round(float(max(e_start.max(), e_end.max()) / capacity_kwh * 100.0), 4),
        "soc_start_pct_trace": (e_start / capacity_kwh * 100.0),
        "soc_end_pct_trace": (e_end / capacity_kwh * 100.0),
        "battery_kw_trace": d_arr - c_arr,
        "charge_kw_trace": c_arr,
        "discharge_kw_trace": d_arr,
        "grid_kw_trace": g_arr,
    }


def naive_tou_rule_predict(X: pd.DataFrame) -> np.ndarray:
    """Simple, interpretable domain rule baseline (no peeking at LP tie-break hours!).

    - On Sundays / holidays / extra low-price days: HOLD.
    - On non-summer weekdays:
        - CHARGE during nighttime (tariff_tier_id == 0) if SOC < 94.5%
        - DISCHARGE during daytime (tariff_tier_id == 1) if SOC > 30.5%
    - On summer weekdays (Jul–Sep):
        - CHARGE during nighttime (tariff_tier_id == 0) if SOC < 94.5%
        - DISCHARGE during summer peaktime (tariff_tier_id == 3) if SOC > 30.5%
    - Otherwise HOLD.
    """
    is_low_day = X["is_low_price_day"].to_numpy(dtype=int)
    tier = X["tariff_tier_id"].to_numpy(dtype=int)
    soc = X["soc_start_pct"].to_numpy(dtype=float)

    preds = np.ones(len(X), dtype=int)  # default HOLD (1)
    active_day = is_low_day == 0

    chg = active_day & (tier == 0) & (soc < config.BATTERY_SOC_MAX_PCT - 0.5)
    dis = active_day & ((tier == 1) | (tier == 3)) & (soc > config.BATTERY_SOC_MIN_PCT + 0.5)

    preds[chg] = 0  # CHARGE
    preds[dis] = 2  # DISCHARGE
    return preds
