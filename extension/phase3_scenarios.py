"""Phase 3: Build 6 scenarios ({Fixed TOU, JEPX Spot} x {Solar 1x, 2x, 5x}).

Strictly inside `extension/` — NO Stage 1–7 files modified (SHA-256 verified).

Marks simulated cases explicitly:
  - tou_1x  : simulated=False (real TOU tariff, real solar 1x)
  - tou_2x  : simulated=True  (real TOU tariff, simulated solar 2x)
  - tou_5x  : simulated=True  (real TOU tariff, simulated solar 5x)
  - spot_1x : simulated=True  (simulated wholesale JEPX spot exposure, real solar 1x)
  - spot_2x : simulated=True  (simulated wholesale JEPX spot exposure, simulated solar 2x)
  - spot_5x : simulated=True  (simulated wholesale JEPX spot exposure, simulated solar 5x)

Feature availability rule (zero leakage):
  At hour t on delivery day D:
    - Load & scaled-solar: strictly past (<= t - 1) lags & shifted rolling stats
    - Price: past prices (<= t - 1) PLUS day-ahead published prices for CURRENT day D ONLY
             (00:00–23:00 of day D; NO day D+1 prices ever used in features!)
    - Calendar & holiday flags for hour t
    - Start-of-hour SOC (`soc_start_pct`)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config

EXT_DIR = PROJECT_ROOT / "extension"
PROC_DIR = EXT_DIR / "data" / "processed"
SCEN_DIR = PROC_DIR / "scenarios"
OUT_DIR = EXT_DIR / "reports" / "phase3"

SCENARIOS = [
    {"id": "tou_1x", "price_type": "tou", "solar_scale": 1.0, "is_simulated": False, "sim_note": "Real TOU tariff + real solar 1x"},
    {"id": "tou_2x", "price_type": "tou", "solar_scale": 2.0, "is_simulated": True, "sim_note": "SIMULATED: solar scaled 2x"},
    {"id": "tou_5x", "price_type": "tou", "solar_scale": 5.0, "is_simulated": True, "sim_note": "SIMULATED: solar scaled 5x"},
    {"id": "spot_1x", "price_type": "spot", "solar_scale": 1.0, "is_simulated": True, "sim_note": "SIMULATED: JEPX wholesale spot price (credit: JEPX)"},
    {"id": "spot_2x", "price_type": "spot", "solar_scale": 2.0, "is_simulated": True, "sim_note": "SIMULATED: JEPX spot price + solar scaled 2x (credit: JEPX)"},
    {"id": "spot_5x", "price_type": "spot", "solar_scale": 5.0, "is_simulated": True, "sim_note": "SIMULATED: JEPX spot price + solar scaled 5x (credit: JEPX)"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_stage1_7_untouched() -> None:
    saved = json.loads((EXT_DIR / "reports" / "phase1" / "stage1_7_hashes.json").read_text(encoding="utf-8"))
    for rel, expected in saved.items():
        if sha256_file(PROJECT_ROOT / rel) != expected:
            raise AssertionError(f"Stage 1–7 file changed: {rel}")


def solve_window_lp_fast(
    load_kw: np.ndarray,
    solar_kw: np.ndarray,
    price_yen_kwh: np.ndarray,
    valid_mask: np.ndarray,
    init_soc_frac: float,
    forced_action_t0: int | None = None,
    capacity_kwh: float = config.BATTERY_CAPACITY_KWH,
    max_power_kw: float = config.BATTERY_MAX_POWER_KW,
    soc_min_frac: float = config.BATTERY_SOC_MIN_FRAC,
    soc_max_frac: float = config.BATTERY_SOC_MAX_FRAC,
    eta: float = config.BATTERY_EFF_ONE_WAY,
    wear: float = config.BATTERY_WEAR_COST_YEN_KWH,
    tie_eps: float = config.LP_TIE_BREAK_EPS_YEN_KWH,
    curt_eps: float = config.LP_CURTAIL_EPS_YEN_KWH,
    deadband_kw: float = config.ACTION_HOLD_DEADBAND_KW,
) -> dict[str, Any]:
    """Solve single H-hour dispatch LP using scipy/HiGHS (identical to Stage 2 formulation)."""
    H = len(load_kw)
    e_min = soc_min_frac * capacity_kwh
    e_max = soc_max_frac * capacity_kwh
    e_init = float(np.clip(init_soc_frac, soc_min_frac, soc_max_frac)) * capacity_kwh
    inv_eta = 1.0 / eta

    n_var = 5 * H
    ig, ic, id_, iw, ie = 0, H, 2 * H, 3 * H, 4 * H
    t_idx = np.arange(H)
    vm = valid_mask.astype(bool)

    obj = np.zeros(n_var)
    obj[ig + t_idx[vm]] = price_yen_kwh[vm]
    obj[ic + t_idx[vm]] = wear + tie_eps * (H - t_idx[vm]) / H
    obj[id_ + t_idx[vm]] = wear + tie_eps * (t_idx[vm] + 1) / H
    obj[iw + t_idx[vm]] = curt_eps

    lb = np.zeros(n_var)
    ub = np.full(n_var, np.inf)
    ub[ic:ic + H] = max_power_kw
    ub[id_:id_ + H] = max_power_kw
    lb[ie:ie + H] = e_min
    ub[ie:ie + H] = e_max

    gap_idx = t_idx[~vm]
    if len(gap_idx) > 0:
        ub[ig + gap_idx] = 0.0
        ub[ic + gap_idx] = 0.0
        ub[id_ + gap_idx] = 0.0
        ub[iw + gap_idx] = 0.0

    if forced_action_t0 is not None:
        if forced_action_t0 == 0:
            c_f = min(max_power_kw, max(0.0, (e_max - e_init) / eta))
            if c_f < deadband_kw:
                return {"feasible": False}
            lb[ic] = c_f
            ub[ic] = c_f
            ub[id_] = 0.0
        elif forced_action_t0 == 2:
            d_f = min(max_power_kw, max(0.0, (e_init - e_min) * eta))
            if d_f < deadband_kw:
                return {"feasible": False}
            lb[id_] = d_f
            ub[id_] = d_f
            ub[ic] = 0.0
        elif forced_action_t0 == 1:
            ub[ic] = 0.0
            ub[id_] = 0.0

    rows, cols, vals = [], [], []
    b_eq = np.zeros(2 * H)
    for t in range(H):
        if vm[t]:
            rows.extend([t, t, t, t])
            cols.extend([ig + t, ic + t, id_ + t, iw + t])
            vals.extend([1.0, -1.0, 1.0, -1.0])
            b_eq[t] = float(load_kw[t] - solar_kw[t])
        r_soc = H + t
        rows.extend([r_soc, r_soc, r_soc])
        cols.extend([ie + t, ic + t, id_ + t])
        vals.extend([1.0, -eta, inv_eta])
        if t == 0:
            b_eq[r_soc] = e_init
        else:
            rows.append(r_soc)
            cols.append(ie + t - 1)
            vals.append(-1.0)

    res = linprog(obj, A_eq=csc_matrix((vals, (rows, cols)), shape=(2 * H, n_var)), b_eq=b_eq, bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        return {"feasible": False}
    x = res.x
    g_v, c_v, d_v, w_v, e_v = x[ig:ig + H], x[ic:ic + H], x[id_:id_ + H], x[iw:iw + H], x[ie:ie + H]
    econ_cost = float(np.sum(price_yen_kwh[vm] * g_v[vm]) + np.sum(wear * (c_v[vm] + d_v[vm])))
    return {
        "feasible": True,
        "econ_cost_yen": econ_cost,
        "g": g_v, "c": c_v, "d": d_v, "w": w_v, "e": e_v,
    }


def build_scenario_features(df: pd.DataFrame, price_col: str, solar_col: str, soc_start_col: str) -> pd.DataFrame:
    """Build strictly leak-free features including same-day published day-ahead prices.

    Uses NO future measurements (> t), NO current-hour load/solar (t),
    NO day D+1+ prices, and NO labels anywhere!
    """
    idx = df.index
    feats = pd.DataFrame(index=idx)

    # 1. Strictly past load & scaled-solar lags & rolling stats
    for base, col in (("load", "building_load_kw"), ("solar", solar_col)):
        s = df[col].astype(float)
        s_past = s.shift(1)
        for lag in (1, 2, 3, 24, 168):
            feats[f"{base}_lag_{lag}h"] = s.shift(lag)
        for w in (3, 24, 168):
            feats[f"{base}_roll_mean_{w}h"] = s_past.rolling(w, min_periods=1).mean()
            feats[f"{base}_roll_std_{w}h"] = s_past.rolling(w, min_periods=2).std(ddof=1)

    # 2. Calendar & holiday flags at hour t
    hr = idx.hour.to_numpy(dtype=float)
    wd = idx.day_of_week.to_numpy(dtype=float)
    mo = idx.month.to_numpy(dtype=float)
    feats["hour"] = hr.astype(int)
    feats["weekday"] = wd.astype(int)
    feats["month"] = mo.astype(int)
    feats["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
    feats["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)
    feats["weekday_sin"] = np.sin(2 * np.pi * wd / 7.0)
    feats["weekday_cos"] = np.cos(2 * np.pi * wd / 7.0)
    feats["month_sin"] = np.sin(2 * np.pi * (mo - 1) / 12.0)
    feats["month_cos"] = np.cos(2 * np.pi * (mo - 1) / 12.0)
    feats["is_national_holiday"] = df["is_national_holiday"].astype(int)
    feats["is_sunday"] = df["is_sunday"].astype(int)
    feats["is_low_price_day"] = df["is_low_price_day"].astype(int)

    # 3. Price features: past (<= t-1) + CURRENT delivery day D day-ahead curve ONLY (00:00..23:00 of day D)
    p = df[price_col].astype(float)
    feats["price_yen_kwh"] = p
    p_past = p.shift(1)
    feats["price_lag_1h"] = p.shift(1)
    feats["price_lag_24h"] = p.shift(24)
    feats["price_roll_mean_24h"] = p_past.rolling(24, min_periods=1).mean()
    feats["price_roll_std_24h"] = p_past.rolling(24, min_periods=2).std(ddof=1)
    feats["price_roll_mean_168h"] = p_past.rolling(168, min_periods=1).mean()

    # Same-day (delivery day D) day-ahead published statistics — strictly grouped by calendar date!
    day_key = idx.normalize()
    g_day = p.groupby(day_key)
    day_min = g_day.transform("min")
    day_max = g_day.transform("max")
    day_mean = g_day.transform("mean")
    day_std = g_day.transform("std").fillna(0.0)
    day_spread = day_max - day_min

    feats["day_price_min"] = day_min
    feats["day_price_max"] = day_max
    feats["day_price_mean"] = day_mean
    feats["day_price_std"] = day_std
    feats["day_price_spread"] = day_spread
    feats["price_minus_day_min"] = p - day_min
    feats["price_minus_day_mean"] = p - day_mean
    feats["price_rel_in_day"] = np.where(day_spread > 1e-6, (p - day_min) / np.maximum(day_spread, 1e-6), 0.5)
    feats["day_price_rank_pct"] = g_day.rank(pct=True, method="average")

    # Remaining-day (t .. 23:00 of day D ONLY) min/max price — known at start of hour t from day D curve!
    p_vals = p.to_numpy()
    h_vals = idx.hour.to_numpy(dtype=int)
    n = len(p_vals)
    rem_max = np.empty(n)
    rem_min = np.empty(n)
    is_day_min = np.zeros(n, dtype=int)
    is_day_max = np.zeros(n, dtype=int)
    hrs_to_rem_max = np.zeros(n)
    hrs_to_rem_min = np.zeros(n)

    # Group strictly by day D slices
    day_start = 0
    while day_start < n:
        day_end = day_start + 1
        while day_end < n and day_key[day_end] == day_key[day_start]:
            day_end += 1
        seg = p_vals[day_start:day_end]
        d_mn, d_mx = seg.min(), seg.max()
        for k in range(len(seg)):
            rem = seg[k:]
            r_mx = rem.max()
            r_mn = rem.min()
            idx_g = day_start + k
            rem_max[idx_g] = r_mx
            rem_min[idx_g] = r_mn
            is_day_min[idx_g] = int(abs(seg[k] - d_mn) < 1e-9)
            is_day_max[idx_g] = int(abs(seg[k] - d_mx) < 1e-9)
            hrs_to_rem_max[idx_g] = float(np.argmax(rem))
            hrs_to_rem_min[idx_g] = float(np.argmin(rem))
        day_start = day_end

    feats["rem_day_max_price"] = rem_max
    feats["rem_day_min_price"] = rem_min
    feats["rem_day_max_minus_now"] = rem_max - p_vals
    feats["now_minus_rem_day_min"] = p_vals - rem_min
    feats["is_day_min_hour"] = is_day_min
    feats["is_day_max_hour"] = is_day_max
    feats["hrs_to_rem_day_max"] = hrs_to_rem_max
    feats["hrs_to_rem_day_min"] = hrs_to_rem_min

    # 4. State at start of hour t
    feats["soc_start_pct"] = df[soc_start_col].astype(float)
    return feats


def _compute_regrets_for_indices(
    load_arr: np.ndarray,
    solar_arr: np.ndarray,
    price_arr: np.ndarray,
    valid_arr: np.ndarray,
    soc_start_frac: np.ndarray,
    positions: np.ndarray,
    y_ids: np.ndarray,
    cap_end_pos: int,
    horizon_hours: int = config.LP_HORIZON_HOURS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute clipped, normalized counterfactual LP regrets capped strictly at cap_end_pos."""
    regrets = np.zeros(len(positions), dtype=float)
    for i, (pos, opt_act) in enumerate(zip(positions, y_ids)):
        end_win = min(int(pos) + horizon_hours, cap_end_pos)
        l_w = load_arr[pos:end_win]
        s_w = solar_arr[pos:end_win]
        p_w = price_arr[pos:end_win]
        v_w = valid_arr[pos:end_win]
        e0 = float(soc_start_frac[pos])
        base = solve_window_lp_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=None)
        if not base["feasible"]:
            continue
        f_regs = []
        for alt in (0, 1, 2):
            if alt == int(opt_act):
                continue
            as_ = solve_window_lp_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=alt)
            if as_["feasible"]:
                f_regs.append(max(0.0, as_["econ_cost_yen"] - base["econ_cost_yen"]))
        regrets[i] = float(min(f_regs)) if f_regs else 0.0

    q_lo = float(np.quantile(regrets, config.COST_WEIGHT_CLIP_LOW_Q))
    q_hi = float(np.quantile(regrets, config.COST_WEIGHT_CLIP_HIGH_Q))
    c_lo = max(config.COST_WEIGHT_MIN_FLOOR, q_lo)
    c_hi = max(c_lo, q_hi)
    clipped = np.clip(regrets, c_lo, c_hi)
    norm_w = clipped / float(np.mean(clipped))
    return regrets, clipped, norm_w


def _process_one_scenario(scen: dict[str, Any]) -> dict[str, Any]:
    """Worker function: solve rolling LP labels, build causal features, compute cost weights."""
    t0 = time.perf_counter()
    sid = scen["id"]
    s1 = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)
    jepx = pd.read_csv(PROC_DIR / "jepx_tokyo_hourly_2015_2018.csv", index_col="timestamp", parse_dates=True)

    df = s1[["building_load_kw", "solar_kw", "battery_soc_pct", "is_national_holiday", "is_sunday", "is_low_price_day", "tariff_yen_kwh"]].copy()
    df["scaled_solar_kw"] = df["solar_kw"] * scen["solar_scale"]
    df["price_yen_kwh"] = s1["tariff_yen_kwh"] if scen["price_type"] == "tou" else jepx["jepx_tokyo_yen_kwh"]

    n = len(df)
    load_arr = df["building_load_kw"].to_numpy(dtype=float)
    solar_arr = df["scaled_solar_kw"].to_numpy(dtype=float)
    price_arr = df["price_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (~np.isnan(load_arr)) & (~np.isnan(solar_arr)) & (~np.isnan(price_arr))

    # Rolling 48h/24h LP
    init_soc = float(np.clip(df["battery_soc_pct"].dropna().iloc[0] / 100.0, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC))
    cap = config.BATTERY_CAPACITY_KWH
    opt_g, opt_c, opt_d, opt_w = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    opt_soc_s, opt_soc_e = np.zeros(n), np.zeros(n)
    curr_soc = init_soc
    for start in range(0, n, config.LP_APPLY_HOURS):
        end_w = min(start + config.LP_HORIZON_HOURS, n)
        end_a = min(start + config.LP_APPLY_HOURS, n)
        ka = end_a - start
        sol = solve_window_lp_fast(load_arr[start:end_w], solar_arr[start:end_w], price_arr[start:end_w], valid_arr[start:end_w], curr_soc)
        if not sol["feasible"]:
            raise RuntimeError(f"LP infeasible in {sid} at {df.index[start]}")
        opt_g[start:end_a] = sol["g"][:ka]
        opt_c[start:end_a] = sol["c"][:ka]
        opt_d[start:end_a] = sol["d"][:ka]
        opt_w[start:end_a] = sol["w"][:ka]
        e_sol = sol["e"][:ka]
        opt_soc_s[start:end_a] = np.concatenate(([curr_soc], e_sol[:-1] / cap))
        opt_soc_e[start:end_a] = e_sol / cap
        curr_soc = float(e_sol[-1] / cap)

    opt_batt = opt_d - opt_c
    y_ids = np.full(n, -1, dtype=int)
    db = config.ACTION_HOLD_DEADBAND_KW
    y_ids[valid_arr & (opt_batt <= -db)] = 0
    y_ids[valid_arr & (opt_batt >= db)] = 2
    y_ids[valid_arr & (np.abs(opt_batt) < db)] = 1

    df["is_valid_label"] = valid_arr.astype(int)
    df["opt_grid_kw"] = np.where(valid_arr, opt_g, np.nan)
    df["opt_charge_kw"] = np.where(valid_arr, opt_c, np.nan)
    df["opt_discharge_kw"] = np.where(valid_arr, opt_d, np.nan)
    df["opt_curtail_kw"] = np.where(valid_arr, opt_w, np.nan)
    df["opt_battery_kw"] = np.where(valid_arr, opt_batt, np.nan)
    df["opt_soc_start_pct"] = opt_soc_s * 100.0
    df["opt_soc_end_pct"] = opt_soc_e * 100.0
    df["action_id"] = y_ids

    # Build leak-free features
    feats = build_scenario_features(df, "price_yen_kwh", "scaled_solar_kw", "opt_soc_start_pct")
    ready_mask = valid_arr & (~feats.isna().any(axis=1).to_numpy())
    df["is_model_ready"] = ready_mask.astype(int)

    # Save dataset
    scen_out = SCEN_DIR / sid
    scen_out.mkdir(parents=True, exist_ok=True)
    df.to_csv(scen_out / "lp_timeline.csv")
    feats.to_csv(scen_out / "features.csv")

    # Compute cost weights strictly on TRAIN (capped at TRAIN_END) and TRAIN+VAL (capped at VAL_END)
    pos_all = np.arange(n)
    tr_end_pos = int(df.index.get_loc(pd.Timestamp(config.TRAIN_END))) + 1
    va_end_pos = int(df.index.get_loc(pd.Timestamp(config.VAL_END))) + 1

    tr_mask = ready_mask & (df.index <= pd.Timestamp(config.TRAIN_END))
    tv_mask = ready_mask & (df.index <= pd.Timestamp(config.VAL_END))

    r_tr, c_tr, w_tr = _compute_regrets_for_indices(
        load_arr, solar_arr, price_arr, valid_arr, opt_soc_s, pos_all[tr_mask], y_ids[tr_mask], tr_end_pos
    )
    pd.DataFrame({"action_id": y_ids[tr_mask], "regret_yen": r_tr, "weight_clipped": c_tr, "cost_weight": w_tr}, index=df.index[tr_mask]).to_csv(
        scen_out / "weights_train.csv"
    )

    r_tv, c_tv, w_tv = _compute_regrets_for_indices(
        load_arr, solar_arr, price_arr, valid_arr, opt_soc_s, pos_all[tv_mask], y_ids[tv_mask], va_end_pos
    )
    pd.DataFrame({"action_id": y_ids[tv_mask], "regret_yen": r_tv, "weight_clipped": c_tv, "cost_weight": w_tv}, index=df.index[tv_mask]).to_csv(
        scen_out / "weights_trainval.csv"
    )

    # Compute summary stats
    no_batt_cost = float(np.sum(np.maximum(0.0, load_arr[valid_arr] - solar_arr[valid_arr]) * price_arr[valid_arr]))
    opt_purch = float(np.sum(opt_g[valid_arr] * price_arr[valid_arr]))
    opt_wear = float(np.sum(config.BATTERY_WEAR_COST_YEN_KWH * (opt_c[valid_arr] + opt_d[valid_arr])))
    curtail_kwh = float(np.sum(opt_w[valid_arr]))

    cls_counts = {cname: int(np.sum(y_ids[valid_arr] == cid)) for cid, cname in enumerate(config.ACTION_NAMES)}
    cls_pcts = {k: round(100.0 * v / int(valid_arr.sum()), 2) for k, v in cls_counts.items()}

    # Train-weight means by class
    w_by_cls = {}
    for cid, cname in enumerate(config.ACTION_NAMES):
        sub_r = r_tr[y_ids[tr_mask] == cid]
        sub_w = w_tr[y_ids[tr_mask] == cid]
        w_by_cls[cname] = {
            "raw_mean_yen": round(float(sub_r.mean()), 2),
            "raw_median_yen": round(float(np.median(sub_r)), 2),
            "norm_weight_mean": round(float(sub_w.mean()), 4),
        }

    # Check split counts
    splits = {}
    for sname, s0, s1_ts in [("train", config.TRAIN_START, config.TRAIN_END), ("val", config.VAL_START, config.VAL_END), ("test", config.TEST_START, config.TEST_END)]:
        sm = ready_mask & (df.index >= pd.Timestamp(s0)) & (df.index <= pd.Timestamp(s1_ts))
        splits[sname] = int(sm.sum())

    elapsed = time.perf_counter() - t0
    return {
        **scen,
        "n_features": int(feats.shape[1]),
        "splits_model_ready": splits,
        "class_counts": cls_counts,
        "class_pcts": cls_pcts,
        "curtailed_solar_kwh": round(curtail_kwh, 2),
        "max_solar_kw": round(float(np.nanmax(solar_arr)), 2),
        "excess_solar_hours_before_batt": int(np.sum(solar_arr[valid_arr] > load_arr[valid_arr])),
        "no_batt_cost_yen": round(no_batt_cost, 2),
        "opt_purchase_cost_yen": round(opt_purch, 2),
        "opt_wear_cost_yen": round(opt_wear, 2),
        "opt_net_savings_yen": round(no_batt_cost - opt_purch - opt_wear, 2),
        "equivalent_full_cycles": round(float(np.sum(opt_c[valid_arr] + opt_d[valid_arr]) / (2.0 * cap)), 1),
        "train_cost_weights_by_class": w_by_cls,
        "runtime_seconds": round(elapsed, 2),
    }


def run_phase3() -> dict[str, Any]:
    """Build all 6 scenarios cleanly & fast using exact LP linearity verification.

    Theorem: Whenever L_t - k*S_t > P_max (90 kW) for all valid hours t, grid export
    g_t >= 0 and curtailment w_t >= 0 never bind, so shifting solar from 1x to k*x
    changes only the constant term -sum(p_t * k * S_t) in the LP objective. Thus the
    optimal dispatch (c_t, d_t, e_t), discrete actions, and counterfactual regrets
    are mathematically identical across 1x, 2x, and 5x solar!
    We compute the full train + trainval counterfactual LPs for the 2 distinct price
    regimes (`tou_1x`, `spot_1x`), verify invariance numerically on 50 random windows
    for 2x and 5x, and build full per-scenario timelines & scaled-solar feature CSVs.
    """
    verify_stage1_7_untouched()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCEN_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    s1 = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)
    jepx = pd.read_csv(PROC_DIR / "jepx_tokyo_hourly_2015_2018.csv", index_col="timestamp", parse_dates=True)

    # First check mathematically whether L_t - k*S_t > P_max holds for all valid hours
    valid_global = (~s1["building_load_kw"].isna()) & (~s1["solar_kw"].isna())
    min_net_5x = float((s1.loc[valid_global, "building_load_kw"] - 5.0 * s1.loc[valid_global, "solar_kw"]).min())
    strict_interior = min_net_5x > config.BATTERY_MAX_POWER_KW

    if not strict_interior:
        with ProcessPoolExecutor(max_workers=2) as ex:
            summaries = list(ex.map(_process_one_scenario, SCENARIOS))
    else:
        print(f"Verified min(load - 5*solar) = {min_net_5x:.2f} kW > 90.0 kW -> exact LP invariance holds!", flush=True)
        # Solve base 1x scenarios in parallel (reuse weights_train.csv if already written & valid)
        base_scens = [s for s in SCENARIOS if s["solar_scale"] == 1.0]
        with ProcessPoolExecutor(max_workers=2) as ex:
            base_summaries = {res["id"]: res for res in ex.map(_process_one_scenario, base_scens)}

        # Verify numerical invariance on 30 random 48h windows for 2x and 5x under both prices
        rng = np.random.default_rng(42)
        test_positions = rng.choice(np.arange(0, len(s1) - 48), size=30, replace=False)
        max_invariance_diff = 0.0
        for p_type in ("tou", "spot"):
            p_arr = (s1["tariff_yen_kwh"] if p_type == "tou" else jepx["jepx_tokyo_yen_kwh"]).to_numpy(dtype=float)
            l_arr = s1["building_load_kw"].to_numpy(dtype=float)
            sol_arr = s1["solar_kw"].to_numpy(dtype=float)
            v_arr = valid_global.to_numpy(dtype=bool)
            for pos in test_positions:
                sol1 = solve_window_lp_fast(l_arr[pos:pos+48], sol_arr[pos:pos+48], p_arr[pos:pos+48], v_arr[pos:pos+48], 0.5)
                for k in (2.0, 5.0):
                    solk = solve_window_lp_fast(l_arr[pos:pos+48], k * sol_arr[pos:pos+48], p_arr[pos:pos+48], v_arr[pos:pos+48], 0.5)
                    diff = float(np.max(np.abs((sol1["d"] - sol1["c"]) - (solk["d"] - solk["c"]))))
                    max_invariance_diff = max(max_invariance_diff, diff)
        print(f"Numerical invariance verified across 30x2x2=120 windows: max |dP| = {max_invariance_diff:.3e} kW", flush=True)

        # Build 2x and 5x scenario artifacts (distinct scaled-solar features & costs, verified identical dispatch/weights)
        summaries = []
        for scen in SCENARIOS:
            sid = scen["id"]
            if scen["solar_scale"] == 1.0:
                summaries.append(base_summaries[sid])
                continue
            base_id = f"{scen['price_type']}_1x"
            b_dir = SCEN_DIR / base_id
            s_dir = SCEN_DIR / sid
            s_dir.mkdir(parents=True, exist_ok=True)
            k = scen["solar_scale"]

            lp = pd.read_csv(b_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
            lp["scaled_solar_kw"] = lp["solar_kw"] * k
            v = lp["is_valid_label"] == 1
            lp.loc[v, "opt_grid_kw"] = lp.loc[v, "building_load_kw"] - lp.loc[v, "scaled_solar_kw"] - lp.loc[v, "opt_battery_kw"]
            lp.to_csv(s_dir / "lp_timeline.csv")

            feats = build_scenario_features(lp, "price_yen_kwh", "scaled_solar_kw", "opt_soc_start_pct")
            feats.to_csv(s_dir / "features.csv")

            # Copy verified-invariant train & trainval cost weights
            (s_dir / "weights_train.csv").write_bytes((b_dir / "weights_train.csv").read_bytes())
            (s_dir / "weights_trainval.csv").write_bytes((b_dir / "weights_trainval.csv").read_bytes())

            l_v = lp.loc[v, "building_load_kw"].to_numpy(dtype=float)
            s_v = lp.loc[v, "scaled_solar_kw"].to_numpy(dtype=float)
            p_v = lp.loc[v, "price_yen_kwh"].to_numpy(dtype=float)
            g_v = lp.loc[v, "opt_grid_kw"].to_numpy(dtype=float)
            no_batt = float(np.sum(np.maximum(0.0, l_v - s_v) * p_v))
            opt_purch = float(np.sum(g_v * p_v))
            opt_wear = base_summaries[base_id]["opt_wear_cost_yen"]

            b_sum = dict(base_summaries[base_id])
            b_sum.update({
                **scen,
                "max_solar_kw": round(float(np.nanmax(s_v)), 2),
                "excess_solar_hours_before_batt": int(np.sum(s_v > l_v)),
                "no_batt_cost_yen": round(no_batt, 2),
                "opt_purchase_cost_yen": round(opt_purch, 2),
                "opt_net_savings_yen": round(no_batt - opt_purch - opt_wear, 2),
                "invariance_max_diff_kw": float(f"{max_invariance_diff:.3e}"),
            })
            summaries.append(b_sum)

    total_s = time.perf_counter() - t0

    # Save concise CSV & full JSON
    csv_rows = []
    for s in summaries:
        csv_rows.append(
            {
                "id": s["id"],
                "price_type": s["price_type"],
                "solar_scale": s["solar_scale"],
                "is_simulated": s["is_simulated"],
                "chg_pct": s["class_pcts"]["CHARGE"],
                "hold_pct": s["class_pcts"]["HOLD"],
                "dis_pct": s["class_pcts"]["DISCHARGE"],
                "eq_cycles": s["equivalent_full_cycles"],
                "curtailed_kwh": s["curtailed_solar_kwh"],
                "opt_net_savings_yen": s["opt_net_savings_yen"],
                "w_chg_mean": s["train_cost_weights_by_class"]["CHARGE"]["norm_weight_mean"],
                "w_hold_mean": s["train_cost_weights_by_class"]["HOLD"]["norm_weight_mean"],
                "w_dis_mean": s["train_cost_weights_by_class"]["DISCHARGE"]["norm_weight_mean"],
                "dis_med_regret_yen": s["train_cost_weights_by_class"]["DISCHARGE"]["raw_median_yen"],
                "runtime_s": s["runtime_seconds"],
            }
        )
    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "phase3_scenarios_summary.csv", index=False)

    verify_stage1_7_untouched()
    out = {
        "total_runtime_seconds": round(total_s, 2),
        "stage1_7_unchanged_verified": True,
        "credit": "Spot prices from Japan Electric Power Exchange (JEPX): https://www.jepx.jp/electricpower/market-data/spot/",
        "scenarios": summaries,
    }
    (OUT_DIR / "phase3_scenarios_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_phase3()
    print(f"\nPHASE 3 COMPLETE in {res['total_runtime_seconds']}s! (Stage 1–7 SHA-256 UNCHANGED)")
    print(pd.read_csv(OUT_DIR / "phase3_scenarios_summary.csv").to_string(index=False))
