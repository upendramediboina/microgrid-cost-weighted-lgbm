"""Stage 5a: Compute counterfactual LP cost weights strictly on TRAINING data only.

For each training hour t with LP-optimal action a_t* and starting energy E_t*:
  1. Solve the H=48h LP starting from E_t* -> base economic cost J*(t) (purchase + wear).
  2. For each WRONG action a' != a_t* (CHARGE=0, HOLD=1, DISCHARGE=2):
       Force the realistic executed action power at hour 0 (matching src.evaluation.simulate_actions):
         - CHARGE:    c[0] = min(90 kW, (E_max - E_t*) / eta_c), d[0] = 0
         - HOLD:      c[0] = 0, d[0] = 0
         - DISCHARGE: d[0] = min(90 kW, (E_t* - E_min) * eta_d), c[0] = 0
       (Skip a' if forced power < deadband_kw, i.e., physically cannot execute at SOC boundary.)
       Re-solve the remaining H-1 hours optimally -> counterfactual cost J(t, a').
  3. Regret weight = min_{valid wrong a'} max(0, J(t, a') - J*(t)).
  4. Clip to [max(floor, p05), p95] and normalize so mean(sample_weight) == 1.0 (train only!).
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from src import config


def _solve_window_highs_fast(
    load_kw: np.ndarray,
    solar_kw: np.ndarray,
    tariff_yen_kwh: np.ndarray,
    valid_mask: np.ndarray,
    init_soc_frac: float,
    forced_action_t0: int | None = None,
    capacity_kwh: float = config.BATTERY_CAPACITY_KWH,
    max_power_kw: float = config.BATTERY_MAX_POWER_KW,
    soc_min_frac: float = config.BATTERY_SOC_MIN_FRAC,
    soc_max_frac: float = config.BATTERY_SOC_MAX_FRAC,
    eta_one_way: float = config.BATTERY_EFF_ONE_WAY,
    wear_cost: float = config.BATTERY_WEAR_COST_YEN_KWH,
    tie_eps: float = config.LP_TIE_BREAK_EPS_YEN_KWH,
    curtail_eps: float = config.LP_CURTAIL_EPS_YEN_KWH,
    deadband_kw: float = config.ACTION_HOLD_DEADBAND_KW,
) -> dict[str, Any]:
    """Fast scipy/HiGHS implementation of the exact Stage 2 PuLP LP (for 23k+ solves)."""
    H = len(load_kw)
    e_min = soc_min_frac * capacity_kwh
    e_max = soc_max_frac * capacity_kwh
    e_init = float(np.clip(init_soc_frac, soc_min_frac, soc_max_frac)) * capacity_kwh

    # Variable layout: [g_0..g_{H-1}, c_0..c_{H-1}, d_0..d_{H-1}, w_0..w_{H-1}, e_0..e_{H-1}]
    n_var = 5 * H
    ig, ic, id_, iw, ie = 0, H, 2 * H, 3 * H, 4 * H

    obj = np.zeros(n_var)
    t_idx = np.arange(H)
    tie_c = tie_eps * (H - t_idx) / H
    tie_d = tie_eps * (t_idx + 1) / H

    vm = valid_mask.astype(bool)
    obj[ig + t_idx[vm]] = tariff_yen_kwh[vm]
    obj[ic + t_idx[vm]] = wear_cost + tie_c[vm]
    obj[id_ + t_idx[vm]] = wear_cost + tie_d[vm]
    obj[iw + t_idx[vm]] = curtail_eps

    # Variable bounds
    lb = np.zeros(n_var)
    ub = np.full(n_var, np.inf)
    ub[ic:ic + H] = max_power_kw
    ub[id_:id_ + H] = max_power_kw
    lb[ie:ie + H] = e_min
    ub[ie:ie + H] = e_max

    # Maintenance gaps: force g=c=d=w=0
    gap_idx = t_idx[~vm]
    if len(gap_idx) > 0:
        ub[ig + gap_idx] = 0.0
        ub[ic + gap_idx] = 0.0
        ub[id_ + gap_idx] = 0.0
        ub[iw + gap_idx] = 0.0

    # Forced action at t=0 (matches exact simulator power execution)
    if forced_action_t0 is not None:
        if forced_action_t0 == 0:  # CHARGE
            c_force = min(max_power_kw, max(0.0, (e_max - e_init) / eta_one_way))
            if c_force < deadband_kw:
                return {"feasible": False, "reason": "soc_near_max"}
            lb[ic] = c_force
            ub[ic] = c_force
            ub[id_] = 0.0
        elif forced_action_t0 == 2:  # DISCHARGE
            d_force = min(max_power_kw, max(0.0, (e_init - e_min) * eta_one_way))
            if d_force < deadband_kw:
                return {"feasible": False, "reason": "soc_near_min"}
            lb[id_] = d_force
            ub[id_] = d_force
            ub[ic] = 0.0
        elif forced_action_t0 == 1:  # HOLD
            ub[ic] = 0.0
            ub[id_] = 0.0
        else:
            raise ValueError(f"Unknown action id: {forced_action_t0}")

    # Equality constraints:
    #   Row 0..H-1   : g_t - c_t + d_t - w_t = load_t - solar_t (valid) else 0
    #   Row H..2H-1  : e_t - e_{t-1} - eta*c_t + (1/eta)*d_t = 0 (e_{-1} = e_init)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_eq = np.zeros(2 * H)

    inv_eta = 1.0 / eta_one_way
    for t in range(H):
        if vm[t]:
            rows.extend([t, t, t, t])
            cols.extend([ig + t, ic + t, id_ + t, iw + t])
            vals.extend([1.0, -1.0, 1.0, -1.0])
            b_eq[t] = float(load_kw[t] - solar_kw[t])

        r_soc = H + t
        rows.extend([r_soc, r_soc, r_soc])
        cols.extend([ie + t, ic + t, id_ + t])
        vals.extend([1.0, -eta_one_way, inv_eta])
        if t == 0:
            b_eq[r_soc] = e_init
        else:
            rows.append(r_soc)
            cols.append(ie + t - 1)
            vals.append(-1.0)

    A_eq = csc_matrix((vals, (rows, cols)), shape=(2 * H, n_var))
    bounds = list(zip(lb, ub))
    res = linprog(obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return {"feasible": False, "reason": res.message}

    x = res.x
    g_val = x[ig:ig + H]
    c_val = x[ic:ic + H]
    d_val = x[id_:id_ + H]
    econ_cost = float(np.sum(tariff_yen_kwh[vm] * g_val[vm]) + np.sum(wear_cost * (c_val[vm] + d_val[vm])))
    return {
        "feasible": True,
        "econ_cost_yen": econ_cost,
        "obj_value": float(res.fun),
        "battery_kw": d_val - c_val,
    }


def compute_train_cost_weights(
    horizon_hours: int = config.LP_HORIZON_HOURS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute clipped, normalized counterfactual LP cost weights for TRAINING rows only."""
    config.STAGE5_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
    y_train = pd.read_csv(config.SPLITS_DIR / "y_train.csv", index_col="timestamp", parse_dates=True)

    # Guardrail: ensure we ONLY ever compute cost weights inside train date bounds
    assert y_train.index.max() <= pd.Timestamp(config.TRAIN_END), "Cost weights must use training data ONLY!"

    load_arr = full_df["building_load_kw"].to_numpy(dtype=float)
    solar_arr = full_df["solar_kw"].to_numpy(dtype=float)
    tariff_arr = full_df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (full_df["is_valid_label"].to_numpy(dtype=int) == 1)
    soc_start_arr = full_df["opt_soc_start_pct"].to_numpy(dtype=float) / 100.0
    n_total = len(full_df)

    idx_to_pos = {ts: i for i, ts in enumerate(full_df.index)}
    t0_wall = time.perf_counter()

    records = []
    for ts, row in y_train.iterrows():
        pos = idx_to_pos[ts]
        opt_act = int(row["action_id"])
        end_win = min(pos + horizon_hours, n_total)
        # Note: strictly cap horizon inside train end so NO future val/test data leaks into train weights!
        # Wait: checking prompt — "training data only", so clip window end to train end!
        train_end_pos = idx_to_pos[pd.Timestamp(config.TRAIN_END)] + 1
        end_win = min(end_win, train_end_pos)

        l_win = load_arr[pos:end_win]
        s_win = solar_arr[pos:end_win]
        p_win = tariff_arr[pos:end_win]
        v_win = valid_arr[pos:end_win]
        e0_frac = float(soc_start_arr[pos])

        base = _solve_window_highs_fast(l_win, s_win, p_win, v_win, e0_frac, forced_action_t0=None)
        assert base["feasible"], f"Base LP infeasible at {ts}"
        base_cost = base["econ_cost_yen"]

        wrong_regrets: dict[int, float | None] = {}
        for alt in (0, 1, 2):
            if alt == opt_act:
                continue
            alt_sol = _solve_window_highs_fast(l_win, s_win, p_win, v_win, e0_frac, forced_action_t0=alt)
            if alt_sol["feasible"]:
                wrong_regrets[alt] = max(0.0, alt_sol["econ_cost_yen"] - base_cost)
            else:
                wrong_regrets[alt] = None

        feasible_regs = [v for v in wrong_regrets.values() if v is not None]
        # Best WRONG action = smallest extra cost among feasible wrong actions
        raw_regret = float(min(feasible_regs)) if feasible_regs else 0.0
        max_regret = float(max(feasible_regs)) if feasible_regs else 0.0

        records.append(
            {
                "timestamp": ts,
                "action_id": opt_act,
                "action": config.ID_TO_ACTION[opt_act],
                "regret_best_wrong_yen": raw_regret,
                "regret_worst_wrong_yen": max_regret,
                "n_feasible_wrong_actions": len(feasible_regs),
                "regret_charge_yen": wrong_regrets.get(0, np.nan),
                "regret_hold_yen": wrong_regrets.get(1, np.nan),
                "regret_discharge_yen": wrong_regrets.get(2, np.nan),
            }
        )

    elapsed = time.perf_counter() - t0_wall
    wdf = pd.DataFrame(records).set_index("timestamp")

    # Clip strictly on training data and normalize to mean = 1.0
    raw = wdf["regret_best_wrong_yen"].to_numpy(dtype=float)
    q_low = float(np.quantile(raw, config.COST_WEIGHT_CLIP_LOW_Q))
    q_high = float(np.quantile(raw, config.COST_WEIGHT_CLIP_HIGH_Q))
    clip_low = max(config.COST_WEIGHT_MIN_FLOOR, q_low)
    clip_high = max(clip_low, q_high)

    clipped = np.clip(raw, clip_low, clip_high)
    normalized = clipped / float(np.mean(clipped))

    wdf["cost_weight_clipped"] = clipped
    wdf["cost_weight"] = normalized

    by_class = {}
    for cid, cname in enumerate(config.ACTION_NAMES):
        sub = wdf.loc[wdf["action_id"] == cid]
        by_class[cname] = {
            "count": int(len(sub)),
            "raw_mean_yen": round(float(sub["regret_best_wrong_yen"].mean()), 2),
            "raw_median_yen": round(float(sub["regret_best_wrong_yen"].median()), 2),
            "raw_p95_yen": round(float(sub["regret_best_wrong_yen"].quantile(0.95)), 2),
            "norm_mean": round(float(sub["cost_weight"].mean()), 4),
            "norm_min": round(float(sub["cost_weight"].min()), 4),
            "norm_max": round(float(sub["cost_weight"].max()), 4),
        }

    audit = {
        "runtime_seconds": round(elapsed, 2),
        "n_train_rows": int(len(wdf)),
        "strictly_train_only": True,
        "window_capped_at_train_end": config.TRAIN_END,
        "date_start": wdf.index.min().strftime("%Y-%m-%d %H:%M"),
        "date_end": wdf.index.max().strftime("%Y-%m-%d %H:%M"),
        "raw_regret_stats_yen": {
            "min": round(float(raw.min()), 4),
            "p05": round(q_low, 4),
            "median": round(float(np.median(raw)), 4),
            "mean": round(float(raw.mean()), 4),
            "p95": round(q_high, 4),
            "max": round(float(raw.max()), 4),
        },
        "clip_low_yen": round(clip_low, 4),
        "clip_high_yen": round(clip_high, 4),
        "normalized_weight_stats": {
            "mean": round(float(normalized.mean()), 6),
            "std": round(float(normalized.std()), 4),
            "min": round(float(normalized.min()), 4),
            "max": round(float(normalized.max()), 4),
        },
        "by_class": by_class,
    }

    wdf.to_csv(config.STAGE5_COST_WEIGHTS_CSV)
    config.STAGE5_COST_WEIGHTS_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return wdf, audit


if __name__ == "__main__":
    wdf_out, audit_out = compute_train_cost_weights()
    print("STAGE 5a COST WEIGHTS COMPLETE!")
    print(json.dumps(audit_out, indent=2))
