"""Stage 2: Generate optimal battery action labels via rolling 48-hour PuLP LP."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp

from src import config


def _get_solver() -> Any:
    """Return the fastest available LP solver wired into PuLP (HiGHS preferred)."""
    if "HiGHS" in pulp.listSolvers(onlyAvailable=True):
        return pulp.HiGHS(msg=False)
    avail = pulp.listSolvers(onlyAvailable=True)
    if avail:
        return pulp.getSolver(avail[0], msg=False)
    raise RuntimeError("No LP solver available for PuLP. Install highspy (pip install highspy).")


def solve_window_lp(
    load_kw: np.ndarray,
    solar_kw: np.ndarray,
    tariff_yen_kwh: np.ndarray,
    valid_mask: np.ndarray,
    init_soc_frac: float,
    capacity_kwh: float = config.BATTERY_CAPACITY_KWH,
    max_power_kw: float = config.BATTERY_MAX_POWER_KW,
    soc_min_frac: float = config.BATTERY_SOC_MIN_FRAC,
    soc_max_frac: float = config.BATTERY_SOC_MAX_FRAC,
    eta_one_way: float = config.BATTERY_EFF_ONE_WAY,
    wear_cost: float = config.BATTERY_WEAR_COST_YEN_KWH,
    tie_eps: float = config.LP_TIE_BREAK_EPS_YEN_KWH,
    curtail_eps: float = config.LP_CURTAIL_EPS_YEN_KWH,
    forced_action_t0: str | None = None,
    deadband_kw: float = config.ACTION_HOLD_DEADBAND_KW,
    reverse_add_order: bool = False,
    solver: Any | None = None,
) -> dict[str, Any]:
    """Solve a single H-hour microgrid dispatch LP using PuLP.

    Sign convention (consistent with Stage 1):
      - opt_charge_kw >= 0    : power drawn from AC bus INTO battery
      - opt_discharge_kw >= 0 : power delivered FROM battery INTO AC bus
      - opt_battery_kw = opt_discharge_kw - opt_charge_kw (+discharge, -charge)

    Assumptions:
      - 1-hour time steps (kW == kWh/h)
      - 95% one-way charge efficiency, 95% one-way discharge efficiency (90.25% round-trip)
      - No selling electricity back to grid (grid_kw >= 0)
      - Excess solar is curtailed/wasted (curtail_kw >= 0)
      - Linear battery wear cost on throughput (wear_cost * (charge + discharge))
      - Deterministic tie-breaking: tiny time-varying bias encourages charging
        as late as possible and discharging as early as possible among equal-cost hours.
      - Maintenance gap hours (valid_mask[t] == False) hold battery idle (c=d=0) and carry SOC.
    """
    H = len(load_kw)
    e_min = soc_min_frac * capacity_kwh
    e_max = soc_max_frac * capacity_kwh
    e_init = float(np.clip(init_soc_frac, soc_min_frac, soc_max_frac)) * capacity_kwh

    prob = pulp.LpProblem("Microgrid_Rolling_LP", pulp.LpMinimize)

    g = [prob.add_variable(f"g_{t}", lowBound=0.0) for t in range(H)]
    c = [prob.add_variable(f"c_{t}", lowBound=0.0, upBound=max_power_kw) for t in range(H)]
    d = [prob.add_variable(f"d_{t}", lowBound=0.0, upBound=max_power_kw) for t in range(H)]
    w = [prob.add_variable(f"w_{t}", lowBound=0.0) for t in range(H)]
    e = [prob.add_variable(f"e_{t}", lowBound=e_min, upBound=e_max) for t in range(H)]

    # Objective: purchase cost + wear cost + deterministic tie-break + tiny curtailment penalty
    obj_terms = []
    for t in range(H):
        if valid_mask[t]:
            tie_c = tie_eps * (H - t) / H   # charge as late as possible on ties
            tie_d = tie_eps * (t + 1) / H   # discharge as early as possible on ties
            obj_terms.append(float(tariff_yen_kwh[t]) * g[t])
            obj_terms.append((wear_cost + tie_c) * c[t])
            obj_terms.append((wear_cost + tie_d) * d[t])
            obj_terms.append(curtail_eps * w[t])
    prob += pulp.lpSum(obj_terms), "Total_Cost"

    t_iter = reversed(range(H)) if reverse_add_order else range(H)
    for t in t_iter:
        if valid_mask[t]:
            prob += g[t] + float(solar_kw[t]) + d[t] == float(load_kw[t]) + c[t] + w[t], f"Balance_{t}"
        else:
            # Maintenance gap: hold battery idle, carry energy across
            prob += g[t] == 0.0, f"GapG_{t}"
            prob += c[t] == 0.0, f"GapC_{t}"
            prob += d[t] == 0.0, f"GapD_{t}"
            prob += w[t] == 0.0, f"GapW_{t}"

        e_prev = e_init if t == 0 else e[t - 1]
        prob += e[t] == e_prev + eta_one_way * c[t] - (1.0 / eta_one_way) * d[t], f"SOC_{t}"

    # Optional forced action at t=0 (used in Stage 5 for counterfactual cost weights)
    if forced_action_t0 is not None:
        if not valid_mask[0]:
            raise ValueError("Cannot force action on an invalid/maintenance-gap hour.")
        if forced_action_t0 == "CHARGE":
            prob += d[0] == 0.0, "ForceCharge_noD"
            prob += c[0] >= deadband_kw, "ForceCharge_minC"
        elif forced_action_t0 == "DISCHARGE":
            prob += c[0] == 0.0, "ForceDischarge_noC"
            prob += d[0] >= deadband_kw, "ForceDischarge_minD"
        elif forced_action_t0 == "HOLD":
            prob += c[0] == 0.0, "ForceHold_noC"
            prob += d[0] == 0.0, "ForceHold_noD"
        else:
            raise ValueError(f"Unknown forced_action_t0: {forced_action_t0}")

    slv = solver if solver is not None else _get_solver()
    stats = prob.solve(slv)
    if stats.status != pulp.LpSolveStatus.Optimal:
        return {"status": str(stats.status_str), "feasible": False}
    status = str(stats.status_str)

    g_val = np.array([float(pulp.value(v) or 0.0) for v in g])
    c_val = np.array([float(pulp.value(v) or 0.0) for v in c])
    d_val = np.array([float(pulp.value(v) or 0.0) for v in d])
    w_val = np.array([float(pulp.value(v) or 0.0) for v in w])
    e_val = np.array([float(pulp.value(v) or 0.0) for v in e])

    return {
        "status": status,
        "feasible": True,
        "obj_value": float(pulp.value(prob.objective)),
        "grid_kw": g_val,
        "charge_kw": c_val,
        "discharge_kw": d_val,
        "curtail_kw": w_val,
        "energy_end_kwh": e_val,
        "soc_end_frac": e_val / capacity_kwh,
        "soc_start_frac": np.concatenate(([e_init / capacity_kwh], e_val[:-1] / capacity_kwh)),
        "battery_kw": d_val - c_val,
    }


def label_from_power(
    battery_kw: np.ndarray,
    valid_mask: np.ndarray,
    deadband_kw: float = config.ACTION_HOLD_DEADBAND_KW,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert optimal net battery power (+discharge, -charge) to discrete actions."""
    actions = np.full(len(battery_kw), "", dtype=object)
    action_ids = np.full(len(battery_kw), -1, dtype=int)
    for i in range(len(battery_kw)):
        if not valid_mask[i]:
            actions[i] = ""
            action_ids[i] = -1
        elif battery_kw[i] <= -deadband_kw:
            actions[i] = "CHARGE"
            action_ids[i] = config.ACTION_TO_ID["CHARGE"]
        elif battery_kw[i] >= deadband_kw:
            actions[i] = "DISCHARGE"
            action_ids[i] = config.ACTION_TO_ID["DISCHARGE"]
        else:
            actions[i] = "HOLD"
            action_ids[i] = config.ACTION_TO_ID["HOLD"]
    return actions, action_ids


def run_rolling_lp(
    df: pd.DataFrame,
    horizon_hours: int = config.LP_HORIZON_HOURS,
    apply_hours: int = config.LP_APPLY_HOURS,
    init_soc_frac: float | None = None,
    tie_eps: float = config.LP_TIE_BREAK_EPS_YEN_KWH,
    wear_cost: float = config.BATTERY_WEAR_COST_YEN_KWH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run rolling 48-hour LP applying first 24 hours each step across the dataset."""
    n = len(df)
    load_arr = df["building_load_kw"].to_numpy(dtype=float)
    solar_arr = df["solar_kw"].to_numpy(dtype=float)
    tariff_arr = df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (~np.isnan(load_arr)) & (~np.isnan(solar_arr)) & (~np.isnan(tariff_arr))

    if init_soc_frac is None:
        raw_first_soc = float(df["battery_soc_pct"].dropna().iloc[0]) / 100.0
        init_soc_frac = float(np.clip(raw_first_soc, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC))

    solver = _get_solver()

    opt_grid = np.zeros(n)
    opt_charge = np.zeros(n)
    opt_discharge = np.zeros(n)
    opt_curtail = np.zeros(n)
    opt_soc_start = np.zeros(n)
    opt_soc_end = np.zeros(n)

    curr_soc = init_soc_frac
    n_windows = 0
    t0_wall = time.perf_counter()

    for start in range(0, n, apply_hours):
        end_win = min(start + horizon_hours, n)
        end_apply = min(start + apply_hours, n)
        k_apply = end_apply - start

        sol = solve_window_lp(
            load_kw=load_arr[start:end_win],
            solar_kw=solar_arr[start:end_win],
            tariff_yen_kwh=tariff_arr[start:end_win],
            valid_mask=valid_arr[start:end_win],
            init_soc_frac=curr_soc,
            wear_cost=wear_cost,
            tie_eps=tie_eps,
            solver=solver,
        )
        if not sol["feasible"]:
            raise RuntimeError(f"LP infeasible at window starting {df.index[start]}: {sol['status']}")

        opt_grid[start:end_apply] = sol["grid_kw"][:k_apply]
        opt_charge[start:end_apply] = sol["charge_kw"][:k_apply]
        opt_discharge[start:end_apply] = sol["discharge_kw"][:k_apply]
        opt_curtail[start:end_apply] = sol["curtail_kw"][:k_apply]
        opt_soc_start[start:end_apply] = sol["soc_start_frac"][:k_apply]
        opt_soc_end[start:end_apply] = sol["soc_end_frac"][:k_apply]

        curr_soc = float(sol["soc_end_frac"][k_apply - 1])
        n_windows += 1

    elapsed_s = time.perf_counter() - t0_wall
    opt_batt = opt_discharge - opt_charge
    actions, action_ids = label_from_power(opt_batt, valid_arr)

    # Assemble labeled DataFrame (preserving Stage 1 columns + adding Stage 2 LP outputs)
    out = df.copy()
    out["is_valid_label"] = valid_arr.astype(int)
    out["opt_grid_kw"] = np.where(valid_arr, opt_grid, np.nan)
    out["opt_charge_kw"] = np.where(valid_arr, opt_charge, np.nan)
    out["opt_discharge_kw"] = np.where(valid_arr, opt_discharge, np.nan)
    out["opt_curtail_kw"] = np.where(valid_arr, opt_curtail, np.nan)
    out["opt_battery_kw"] = np.where(valid_arr, opt_batt, np.nan)
    out["opt_soc_start_pct"] = opt_soc_start * 100.0
    out["opt_soc_end_pct"] = opt_soc_end * 100.0
    out["opt_purchase_cost_yen"] = np.where(valid_arr, opt_grid * tariff_arr, np.nan)
    out["opt_wear_cost_yen"] = np.where(valid_arr, wear_cost * (opt_charge + opt_discharge), np.nan)
    no_batt_grid = np.maximum(0.0, load_arr - solar_arr)
    out["no_batt_cost_yen"] = np.where(valid_arr, no_batt_grid * tariff_arr, np.nan)
    out["action"] = np.where(valid_arr, actions, np.nan)
    out["action_id"] = action_ids

    # Physical & numerical verification checks across entire timeline
    v = valid_arr
    bal_resid = np.abs(
        (opt_grid[v] + solar_arr[v] + opt_discharge[v])
        - (load_arr[v] + opt_charge[v] + opt_curtail[v])
    )
    e_start = opt_soc_start * config.BATTERY_CAPACITY_KWH
    e_end = opt_soc_end * config.BATTERY_CAPACITY_KWH
    soc_resid = np.abs(
        e_end - (e_start + config.BATTERY_EFF_ONE_WAY * opt_charge - opt_discharge / config.BATTERY_EFF_ONE_WAY)
    )
    soc_continuity_resid = np.abs(opt_soc_start[1:] - opt_soc_end[:-1])
    simul_cd = np.minimum(opt_charge[v], opt_discharge[v])

    # Class counts
    valid_actions = pd.Series(actions[v])
    counts = valid_actions.value_counts().reindex(config.ACTION_NAMES, fill_value=0).to_dict()
    pcts = {k: round(100.0 * val / int(v.sum()), 2) for k, val in counts.items()}

    # Tie-breaker determinism check on a sample flat-tariff 48h window
    s_idx = 240  # Jan 11, 2015 (Sunday + Monday)
    sol_fwd = solve_window_lp(
        load_arr[s_idx:s_idx + 48], solar_arr[s_idx:s_idx + 48], tariff_arr[s_idx:s_idx + 48],
        valid_arr[s_idx:s_idx + 48], init_soc_frac=0.6, wear_cost=wear_cost, tie_eps=tie_eps,
        reverse_add_order=False, solver=solver,
    )
    sol_rev = solve_window_lp(
        load_arr[s_idx:s_idx + 48], solar_arr[s_idx:s_idx + 48], tariff_arr[s_idx:s_idx + 48],
        valid_arr[s_idx:s_idx + 48], init_soc_frac=0.6, wear_cost=wear_cost, tie_eps=tie_eps,
        reverse_add_order=True, solver=solver,
    )
    act_fwd, _ = label_from_power(sol_fwd["battery_kw"], valid_arr[s_idx:s_idx + 48])
    act_rev, _ = label_from_power(sol_rev["battery_kw"], valid_arr[s_idx:s_idx + 48])
    tie_max_diff_kw = float(np.max(np.abs(sol_fwd["battery_kw"] - sol_rev["battery_kw"])))
    tie_actions_identical = bool(np.array_equal(act_fwd, act_rev))

    # Costs summary
    total_no_batt = float(np.nansum(out["no_batt_cost_yen"]))
    total_opt_purchase = float(np.nansum(out["opt_purchase_cost_yen"]))
    total_opt_wear = float(np.nansum(out["opt_wear_cost_yen"]))
    savings_purchase = total_no_batt - total_opt_purchase
    savings_net = total_no_batt - (total_opt_purchase + total_opt_wear)

    # Full-battery equivalent cycles
    throughput_kwh = float(np.sum(opt_charge[v] + opt_discharge[v]))
    equiv_cycles = throughput_kwh / (2.0 * config.BATTERY_CAPACITY_KWH)

    # Class counts by hour of day
    by_hour = (
        out.loc[out["is_valid_label"] == 1]
        .groupby(out.loc[out["is_valid_label"] == 1].index.hour)["action"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=config.ACTION_NAMES, fill_value=0)
        .to_dict(orient="index")
    )

    # Class counts by split (Stage 4 preview — purely descriptive label counts, NO tuning!)
    split_counts = {}
    for sname, s0, s1 in [
        ("train", config.TRAIN_START, config.TRAIN_END),
        ("val", config.VAL_START, config.VAL_END),
        ("test", config.TEST_START, config.TEST_END),
    ]:
        sub = out.loc[s0:s1]
        sub_v = sub.loc[sub["is_valid_label"] == 1, "action"]
        split_counts[sname] = {
            "total_rows": int(len(sub)),
            "valid_rows": int(len(sub_v)),
            "maintenance_gap_rows": int(len(sub) - len(sub_v)),
            "counts": sub_v.value_counts().reindex(config.ACTION_NAMES, fill_value=0).to_dict(),
        }

    # Check actual historical operation cost for reference (valid hours only)
    hist_cost_yen = float(np.nansum(out.loc[v, "grid_purchase_kw"] * out.loc[v, "tariff_yen_kwh"]))

    audit = {
        "solver": str(type(solver).__name__),
        "runtime_seconds": round(elapsed_s, 2),
        "n_rolling_windows": n_windows,
        "assumptions": {
            "horizon_hours": horizon_hours,
            "apply_hours": apply_hours,
            "battery_capacity_kwh": config.BATTERY_CAPACITY_KWH,
            "max_power_kw": config.BATTERY_MAX_POWER_KW,
            "soc_min_pct": config.BATTERY_SOC_MIN_PCT,
            "soc_max_pct": config.BATTERY_SOC_MAX_PCT,
            "init_soc_pct": round(init_soc_frac * 100.0, 2),
            "charge_efficiency": config.BATTERY_EFF_ONE_WAY,
            "discharge_efficiency": config.BATTERY_EFF_ONE_WAY,
            "round_trip_efficiency": round(config.BATTERY_EFF_ONE_WAY ** 2, 4),
            "grid_export_allowed": False,
            "excess_solar_policy": "curtailed (wasted)",
            "wear_cost_yen_per_kwh_throughput": wear_cost,
            "tie_break_eps_yen_per_kwh": tie_eps,
            "tie_break_rule": "charge as late as possible, discharge as early as possible on equal-cost ties",
            "hold_deadband_kw": config.ACTION_HOLD_DEADBAND_KW,
            "maintenance_gap_policy": "hold idle (c=d=0), carry SOC across, exclude 36 h from labels",
        },
        "total_hours": int(n),
        "valid_label_hours": int(v.sum()),
        "maintenance_gap_hours": int((~v).sum()),
        "class_counts": counts,
        "class_percentages": pcts,
        "split_label_summary": split_counts,
        "checks": {
            "max_power_balance_residual_kw": float(f"{bal_resid.max():.3e}"),
            "max_soc_dynamics_residual_kwh": float(f"{soc_resid.max():.3e}"),
            "max_soc_continuity_residual_pct": float(f"{(soc_continuity_resid * 100).max():.3e}"),
            "max_simultaneous_charge_discharge_kw": float(f"{simul_cd.max():.3e}"),
            "min_opt_soc_pct": round(float(min(opt_soc_start.min(), opt_soc_end.min()) * 100.0), 4),
            "max_opt_soc_pct": round(float(max(opt_soc_start.max(), opt_soc_end.max()) * 100.0), 4),
            "max_opt_charge_kw": round(float(opt_charge.max()), 4),
            "max_opt_discharge_kw": round(float(opt_discharge.max()), 4),
            "total_curtailed_solar_kwh": round(float(opt_curtail.sum()), 4),
            "tie_break_reverse_order_identical_actions": tie_actions_identical,
            "tie_break_reverse_order_max_diff_kw": float(f"{tie_max_diff_kw:.3e}"),
        },
        "economics_full_dataset": {
            "no_battery_purchase_cost_yen": round(total_no_batt, 2),
            "historical_actual_purchase_cost_yen": round(hist_cost_yen, 2),
            "lp_oracle_purchase_cost_yen": round(total_opt_purchase, 2),
            "lp_oracle_wear_cost_yen": round(total_opt_wear, 2),
            "purchase_savings_vs_no_batt_yen": round(savings_purchase, 2),
            "net_savings_after_wear_yen": round(savings_net, 2),
            "savings_vs_historical_yen": round(hist_cost_yen - total_opt_purchase, 2),
            "total_throughput_kwh": round(throughput_kwh, 2),
            "equivalent_full_cycles": round(equiv_cycles, 1),
        },
        "class_counts_by_hour": by_hour,
    }
    return out, audit


def make_diagnostic_plot(df: pd.DataFrame, out_path: Path = config.STAGE2_PLOT_PNG) -> None:
    """Create a 4-panel Stage 2 diagnostic visualization."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

    # Panel 1: Sample summer week (Jul 18-24, 2016) optimal battery action, SOC & tariff
    ax = axes[0, 0]
    wk = df.loc["2016-07-18":"2016-07-24"]
    ax.fill_between(wk.index, wk["opt_battery_kw"], 0, where=wk["opt_battery_kw"] > 0, color="#d62728", alpha=0.55, label="Discharge (+kW)")
    ax.fill_between(wk.index, wk["opt_battery_kw"], 0, where=wk["opt_battery_kw"] < 0, color="#1f77b4", alpha=0.55, label="Charge (−kW)")
    ax.set_ylabel("Optimal Battery Power (kW)")
    ax.set_title("Rolling LP Dispatch — Summer Week (Jul 2016)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(wk.index, wk["tariff_yen_kwh"], color="#222222", lw=1.2, ls="--", label="Tariff (¥/kWh)")
    ax2.set_ylabel("Tariff (¥/kWh)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    # Panel 2: Action distribution by hour of day
    ax = axes[0, 1]
    valid_df = df.loc[df["is_valid_label"] == 1]
    hr_ct = (
        valid_df.groupby(valid_df.index.hour)["action"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reindex(columns=config.ACTION_NAMES, fill_value=0)
        * 100.0
    )
    ax.bar(hr_ct.index, hr_ct["CHARGE"], color="#1f77b4", label="CHARGE")
    ax.bar(hr_ct.index, hr_ct["HOLD"], bottom=hr_ct["CHARGE"], color="#bdbdbd", label="HOLD")
    ax.bar(hr_ct.index, hr_ct["DISCHARGE"], bottom=hr_ct["CHARGE"] + hr_ct["HOLD"], color="#d62728", label="DISCHARGE")
    ax.set_title("Optimal Action Share by Hour of Day (%)")
    ax.set_xlabel("Hour of day (JST)")
    ax.set_ylabel("Share of hours (%)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: Monthly purchase-cost savings vs no-battery baseline
    ax = axes[1, 0]
    m_sav = (valid_df["no_batt_cost_yen"] - valid_df["opt_purchase_cost_yen"]).resample("ME").sum() / 1000.0
    ax.bar(m_sav.index.strftime("%Y-%m"), m_sav.values, color="#2ca02c", alpha=0.85)
    ax.set_title("Monthly Electricity Cost Savings (LP vs No-Battery)")
    ax.set_ylabel("Savings (thousand ¥)")
    tick_idx = np.linspace(0, len(m_sav) - 1, 8, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([m_sav.index[i].strftime("%Y-%m") for i in tick_idx], rotation=30, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Optimal SOC distribution
    ax = axes[1, 1]
    ax.hist(valid_df["opt_soc_start_pct"], bins=30, color="#9467bd", alpha=0.8, edgecolor="white")
    ax.axvline(config.BATTERY_SOC_MIN_PCT, color="#d62728", ls="--", lw=1.3, label="SOC min (30%)")
    ax.axvline(config.BATTERY_SOC_MAX_PCT, color="#1f77b4", ls="--", lw=1.3, label="SOC max (95%)")
    ax.set_title("Optimal SOC (Start of Hour) Distribution")
    ax.set_xlabel("SOC (%)")
    ax.set_ylabel("Hours")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_stage2() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Stage 1 cleaned data, generate LP labels, save outputs and plots."""
    config.STAGE2_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)

    labeled_df, audit = run_rolling_lp(df)
    labeled_df.to_csv(config.STAGE2_LABELS_CSV)
    config.STAGE2_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    make_diagnostic_plot(labeled_df)
    return labeled_df, audit


if __name__ == "__main__":
    labeled, audit_out = run_stage2()
    print("STAGE 2 COMPLETE!")
    print(f"Saved labels CSV:      {config.STAGE2_LABELS_CSV} ({labeled.shape})")
    print(f"Saved audit JSON:      {config.STAGE2_AUDIT_JSON}")
    print(f"Saved diagnostic plot: {config.STAGE2_PLOT_PNG}")
    # Print concise audit (without huge hourly dict)
    summary = {k: v for k, v in audit_out.items() if k != "class_counts_by_hour"}
    print("\n--- STAGE 2 AUDIT SUMMARY ---")
    print(json.dumps(summary, indent=2))
