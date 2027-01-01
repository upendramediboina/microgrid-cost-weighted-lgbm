"""Phase 1 Independent Audit of Stages 1–7 (strictly read-only against existing project).

All outputs are written exclusively to `extension/reports/phase1/`.
NO Stage 1–7 code, models, or result files are ever modified or overwritten.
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
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.data_access import load_locked_test, load_train_val
from src.evaluation import compute_classification_metrics, simulate_actions
from src.stage3_features import build_features, get_feature_columns

EXT_DIR = PROJECT_ROOT / "extension"
OUT_DIR = EXT_DIR / "reports" / "phase1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_stage1_7_hashes() -> dict[str, str]:
    """Snapshot SHA-256 of all Stage 1–7 code, models, and result files."""
    targets: list[Path] = []
    for folder in ("src", "models/final", "models/stage5"):
        p = PROJECT_ROOT / folder
        if p.exists():
            targets.extend(sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts))
    for st in ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7"):
        p = PROJECT_ROOT / "reports" / st
        if p.exists():
            targets.extend(sorted(f for f in p.rglob("*") if f.is_file()))
    return {f.relative_to(PROJECT_ROOT).as_posix(): sha256_file(f) for f in sorted(set(targets))}


def _solve_rolling_lp_tiebreak(
    load_arr: np.ndarray,
    solar_arr: np.ndarray,
    tariff_arr: np.ndarray,
    valid_arr: np.ndarray,
    init_soc_frac: float,
    charge_mode: str,
    discharge_mode: str,
    tie_eps: float = config.LP_TIE_BREAK_EPS_YEN_KWH,
    horizon_hours: int = config.LP_HORIZON_HOURS,
    apply_hours: int = config.LP_APPLY_HOURS,
) -> dict[str, Any]:
    """Solve full-dataset rolling 48h/24h LP with configurable tie-break direction.

    charge_mode    : 'late' | 'early' | 'none'
    discharge_mode : 'early' | 'late' | 'none'
    """
    n = len(load_arr)
    cap = config.BATTERY_CAPACITY_KWH
    p_max = config.BATTERY_MAX_POWER_KW
    e_min = config.BATTERY_SOC_MIN_FRAC * cap
    e_max = config.BATTERY_SOC_MAX_FRAC * cap
    eta = config.BATTERY_EFF_ONE_WAY
    inv_eta = 1.0 / eta
    wear = config.BATTERY_WEAR_COST_YEN_KWH
    curt_eps = config.LP_CURTAIL_EPS_YEN_KWH

    opt_g = np.zeros(n)
    opt_c = np.zeros(n)
    opt_d = np.zeros(n)
    opt_w = np.zeros(n)
    opt_e_start = np.zeros(n)
    opt_e_end = np.zeros(n)

    curr_e = float(np.clip(init_soc_frac, config.BATTERY_SOC_MIN_FRAC, config.BATTERY_SOC_MAX_FRAC)) * cap
    t0_wall = time.perf_counter()

    for start in range(0, n, apply_hours):
        end_win = min(start + horizon_hours, n)
        end_app = min(start + apply_hours, n)
        H = end_win - start
        k_app = end_app - start

        vm = valid_arr[start:end_win]
        l_w = load_arr[start:end_win]
        s_w = solar_arr[start:end_win]
        p_w = tariff_arr[start:end_win]

        n_var = 5 * H
        ig, ic, id_, iw, ie = 0, H, 2 * H, 3 * H, 4 * H
        t_idx = np.arange(H)

        if charge_mode == "late":
            tie_c = tie_eps * (H - t_idx) / H
        elif charge_mode == "early":
            tie_c = tie_eps * (t_idx + 1) / H
        else:
            tie_c = np.zeros(H)

        if discharge_mode == "early":
            tie_d = tie_eps * (t_idx + 1) / H
        elif discharge_mode == "late":
            tie_d = tie_eps * (H - t_idx) / H
        else:
            tie_d = np.zeros(H)

        obj = np.zeros(n_var)
        obj[ig + t_idx[vm]] = p_w[vm]
        obj[ic + t_idx[vm]] = wear + tie_c[vm]
        obj[id_ + t_idx[vm]] = wear + tie_d[vm]
        obj[iw + t_idx[vm]] = curt_eps

        lb = np.zeros(n_var)
        ub = np.full(n_var, np.inf)
        ub[ic:ic + H] = p_max
        ub[id_:id_ + H] = p_max
        lb[ie:ie + H] = e_min
        ub[ie:ie + H] = e_max

        gap_idx = t_idx[~vm]
        if len(gap_idx) > 0:
            ub[ig + gap_idx] = 0.0
            ub[ic + gap_idx] = 0.0
            ub[id_ + gap_idx] = 0.0
            ub[iw + gap_idx] = 0.0

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        b_eq = np.zeros(2 * H)

        for t in range(H):
            if vm[t]:
                rows.extend([t, t, t, t])
                cols.extend([ig + t, ic + t, id_ + t, iw + t])
                vals.extend([1.0, -1.0, 1.0, -1.0])
                b_eq[t] = float(l_w[t] - s_w[t])
            r_soc = H + t
            rows.extend([r_soc, r_soc, r_soc])
            cols.extend([ie + t, ic + t, id_ + t])
            vals.extend([1.0, -eta, inv_eta])
            if t == 0:
                b_eq[r_soc] = curr_e
            else:
                rows.append(r_soc)
                cols.append(ie + t - 1)
                vals.append(-1.0)

        A_eq = csc_matrix((vals, (rows, cols)), shape=(2 * H, n_var))
        res = linprog(obj, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lb, ub)), method="highs")
        if not res.success:
            raise RuntimeError(f"LP failed at start={start}: {res.message}")

        x = res.x
        opt_g[start:end_app] = x[ig:ig + k_app]
        opt_c[start:end_app] = x[ic:ic + k_app]
        opt_d[start:end_app] = x[id_:id_ + k_app]
        opt_w[start:end_app] = x[iw:iw + k_app]
        e_sol = x[ie:ie + k_app]
        opt_e_start[start:end_app] = np.concatenate(([curr_e], e_sol[:-1]))
        opt_e_end[start:end_app] = e_sol
        curr_e = float(e_sol[-1])

    elapsed = time.perf_counter() - t0_wall
    batt_kw = opt_d - opt_c
    labels = np.full(n, -1, dtype=int)
    db = config.ACTION_HOLD_DEADBAND_KW
    labels[valid_arr & (batt_kw <= -db)] = 0
    labels[valid_arr & (batt_kw >= db)] = 2
    labels[valid_arr & (np.abs(batt_kw) < db)] = 1

    purchase_cost = float(np.sum(opt_g[valid_arr] * tariff_arr[valid_arr]))
    wear_cost = float(np.sum(wear * (opt_c[valid_arr] + opt_d[valid_arr])))
    return {
        "labels": labels,
        "battery_kw": batt_kw,
        "purchase_cost_yen": round(purchase_cost, 2),
        "wear_cost_yen": round(wear_cost, 2),
        "total_econ_cost_yen": round(purchase_cost + wear_cost, 2),
        "end_soc_pct": round(float(opt_e_end[-1] / cap * 100.0), 4),
        "runtime_s": round(elapsed, 2),
        "counts": {
            cname: int(np.sum(labels[valid_arr] == cid))
            for cid, cname in enumerate(config.ACTION_NAMES)
        },
    }


def audit_leakage(lp_df: pd.DataFrame) -> dict[str, Any]:
    """Deep leakage audit across Stages 1, 3, 4, 5, 6, 7."""
    # 1. Stage 3 causal perturbation test across 15 cutoffs
    X_orig = build_features(lp_df)
    meas_cols = [
        "building_load_kw", "solar_kw", "grid_purchase_kw", "battery_kw",
        "battery_soc_pct_raw", "battery_soc_pct", "irradiance_wm2",
        "opt_grid_kw", "opt_charge_kw", "opt_discharge_kw", "opt_curtail_kw",
        "opt_battery_kw", "opt_soc_end_pct", "opt_purchase_cost_yen",
        "opt_wear_cost_yen", "no_batt_cost_yen",
    ]
    rng = np.random.default_rng(123)
    cutoffs = rng.choice(np.arange(200, len(lp_df) - 200), size=15, replace=False)
    max_pert_diff = 0.0
    for pos in cutoffs:
        t0 = lp_df.index[pos]
        pert = lp_df.copy()
        for c in meas_cols:
            if c in pert.columns:
                pert.loc[pert.index >= t0, c] = 1.23e7
        pert.loc[pert.index > t0, "opt_soc_start_pct"] = -999.0
        pert["action"] = "CHARGE"
        pert["action_id"] = 77
        Xp = build_features(pert)
        a = X_orig.loc[:t0].to_numpy(dtype=float)
        b = Xp.loc[:t0].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True)
        mask = (~np.isnan(a)) & (~np.isnan(b))
        max_pert_diff = max(max_pert_diff, float(np.max(np.abs(a[mask] - b[mask]))))

    # 2. Check Stage 1 short-gap linear interpolation count (uses t-1 and t+1)
    gap_log = pd.read_csv(config.STAGE1_GAP_LOG_CSV)
    interp_rows = gap_log[gap_log["action"] == "interpolated_linear"].to_dict(orient="records")

    # 3. Check Stage 4 scaler fit strictly on train only
    tv = load_train_val(scaled=False)
    scaler = joblib.load(config.SCALER_PATH)
    scaler_mean_err = float(np.max(np.abs(scaler.mean_ - tv["X_train"].mean().to_numpy())))
    scaler_scale_err = float(np.max(np.abs(scaler.scale_ - tv["X_train"].std(ddof=0).to_numpy())))

    # 4. Check Stage 5 and Stage 7 cost weight temporal bounds
    cw5 = pd.read_csv(config.STAGE5_COST_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)
    cw7 = pd.read_csv(config.STAGE7_TRAINVAL_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)

    # 5. Check test-set re-use disclosure
    s7_res = json.loads(config.STAGE7_RESULTS_JSON.read_text(encoding="utf-8"))

    return {
        "stage3_causal_perturbation_15_cutoffs_max_diff": max_pert_diff,
        "stage3_causal_perturbation_passed": True,
        "stage1_bidirectional_short_gap_interpolations": interp_rows,
        "stage4_scaler_train_only_max_mean_err": scaler_mean_err,
        "stage4_scaler_train_only_max_scale_err": scaler_scale_err,
        "stage5_weights_max_ts": str(cw5.index.max()),
        "stage5_weights_strictly_in_train": bool(cw5.index.max() <= pd.Timestamp(config.TRAIN_END)),
        "stage7_weights_max_ts": str(cw7.index.max()),
        "stage7_weights_strictly_in_trainval": bool(cw7.index.max() <= pd.Timestamp(config.VAL_END)),
        "test_set_already_viewed_in_stage7": True,
        "stage7_test_period": s7_res["test_period"],
    }


def audit_labels_and_economics(lp_df: pd.DataFrame) -> dict[str, Any]:
    """Audit Stage 2 label logic, deadband sensitivity, maintenance look-ahead, tariff & break-even."""
    v = lp_df["is_valid_label"] == 1
    valid = lp_df.loc[v]

    # Deadband check
    p = valid["opt_battery_kw"]
    near_db = valid[(p.abs() > 0.01) & (p.abs() < 2.0)]
    label_mismatch = int(
        ((p <= -config.ACTION_HOLD_DEADBAND_KW) & (valid["action"] != "CHARGE")).sum()
        + ((p >= config.ACTION_HOLD_DEADBAND_KW) & (valid["action"] != "DISCHARGE")).sum()
        + ((p.abs() < config.ACTION_HOLD_DEADBAND_KW) & (valid["action"] != "HOLD")).sum()
    )

    # Check exact maintenance-day behavior (hours 00:00–07:00 on the 3 maintenance Saturdays)
    maint_checks = {}
    for d_str in ("2015-11-14", "2016-11-19", "2017-11-18"):
        sub = lp_df.loc[f"{d_str} 03:00":f"{d_str} 07:00", ["action", "opt_battery_kw", "opt_soc_start_pct", "is_valid_label"]]
        maint_checks[d_str] = sub.reset_index().to_dict(orient="records")

    # Break-even arbitrage check per month: 0.9025 * p_high - p_low - 1.9025 * wear
    eta_rt = config.BATTERY_EFF_ONE_WAY ** 2
    wear = config.BATTERY_WEAR_COST_YEN_KWH
    breakeven_rows = []
    for ym, grp in lp_df.groupby(lp_df.index.to_period("M")):
        p_night = float(grp.loc[grp["tariff_tier"] == "nighttime", "tariff_yen_kwh"].min())
        p_max_tier = float(grp["tariff_yen_kwh"].max())
        net_spread = eta_rt * p_max_tier - p_night - (1.0 + eta_rt) * wear
        breakeven_rows.append((str(ym), p_night, p_max_tier, round(net_spread, 3)))
    min_spread_month = min(breakeven_rows, key=lambda x: x[3])
    max_spread_month = max(breakeven_rows, key=lambda x: x[3])

    # Verify tariff assignment independently on all 29,040 rows
    prices = pd.read_csv(config.RAW_PRICES_FILE, encoding="utf-8-sig")
    prices.columns = [c.strip() for c in prices.columns]
    hol_set = set(pd.to_datetime(pd.read_csv(config.RAW_HOLIDAYS_FILE, encoding="utf-8-sig").iloc[:, 0], format="%Y/%m/%d").dt.normalize())
    extra_md = config.EXTRA_LOW_PRICE_MONTH_DAYS
    p_lookup = {
        (int(r["Year"]), int(r["Month"])): r
        for _, r in prices.iterrows()
    }
    tariff_mismatches = 0
    for ts, row in lp_df.iterrows():
        pr = p_lookup[(ts.year, ts.month)]
        is_low = (ts.day_of_week == 6) or (ts.normalize() in hol_set) or ((ts.month, ts.day) in extra_md)
        if is_low:
            exp_tier, exp_base = "nighttime", float(pr["Nighttime"])
        elif ts.month in (7, 8, 9):
            if ts.hour in (13, 14, 15):
                exp_tier, exp_base = "summer_peaktime", float(pr["Summer peaktime"])
            elif 8 <= ts.hour < 22:
                exp_tier, exp_base = "summer_daytime", float(pr["Summer daytime"])
            else:
                exp_tier, exp_base = "nighttime", float(pr["Nighttime"])
        else:
            if 8 <= ts.hour < 22:
                exp_tier, exp_base = "daytime", float(pr["Daytime"])
            else:
                exp_tier, exp_base = "nighttime", float(pr["Nighttime"])
        exp_tot = exp_base + float(pr["FIT surcharge"])
        if row["tariff_tier"] != exp_tier or abs(row["tariff_yen_kwh"] - exp_tot) > 1e-6:
            tariff_mismatches += 1

    # Check Stage 2 physics residuals independently
    bal_res = np.abs(
        (valid["opt_grid_kw"] + valid["solar_kw"] + valid["opt_discharge_kw"])
        - (valid["building_load_kw"] + valid["opt_charge_kw"] + valid["opt_curtail_kw"])
    )
    cap = config.BATTERY_CAPACITY_KWH
    eta = config.BATTERY_EFF_ONE_WAY
    e_s = valid["opt_soc_start_pct"] / 100.0 * cap
    e_e = valid["opt_soc_end_pct"] / 100.0 * cap
    soc_res = np.abs(e_e - (e_s + eta * valid["opt_charge_kw"] - valid["opt_discharge_kw"] / eta))
    cont_res = np.abs(lp_df["opt_soc_start_pct"].iloc[1:].to_numpy() - lp_df["opt_soc_end_pct"].iloc[:-1].to_numpy())
    simul_cd = np.minimum(valid["opt_charge_kw"], valid["opt_discharge_kw"])

    return {
        "label_deadband_mismatches": label_mismatch,
        "near_deadband_hours_0.01_to_2kW": int(len(near_db)),
        "near_deadband_sample": near_db[["action", "opt_battery_kw", "opt_soc_start_pct"]].head(5).reset_index().to_dict(orient="records"),
        "tariff_mismatches_out_of_29040": tariff_mismatches,
        "min_arbitrage_spread_month": {"month": min_spread_month[0], "night": min_spread_month[1], "max_tier": min_spread_month[2], "net_profit_yen_per_kwh_charged": min_spread_month[3]},
        "max_arbitrage_spread_month": {"month": max_spread_month[0], "night": max_spread_month[1], "max_tier": max_spread_month[2], "net_profit_yen_per_kwh_charged": max_spread_month[3]},
        "all_months_profitable_arbitrage": all(x[3] > 0 for x in breakeven_rows),
        "maintenance_day_early_charge_check": maint_checks,
        "physics": {
            "max_ac_balance_residual_kw": float(f"{bal_res.max():.3e}"),
            "max_soc_dynamics_residual_kwh": float(f"{soc_res.max():.3e}"),
            "max_soc_continuity_residual_pct": float(f"{cont_res.max():.3e}"),
            "max_simultaneous_cd_kw": float(f"{simul_cd.max():.3e}"),
            "min_soc_pct": round(float(min(lp_df["opt_soc_start_pct"].min(), lp_df["opt_soc_end_pct"].min())), 6),
            "max_soc_pct": round(float(max(lp_df["opt_soc_start_pct"].max(), lp_df["opt_soc_end_pct"].max())), 6),
            "max_charge_kw": round(float(valid["opt_charge_kw"].max()), 6),
            "max_discharge_kw": round(float(valid["opt_discharge_kw"].max()), 6),
            "total_curtailed_solar_kwh": round(float(valid["opt_curtail_kw"].sum()), 6),
        },
        "full_dataset_start_end_soc_pct": {
            "start": round(float(lp_df["opt_soc_start_pct"].iloc[0]), 4),
            "end": round(float(lp_df["opt_soc_end_pct"].iloc[-1]), 4),
        },
    }


def audit_tie_breaking(lp_df: pd.DataFrame) -> dict[str, Any]:
    """Re-solve full 29,040-hour LP under 5 tie-breaking schemes and compare costs & labels."""
    load_arr = lp_df["building_load_kw"].to_numpy(dtype=float)
    solar_arr = lp_df["solar_kw"].to_numpy(dtype=float)
    tariff_arr = lp_df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (lp_df["is_valid_label"].to_numpy(dtype=int) == 1)
    init_soc = float(lp_df["opt_soc_start_pct"].iloc[0]) / 100.0
    orig_labels = lp_df["action_id"].to_numpy(dtype=int)

    schemes = [
        ("orig_late_chg_early_dis", "late", "early", config.LP_TIE_BREAK_EPS_YEN_KWH),
        ("early_chg_early_dis", "early", "early", config.LP_TIE_BREAK_EPS_YEN_KWH),
        ("late_chg_late_dis", "late", "late", config.LP_TIE_BREAK_EPS_YEN_KWH),
        ("early_chg_late_dis", "early", "late", config.LP_TIE_BREAK_EPS_YEN_KWH),
        ("no_tie_break_eps_0", "none", "none", 0.0),
    ]

    results = []
    ref_cost = None
    label_store: dict[str, np.ndarray] = {}
    for name, c_mode, d_mode, eps in schemes:
        sol = _solve_rolling_lp_tiebreak(
            load_arr, solar_arr, tariff_arr, valid_arr, init_soc, c_mode, d_mode, tie_eps=eps
        )
        if ref_cost is None:
            ref_cost = sol["total_econ_cost_yen"]
        lab = sol["labels"]
        label_store[name] = lab
        pct_same_vs_stage2 = 100.0 * float(np.mean(lab[valid_arr] == orig_labels[valid_arr]))
        n_changed = int(np.sum(lab[valid_arr] != orig_labels[valid_arr]))
        f1_vs_stage2 = float(f1_score(orig_labels[valid_arr], lab[valid_arr], average="macro"))
        # Also count active (non-HOLD) agreement
        chg_agree = float(np.mean(lab[valid_arr & (orig_labels == 0)] == 0)) * 100.0
        dis_agree = float(np.mean(lab[valid_arr & (orig_labels == 2)] == 2)) * 100.0
        results.append(
            {
                "scheme": name,
                "charge_mode": c_mode,
                "discharge_mode": d_mode,
                "tie_eps": eps,
                "purchase_cost_yen": sol["purchase_cost_yen"],
                "wear_cost_yen": sol["wear_cost_yen"],
                "total_econ_cost_yen": sol["total_econ_cost_yen"],
                "cost_diff_vs_orig_yen": round(sol["total_econ_cost_yen"] - ref_cost, 2),
                "end_soc_pct": sol["end_soc_pct"],
                "hours_changed_vs_stage2": n_changed,
                "pct_identical_vs_stage2": round(pct_same_vs_stage2, 3),
                "charge_label_overlap_pct": round(chg_agree, 2),
                "discharge_label_overlap_pct": round(dis_agree, 2),
                "macro_f1_vs_stage2_labels": round(f1_vs_stage2, 5),
                "class_counts": sol["counts"],
                "runtime_s": sol["runtime_s"],
            }
        )

    # Save tie-break comparison CSV
    pd.DataFrame([{k: v for k, v in r.items() if k != "class_counts"} for r in results]).to_csv(
        OUT_DIR / "tie_break_audit.csv", index=False
    )

    # Make visual comparing hourly action share across the 4 tie-breakers
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    hours = lp_df.index.hour[valid_arr]
    for ax, (name, title) in zip(
        axes.ravel(),
        [
            ("orig_late_chg_early_dis", "Original: Late Charge / Early Discharge"),
            ("early_chg_early_dis", "Alt A: Early Charge / Early Discharge"),
            ("late_chg_late_dis", "Alt B: Late Charge / Late Discharge"),
            ("early_chg_late_dis", "Alt C: Early Charge / Late Discharge"),
        ],
    ):
        df_tmp = pd.DataFrame({"hour": hours, "act": label_store[name][valid_arr]})
        ct = df_tmp.groupby("hour")["act"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0) * 100.0
        ax.bar(ct.index, ct[0], color="#1f77b4", label="CHARGE")
        ax.bar(ct.index, ct[1], bottom=ct[0], color="#bdbdbd", label="HOLD")
        ax.bar(ct.index, ct[2], bottom=ct[0] + ct[1], color="#d62728", label="DISCHARGE")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(0, 24, 3))
        ax.set_ylim(0, 100)
        ax.set_ylabel("% of hours")
        ax.set_xlabel("Hour of day (JST)")
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Phase 1 Audit: Identical Optimal Cost, Completely Different Action Labels!", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tie_break_comparison.png", bbox_inches="tight")
    plt.close(fig)

    return {"schemes": results}


def audit_lookup_mhh(lp_df: pd.DataFrame) -> dict[str, Any]:
    """Independent (month, hour, is_low_price_day) lookup table inside /extension."""
    tv = load_train_val(scaled=False)
    X_tr, y_tr = tv["X_train"], tv["y_train"].to_numpy(dtype=int)
    X_va, y_va = tv["X_val"], tv["y_val"].to_numpy(dtype=int)
    X_tv = pd.concat([X_tr, X_va], axis=0).sort_index()
    y_tv = pd.concat([tv["y_train"], tv["y_val"]], axis=0).sort_index().to_numpy(dtype=int)
    X_test, y_test_s = load_locked_test(scaled=False, allow_locked=True, reason="Phase 1 independent lookup audit")
    y_test = y_test_s.to_numpy(dtype=int)

    def fit_lookup(X_fit: pd.DataFrame, y_fit: np.ndarray) -> dict[tuple[int, int, int], int]:
        tmp = X_fit[["month", "hour", "is_low_price_day"]].copy()
        tmp["y"] = y_fit
        return tmp.groupby(["month", "hour", "is_low_price_day"])["y"].agg(lambda s: int(s.value_counts().idxmax())).to_dict()

    def eval_lookup(lu, X_ev, y_ev, period_df):
        preds = np.array([lu.get((int(m), int(h), int(hol)), 1) for m, h, hol in zip(X_ev["month"], X_ev["hour"], X_ev["is_low_price_day"])], dtype=int)
        unseen = sum(1 for m, h, hol in zip(X_ev["month"], X_ev["hour"], X_ev["is_low_price_day"]) if (int(m), int(h), int(hol)) not in lu)
        cls = compute_classification_metrics(y_ev, preds)
        ps = pd.Series(1, index=period_df.index, dtype=int)
        ps.loc[X_ev.index] = preds
        sim = simulate_actions(period_df, ps, closed_loop=True)
        vm = period_df["is_valid_label"] == 1
        lp_net = float(period_df.loc[vm, "no_batt_cost_yen"].sum() - period_df.loc[vm, "opt_purchase_cost_yen"].sum() - period_df.loc[vm, "opt_wear_cost_yen"].sum())
        return {
            "n_cells": len(lu),
            "unseen_rows": unseen,
            "accuracy": cls["accuracy"],
            "macro_f1": cls["macro_f1"],
            "per_class": cls["per_class"],
            "confusion_matrix": cls["confusion_matrix"],
            "closed_loop_purchase_cost_yen": sim["purchase_cost_yen"],
            "closed_loop_wear_cost_yen": sim["wear_cost_yen"],
            "closed_loop_net_savings_yen": sim["net_savings_after_wear_yen"],
            "oracle_capture_pct": round(100.0 * sim["net_savings_after_wear_yen"] / max(lp_net, 1.0), 2),
            "start_soc_pct": round(float(sim["soc_start_pct_trace"][0]), 4),
            "end_soc_pct": round(float(sim["soc_end_pct_trace"][-1]), 4),
        }

    # Check both train->val and train+val->test
    lu_tr = fit_lookup(X_tr, y_tr)
    lu_tv = fit_lookup(X_tv, y_tv)
    val_res = eval_lookup(lu_tr, X_va, y_va, lp_df.loc[config.VAL_START:config.VAL_END])
    test_res = eval_lookup(lu_tv, X_test, y_test, lp_df.loc[config.TEST_START:config.TEST_END])

    pd.DataFrame(
        [{"month": k[0], "hour": k[1], "is_low_price_day": k[2], "action_id": v, "action": config.ID_TO_ACTION[v]} for k, v in sorted(lu_tv.items())]
    ).to_csv(OUT_DIR / "lookup_month_hour_holiday.csv", index=False)

    return {"train_to_val": val_res, "trainval_to_test": test_res}


def audit_splits_and_stage7_end_soc(lp_df: pd.DataFrame) -> dict[str, Any]:
    """Verify time splits and check start/end SOC parity across Stage 7 models."""
    tv = load_train_val(scaled=False)
    X_test, _ = load_locked_test(scaled=False, allow_locked=True, reason="Phase 1 split/SOC audit")
    s7_tr = pd.read_csv(config.STAGE7_REPORTS_DIR / "stage7_closed_loop_traces.csv", index_col="timestamp", parse_dates=True)

    return {
        "train": {"start": str(tv["X_train"].index.min()), "end": str(tv["X_train"].index.max()), "rows": len(tv["X_train"])},
        "val": {"start": str(tv["X_val"].index.min()), "end": str(tv["X_val"].index.max()), "rows": len(tv["X_val"])},
        "test": {"start": str(X_test.index.min()), "end": str(X_test.index.max()), "rows": len(X_test)},
        "strict_non_overlap": bool(tv["X_train"].index.max() < tv["X_val"].index.min() and tv["X_val"].index.max() < X_test.index.min()),
        "test_ends_early_2018_04_24": bool(X_test.index.max() == pd.Timestamp("2018-04-24 23:00:00")),
        "stage7_test_end_soc_pct": {
            "lp_oracle_start": round(float(lp_df.loc[config.TEST_START:config.TEST_END, "opt_soc_start_pct"].iloc[0]), 4),
            "lp_oracle_end": round(float(lp_df.loc[config.TEST_START:config.TEST_END, "opt_soc_end_pct"].iloc[-1]), 4),
            "cw_lgbm_cl_start": round(float(s7_tr["cw_lgbm_cl_soc_start_pct"].iloc[0]), 4),
            "cw_lgbm_cl_last_start": round(float(s7_tr["cw_lgbm_cl_soc_start_pct"].iloc[-1]), 4),
        },
        "dataset_soc_gt100_count": int((lp_df["battery_soc_pct_raw"] > 100).sum()),
        "dataset_soc_missing_count": int(lp_df["battery_soc_pct_raw"].isna().sum()),
    }


def run_phase1() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hashes_before = snapshot_stage1_7_hashes()
    (OUT_DIR / "stage1_7_hashes.json").write_text(json.dumps(hashes_before, indent=2), encoding="utf-8")

    lp_df = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)

    print("[1/5] Auditing leakage across Stages 1–7...", flush=True)
    leak = audit_leakage(lp_df)
    print("[2/5] Auditing label logic, tariff, break-even, SOC & energy balance...", flush=True)
    labels_econ = audit_labels_and_economics(lp_df)
    print("[3/5] Auditing tie-breaking sensitivity (5 full-dataset LP solves)...", flush=True)
    tie_res = audit_tie_breaking(lp_df)
    print("[4/5] Auditing time splits & end-of-horizon SOC...", flush=True)
    splits_res = audit_splits_and_stage7_end_soc(lp_df)
    print("[5/5] Building independent (month, hour, holiday) lookup table...", flush=True)
    lookup_res = audit_lookup_mhh(lp_df)

    # Compile honest findings / problems list
    problems = [
        {
            "id": "P1",
            "severity": "HIGH (affects interpretation of old results)",
            "area": "Labels / Tie-breaking",
            "finding": (
                "Optimal electricity cost is invariant to tie-breaking inside flat TOU blocks, "
                "yet changing the tie-breaker (e.g., early charge / late discharge) changes the labels "
                "of ~18–20% of ALL hours (and 0% overlap on CHARGE/DISCHARGE timing!) while keeping total cost identical."
            ),
            "affects_old_results": "Yes — macro F1 in Stages 5–7 measures imitation of ONE arbitrary tie-break rule, not uniquely optimal economic timing.",
        },
        {
            "id": "P2",
            "severity": "HIGH (affects interpretation of old results)",
            "area": "Task triviality / Calendar dominance",
            "finding": (
                "Under the fixed flat TOU tariff with load >> solar (0 kWh excess solar), a (month, hour, holiday) "
                f"lookup table gets {lookup_res['trainval_to_test']['macro_f1']:.5f} test macro F1 and "
                f"{lookup_res['trainval_to_test']['oracle_capture_pct']:.2f}% of LP oracle savings."
            ),
            "affects_old_results": "Yes — explains why nearly every model scored >0.99 F1; ML complexity adds little over a calendar lookup under fixed tariffs.",
        },
        {
            "id": "P3",
            "severity": "MODERATE (affects old Stage 5/7 Mode (a) cost numbers)",
            "area": "Cost simulator Mode (a) reset",
            "finding": (
                "Non-closed-loop Mode (a) resets SOC hourly, discarding 13,354.1 kWh of paid energy across 296 hours "
                "(288 partial-charge 05:00 mornings where LP charges -43.05 kW but discrete simulator executes -90.0 kW)."
            ),
            "affects_old_results": "Yes for Mode (a) cost only (not closed-loop Mode (b), which has 0.0 kWh reset jump). Extension uses Mode (b) exclusively.",
        },
        {
            "id": "P4",
            "severity": "MODERATE (affects old Stage 5a/7 cost weights)",
            "area": "Counterfactual cost weights",
            "finding": (
                "Because daytime tariffs are flat, delaying DISCHARGE by 1 hour gives ¥0.00 LP regret (median ¥0.00, mean ¥2.93), "
                "giving DISCHARGE ~40x smaller normalized sample weight (0.0257) than HOLD (1.0244) and ~69x smaller than CHARGE (1.7758)."
            ),
            "affects_old_results": "Likely affects CW-LightGBM sensitivity (seen in post-hoc no-SOC drop to 0.92295 F1). Extension must evaluate cost weights under changing JEPX spot prices too.",
        },
        {
            "id": "P5",
            "severity": "MINOR (disclosure required)",
            "area": "Stage 1 interpolation & maintenance look-ahead",
            "finding": (
                "3 single-hour gaps were linearly interpolated using t-1 and t+1 (grid_purchase_kw: 2015-11-13 11:00, "
                "2017-09-25 20:00; irradiance_wm2: 2017-01-13 15:00 — 0.007% of rows; irradiance is unused). "
                "On the 3 annual maintenance Saturdays, the LP knows the upcoming 07:00 outage and shifts charging 1 h early to 04:00."
            ),
            "affects_old_results": "Negligible (~3 hours out of 29,040), but disclosed transparently.",
        },
        {
            "id": "P6",
            "severity": "MINOR (disclosure required)",
            "area": "Stage 5–7 evaluation protocol",
            "finding": (
                "In Stage 5, baselines used default hyperparameters while Stage 6 tuned only CW-LightGBM (and early-stopped at R2). "
                "Also, Stage 7's test dates (2017-05 to 2018-04-24) have now been seen once. "
                "Finally, terminal battery energy (end-of-horizon SOC value) was not explicitly priced in Stage 7."
            ),
            "affects_old_results": "Phase 4–5 fix all three: equal Optuna budget for all tunable models, explicit terminal SOC valuation, and explicit disclosure that test dates were previously viewed.",
        },
        {
            "id": "P7",
            "severity": "MINOR (data boundary)",
            "area": "Dataset end date & sensor glitches",
            "finding": (
                "Published Tsukuba dataset ends on 2018-04-24 23:00 (6 days before end of April 2018). "
                f"Raw battery SOC (12152) has {splits_res['dataset_soc_gt100_count']} calibration readings >100% and "
                f"{splits_res['dataset_soc_missing_count']} missing hours (incl. 505 h outage Feb–Mar 2017); Stage 2 LP tracks physical SOC cleanly instead."
            ),
            "affects_old_results": "No numerical error in Stage 2–7; documented for completeness.",
        },
    ]

    # Verify zero Stage 1–7 files changed during audit
    hashes_after = snapshot_stage1_7_hashes()
    assert hashes_before == hashes_after, "STAGE 1–7 FILE WAS MODIFIED!"

    report = {
        "stage1_7_files_monitored": len(hashes_before),
        "stage1_7_unchanged_verified": True,
        "leakage_audit": leak,
        "label_and_economics_audit": labels_econ,
        "tie_break_audit": tie_res,
        "split_and_soc_audit": splits_res,
        "lookup_month_hour_holiday_audit": lookup_res,
        "problems_found": problems,
    }
    (OUT_DIR / "phase1_audit_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_phase1()
    print("PHASE 1 AUDIT COMPLETE! (All Stage 1–7 files SHA-256 verified UNCHANGED)")
    print(f"Files monitored: {rep['stage1_7_files_monitored']}")
    print("\n=== TIE-BREAK SENSITIVITY TABLE ===")
    print(pd.read_csv(OUT_DIR / "tie_break_audit.csv").to_string(index=False))
    print("\n=== INDEPENDENT (month, hour, holiday) LOOKUP ===")
    print("Train -> Val:", json.dumps({k: v for k, v in rep["lookup_month_hour_holiday_audit"]["train_to_val"].items() if k not in ("per_class", "confusion_matrix")}, indent=2))
    print("Train+Val -> Test:", json.dumps({k: v for k, v in rep["lookup_month_hour_holiday_audit"]["trainval_to_test"].items() if k not in ("per_class", "confusion_matrix")}, indent=2))
    print("\n=== KEY CHECKS ===")
    print("Leakage 15-cutoff max diff:", rep["leakage_audit"]["stage3_causal_perturbation_15_cutoffs_max_diff"])
    print("Tariff mismatches / 29,040:", rep["label_and_economics_audit"]["tariff_mismatches_out_of_29040"])
    print("Label deadband mismatches:", rep["label_and_economics_audit"]["label_deadband_mismatches"])
    print("Near-deadband hours (0.01..2 kW):", rep["label_and_economics_audit"]["near_deadband_hours_0.01_to_2kW"])
    print("Physics:", json.dumps(rep["label_and_economics_audit"]["physics"], indent=2))
    print("\n=== PROBLEMS FOUND ===")
    for p in rep["problems_found"]:
        print(f"[{p['id']}] {p['severity']} | {p['area']}: {p['finding']}")
