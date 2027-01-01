"""Stage 7: ONE-SHOT final test evaluation on the locked test set (2017-05 to 2018-04-24).

Freeze all Stage 6 choices, retrain on train + validation, unlock the test set ONCE
(with SHA-256 verification), and evaluate TWO ways:
  (a) Optimizer SOC: model receives LP optimizer's `opt_soc_start_pct` at each hour.
  (b) Closed-loop SOC (realistic): model receives its OWN simulated SOC evolving from
      its own earlier decisions, respecting [30%, 95%] SOC and ±90 kW limits.

Do NOT change anything after viewing test results.
"""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier

from src import config
from src.data_access import load_locked_test, load_train_val
from src.evaluation import (
    compute_classification_metrics,
    naive_tou_rule_predict,
    simulate_actions,
)
from src.stage5_cost_weights import _solve_window_highs_fast


def compute_trainval_cost_weights(
    tv_index: pd.DatetimeIndex,
    tv_y: np.ndarray,
    full_df: pd.DataFrame,
    horizon_hours: int = config.LP_HORIZON_HOURS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute counterfactual LP cost weights strictly inside TRAIN+VAL (capped at VAL_END)."""
    assert tv_index.max() <= pd.Timestamp(config.VAL_END), "Train+Val weights must NOT touch test data!"

    load_arr = full_df["building_load_kw"].to_numpy(dtype=float)
    solar_arr = full_df["solar_kw"].to_numpy(dtype=float)
    tariff_arr = full_df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (full_df["is_valid_label"].to_numpy(dtype=int) == 1)
    soc_start_arr = full_df["opt_soc_start_pct"].to_numpy(dtype=float) / 100.0
    idx_to_pos = {ts: i for i, ts in enumerate(full_df.index)}
    val_end_pos = idx_to_pos[pd.Timestamp(config.VAL_END)] + 1

    t0 = time.perf_counter()
    regrets = np.zeros(len(tv_index), dtype=float)

    for i, (ts, opt_act) in enumerate(zip(tv_index, tv_y)):
        pos = idx_to_pos[ts]
        end_win = min(pos + horizon_hours, val_end_pos)
        l_w, s_w, p_w, v_w = load_arr[pos:end_win], solar_arr[pos:end_win], tariff_arr[pos:end_win], valid_arr[pos:end_win]
        e0 = float(soc_start_arr[pos])

        base = _solve_window_highs_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=None)
        assert base["feasible"], f"Base LP infeasible at {ts}"
        feas_regs = []
        for alt in (0, 1, 2):
            if alt == int(opt_act):
                continue
            alt_sol = _solve_window_highs_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=alt)
            if alt_sol["feasible"]:
                feas_regs.append(max(0.0, alt_sol["econ_cost_yen"] - base["econ_cost_yen"]))
        regrets[i] = float(min(feas_regs)) if feas_regs else 0.0

    elapsed = time.perf_counter() - t0
    q_low = float(np.quantile(regrets, config.COST_WEIGHT_CLIP_LOW_Q))
    q_high = float(np.quantile(regrets, config.COST_WEIGHT_CLIP_HIGH_Q))
    clip_low = max(config.COST_WEIGHT_MIN_FLOOR, q_low)
    clip_high = max(clip_low, q_high)
    clipped = np.clip(regrets, clip_low, clip_high)
    norm_w = clipped / float(np.mean(clipped))

    wdf = pd.DataFrame(
        {
            "action_id": tv_y,
            "regret_best_wrong_yen": regrets,
            "cost_weight_clipped": clipped,
            "cost_weight": norm_w,
        },
        index=tv_index,
    )
    wdf.index.name = "timestamp"
    wdf.to_csv(config.STAGE7_TRAINVAL_WEIGHTS_CSV)

    stats = {
        "runtime_seconds": round(elapsed, 2),
        "n_rows": int(len(wdf)),
        "capped_at": config.VAL_END,
        "clip_low_yen": round(clip_low, 4),
        "clip_high_yen": round(clip_high, 4),
        "mean_weight": round(float(norm_w.mean()), 6),
        "min_weight": round(float(norm_w.min()), 4),
        "max_weight": round(float(norm_w.max()), 4),
    }
    return wdf, stats


def run_closed_loop_rollout(
    predict_fn,
    X_test_ready: pd.DataFrame,
    test_eval_df: pd.DataFrame,
    capacity_kwh: float = config.BATTERY_CAPACITY_KWH,
    max_power_kw: float = config.BATTERY_MAX_POWER_KW,
    soc_min_frac: float = config.BATTERY_SOC_MIN_FRAC,
    soc_max_frac: float = config.BATTERY_SOC_MAX_FRAC,
    eta_one_way: float = config.BATTERY_EFF_ONE_WAY,
    wear_cost: float = config.BATTERY_WEAR_COST_YEN_KWH,
) -> dict[str, Any]:
    """Realistic closed-loop rollout: model sees its OWN SOC from previous decisions!"""
    e_min = soc_min_frac * capacity_kwh
    e_max = soc_max_frac * capacity_kwh
    load = test_eval_df["building_load_kw"].to_numpy(dtype=float)
    solar = test_eval_df["solar_kw"].to_numpy(dtype=float)
    tariff = test_eval_df["tariff_yen_kwh"].to_numpy(dtype=float)
    valid = (test_eval_df["is_valid_label"].to_numpy(dtype=int) == 1)

    init_soc_frac = float(
        np.clip(test_eval_df["opt_soc_start_pct"].iloc[0] / 100.0, soc_min_frac, soc_max_frac)
    )
    curr_e = init_soc_frac * capacity_kwh

    ready_set = set(X_test_ready.index)
    col_list = list(X_test_ready.columns)
    soc_col_idx = col_list.index("soc_start_pct")
    # Pre-convert ready rows to a dict of 1D numpy arrays for ultra-fast step-by-step rollout
    X_arr = X_test_ready.to_numpy(dtype=float)
    ts_to_row = {ts: i for i, ts in enumerate(X_test_ready.index)}

    n = len(test_eval_df)
    preds_full = np.ones(n, dtype=int)  # default HOLD on maintenance/gap-lag hours
    c_arr = np.zeros(n)
    d_arr = np.zeros(n)
    g_arr = np.zeros(n)
    e_start = np.zeros(n)
    e_end = np.zeros(n)

    for t, ts in enumerate(test_eval_df.index):
        e_start[t] = curr_e
        if not valid[t]:
            e_end[t] = curr_e
            preds_full[t] = -1
            continue

        if ts in ready_set:
            row_vec = X_arr[ts_to_row[ts]].copy()
            row_vec[soc_col_idx] = curr_e / capacity_kwh * 100.0
            row_df = pd.DataFrame([row_vec], columns=col_list)
            act = int(predict_fn(row_df)[0])
        else:
            act = 1  # HOLD on the 25 missing-lag hours after Nov maintenance
        preds_full[t] = act

        if act == 0:
            c_t = min(max_power_kw, max(0.0, (e_max - curr_e) / eta_one_way))
            d_t = 0.0
        elif act == 2:
            c_t = 0.0
            d_t = min(max_power_kw, max(0.0, (curr_e - e_min) * eta_one_way))
        else:
            c_t = 0.0
            d_t = 0.0

        next_e = float(np.clip(curr_e + eta_one_way * c_t - d_t / eta_one_way, e_min, e_max))
        g_t = max(0.0, load[t] - solar[t] + c_t - d_t)

        c_arr[t] = c_t
        d_arr[t] = d_t
        g_arr[t] = g_t
        e_end[t] = next_e
        curr_e = next_e

    purchase_cost = float(np.sum(g_arr[valid] * tariff[valid]))
    wear_total = float(np.sum(wear_cost * (c_arr[valid] + d_arr[valid])))
    no_batt_cost = float(np.sum(np.maximum(0.0, load[valid] - solar[valid]) * tariff[valid]))
    throughput = float(np.sum(c_arr[valid] + d_arr[valid]))

    pred_series = pd.Series(preds_full, index=test_eval_df.index, dtype=int)
    return {
        "pred_ready": pred_series.reindex(X_test_ready.index).to_numpy(dtype=int),
        "pred_full": pred_series,
        "purchase_cost_yen": round(purchase_cost, 2),
        "wear_cost_yen": round(wear_total, 2),
        "total_cost_incl_wear_yen": round(purchase_cost + wear_total, 2),
        "no_battery_cost_yen": round(no_batt_cost, 2),
        "purchase_savings_vs_no_batt_yen": round(no_batt_cost - purchase_cost, 2),
        "net_savings_after_wear_yen": round(no_batt_cost - purchase_cost - wear_total, 2),
        "throughput_kwh": round(throughput, 2),
        "min_soc_pct": round(float(min(e_start.min(), e_end.min()) / capacity_kwh * 100.0), 4),
        "max_soc_pct": round(float(max(e_start.max(), e_end.max()) / capacity_kwh * 100.0), 4),
        "battery_kw_trace": d_arr - c_arr,
        "soc_start_pct_trace": e_start / capacity_kwh * 100.0,
    }


def make_stage7_plot(
    results: list[dict[str, Any]],
    cw_cl_rollout: dict[str, Any],
    test_eval_df: pd.DataFrame,
    lp_test_net_sav: float,
    out_path = config.STAGE7_PLOT_PNG,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=150)

    names = [r["model"] for r in results]
    f1_a = [r["mode_a_opt_soc"]["macro_f1"] for r in results]
    f1_b = [r["mode_b_closed_loop"]["macro_f1"] for r in results]
    sav_b = [r["mode_b_closed_loop"]["net_savings_after_wear_yen"] / 1000.0 for r in results]

    # Panel 1: Mode (a) vs Mode (b) Macro F1
    ax = axes[0, 0]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w / 2, f1_a, width=w, color="#1f77b4", label="(a) Optimizer SOC")
    b2 = ax.bar(x + w / 2, f1_b, width=w, color="#d62728", label="(b) Closed-Loop Model SOC")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Macro F1")
    ax.set_title("Final Test Macro F1: Mode (a) vs Mode (b)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Closed-loop Net Savings after Wear (k¥) vs LP Oracle
    ax = axes[0, 1]
    colors = ["#9e9e9e", "#ff7f0e", "#1f77b4", "#d62728"]
    bars = ax.bar(x, sav_b, color=colors[: len(x)], alpha=0.9)
    ax.axhline(lp_test_net_sav / 1000.0, color="#2ca02c", ls="--", lw=1.5, label=f"LP Oracle (¥{lp_test_net_sav/1000:.1f}k)")
    for bar, v in zip(bars, sav_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 3, f"¥{v:.1f}k", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Net savings after wear (thousand ¥)")
    ax.set_title("Realistic Closed-Loop Net Savings vs No-Battery (Test)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Confusion matrix — Cost-Weighted LightGBM Mode (b)
    ax = axes[1, 0]
    cw_res = next(r for r in results if "cost-weighted" in r["model"])
    cm = np.array(cw_res["mode_b_closed_loop"]["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(config.ACTION_NAMES)
    ax.set_yticklabels(config.ACTION_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (LP Oracle)")
    ax.set_title("Confusion Matrix — CW-LightGBM Mode (b) Closed-Loop (Test)")
    for i in range(3):
        for j in range(3):
            c = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=c, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # Panel 4: Sample test summer week closed-loop dispatch vs LP oracle
    ax = axes[1, 1]
    wk_mask = (test_eval_df.index >= "2017-07-17") & (test_eval_df.index < "2017-07-24")
    wk_ts = test_eval_df.index[wk_mask]
    ax.plot(wk_ts, test_eval_df.loc[wk_mask, "opt_battery_kw"], color="#2ca02c", lw=1.6, ls="--", label="LP Oracle kW")
    ax.plot(wk_ts, cw_cl_rollout["battery_kw_trace"][wk_mask], color="#d62728", lw=1.3, alpha=0.85, label="CW-LGBM Closed-Loop kW")
    ax.set_title("Sample Test Summer Week (Jul 17–23, 2017) Dispatch")
    ax.set_ylabel("Battery power (+dis / −chg, kW)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_stage7() -> dict[str, Any]:
    config.STAGE7_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen Stage 6 configuration
    frozen = json.loads(config.STAGE6_FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
    lgbm_params = dict(frozen["lgbm_params"])

    # 2. Load TRAIN + VAL and compute strictly train+val counterfactual cost weights
    tv = load_train_val(scaled=False)
    X_tv = pd.concat([tv["X_train"], tv["X_val"]], axis=0).sort_index()
    y_tv = pd.concat([tv["y_train"], tv["y_val"]], axis=0).sort_index().to_numpy(dtype=int)
    assert X_tv.index.is_monotonic_increasing

    lp_full = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
    w_tv_df, w_tv_stats = compute_trainval_cost_weights(X_tv.index, y_tv, lp_full)
    w_tv = w_tv_df["cost_weight"].to_numpy(dtype=float)

    # 3. Retrain final frozen models on TRAIN + VAL
    m_maj = DummyClassifier(strategy="most_frequent").fit(X_tv, y_tv)
    m_lgb_plain = LGBMClassifier(**lgbm_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
    m_lgb_plain.fit(X_tv, y_tv)
    m_lgb_cw = LGBMClassifier(**lgbm_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
    m_lgb_cw.fit(X_tv, y_tv, sample_weight=w_tv)

    joblib.dump(m_lgb_plain, config.FINAL_MODELS_DIR / "final_lgbm_plain.joblib")
    joblib.dump(m_lgb_cw, config.FINAL_MODELS_DIR / "final_lgbm_cost_weighted.joblib")

    # 4. UNLOCK TEST SET ONCE (verifies SHA-256 hashes!)
    X_test, y_test_s = load_locked_test(
        scaled=False,
        allow_locked=True,
        reason="Stage 7 final one-shot evaluation (frozen config)",
    )
    y_test = y_test_s.to_numpy(dtype=int)
    test_eval_df = lp_full.loc[config.TEST_START:config.TEST_END].copy()
    test_valid = test_eval_df["is_valid_label"] == 1

    lp_test_nobatt = float(test_eval_df.loc[test_valid, "no_batt_cost_yen"].sum())
    lp_test_hist = float((test_eval_df.loc[test_valid, "grid_purchase_kw"] * test_eval_df.loc[test_valid, "tariff_yen_kwh"]).sum())
    lp_test_purchase = float(test_eval_df.loc[test_valid, "opt_purchase_cost_yen"].sum())
    lp_test_wear = float(test_eval_df.loc[test_valid, "opt_wear_cost_yen"].sum())
    lp_test_net_sav = lp_test_nobatt - lp_test_purchase - lp_test_wear

    def eval_pair(name: str, predict_fn) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
        # Mode (a): Optimizer SOC at start of every hour
        pred_a = np.asarray(predict_fn(X_test), dtype=int)
        cls_a = compute_classification_metrics(y_test, pred_a)
        ps_a = pd.Series(1, index=test_eval_df.index, dtype=int)
        ps_a.loc[X_test.index] = pred_a
        sim_a = simulate_actions(test_eval_df, ps_a, closed_loop=False)

        # Mode (b): Closed-loop rollout — model sees its OWN SOC from previous decisions!
        sim_b = run_closed_loop_rollout(predict_fn, X_test, test_eval_df)
        cls_b = compute_classification_metrics(y_test, sim_b["pred_ready"])

        entry = {
            "model": name,
            "mode_a_opt_soc": {
                **cls_a,
                "purchase_cost_yen": sim_a["purchase_cost_yen"],
                "wear_cost_yen": sim_a["wear_cost_yen"],
                "net_savings_after_wear_yen": sim_a["net_savings_after_wear_yen"],
                "savings_capture_pct": round(100.0 * sim_a["net_savings_after_wear_yen"] / max(lp_test_net_sav, 1.0), 2),
                "min_soc_pct": sim_a["min_soc_pct"],
                "max_soc_pct": sim_a["max_soc_pct"],
            },
            "mode_b_closed_loop": {
                **cls_b,
                "purchase_cost_yen": sim_b["purchase_cost_yen"],
                "wear_cost_yen": sim_b["wear_cost_yen"],
                "purchase_savings_vs_no_batt_yen": sim_b["purchase_savings_vs_no_batt_yen"],
                "net_savings_after_wear_yen": sim_b["net_savings_after_wear_yen"],
                "cost_gap_vs_oracle_yen": round(sim_b["purchase_cost_yen"] - lp_test_purchase, 2),
                "savings_capture_pct": round(100.0 * sim_b["net_savings_after_wear_yen"] / max(lp_test_net_sav, 1.0), 2),
                "throughput_kwh": sim_b["throughput_kwh"],
                "min_soc_pct": sim_b["min_soc_pct"],
                "max_soc_pct": sim_b["max_soc_pct"],
            },
        }
        return entry, sim_b, pred_a

    results = []
    preds_out = pd.DataFrame(index=X_test.index)
    preds_out["y_true"] = y_test

    e_maj, _, pa_maj = eval_pair("Majority Class", m_maj.predict)
    results.append(e_maj)
    preds_out["majority_a"] = pa_maj

    e_rule, sb_rule, pa_rule = eval_pair("Simple Rule (Naive TOU)", naive_tou_rule_predict)
    results.append(e_rule)
    preds_out["rule_a"] = pa_rule
    preds_out["rule_b"] = sb_rule["pred_ready"]

    e_plain, sb_plain, pa_plain = eval_pair("LightGBM (plain)", m_lgb_plain.predict)
    results.append(e_plain)
    preds_out["lgbm_plain_a"] = pa_plain
    preds_out["lgbm_plain_b"] = sb_plain["pred_ready"]

    e_cw, sb_cw, pa_cw = eval_pair("LightGBM (cost-weighted)", m_lgb_cw.predict)
    results.append(e_cw)
    preds_out["lgbm_cw_a"] = pa_cw
    preds_out["lgbm_cw_b"] = sb_cw["pred_ready"]

    # Save predictions + closed-loop SOC trace for Streamlit dashboard (Stage 8)
    preds_out.to_csv(config.STAGE7_TEST_PREDS_CSV)
    trace_df = pd.DataFrame(
        {
            "opt_battery_kw": test_eval_df["opt_battery_kw"],
            "opt_soc_start_pct": test_eval_df["opt_soc_start_pct"],
            "tariff_yen_kwh": test_eval_df["tariff_yen_kwh"],
            "building_load_kw": test_eval_df["building_load_kw"],
            "solar_kw": test_eval_df["solar_kw"],
            "cw_lgbm_cl_battery_kw": sb_cw["battery_kw_trace"],
            "cw_lgbm_cl_soc_start_pct": sb_cw["soc_start_pct_trace"],
            "plain_lgbm_cl_battery_kw": sb_plain["battery_kw_trace"],
            "rule_cl_battery_kw": sb_rule["battery_kw_trace"],
        },
        index=test_eval_df.index,
    )
    trace_df.to_csv(config.STAGE7_REPORTS_DIR / "stage7_closed_loop_traces.csv")

    # Summary CSV ready for paper
    rows = []
    for r in results:
        rows.append(
            {
                "model": r["model"],
                "mode_a_macro_f1": r["mode_a_opt_soc"]["macro_f1"],
                "mode_a_accuracy": r["mode_a_opt_soc"]["accuracy"],
                "mode_b_macro_f1": r["mode_b_closed_loop"]["macro_f1"],
                "mode_b_accuracy": r["mode_b_closed_loop"]["accuracy"],
                "mode_b_f1_charge": r["mode_b_closed_loop"]["per_class"]["CHARGE"]["f1"],
                "mode_b_f1_hold": r["mode_b_closed_loop"]["per_class"]["HOLD"]["f1"],
                "mode_b_f1_discharge": r["mode_b_closed_loop"]["per_class"]["DISCHARGE"]["f1"],
                "mode_b_purchase_cost_yen": r["mode_b_closed_loop"]["purchase_cost_yen"],
                "mode_b_wear_cost_yen": r["mode_b_closed_loop"]["wear_cost_yen"],
                "mode_b_net_savings_yen": r["mode_b_closed_loop"]["net_savings_after_wear_yen"],
                "mode_b_oracle_capture_pct": r["mode_b_closed_loop"]["savings_capture_pct"],
            }
        )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(config.STAGE7_RESULTS_CSV, index=False)

    payload = {
        "evaluation_type": "ONE-SHOT FINAL TEST (no post-test changes)",
        "test_period": f"{test_eval_df.index.min()} to {test_eval_df.index.max()}",
        "test_total_hours": int(len(test_eval_df)),
        "test_valid_label_hours": int(test_valid.sum()),
        "test_model_ready_hours": int(len(X_test)),
        "trainval_rows": int(len(X_tv)),
        "trainval_cost_weights": w_tv_stats,
        "frozen_config_used": frozen,
        "baselines_cost_test": {
            "no_battery_purchase_cost_yen": round(lp_test_nobatt, 2),
            "historical_actual_purchase_cost_yen": round(lp_test_hist, 2),
            "lp_oracle_purchase_cost_yen": round(lp_test_purchase, 2),
            "lp_oracle_wear_cost_yen": round(lp_test_wear, 2),
            "lp_oracle_net_savings_after_wear_yen": round(lp_test_net_sav, 2),
        },
        "models": results,
    }
    config.STAGE7_RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_stage7_plot(results, sb_cw, test_eval_df, lp_test_net_sav)
    return payload


if __name__ == "__main__":
    out = run_stage7()
    print("STAGE 7 FINAL TEST COMPLETE!")
    print(pd.read_csv(config.STAGE7_RESULTS_CSV).to_string(index=False))
    print("\nBaselines (Test):", json.dumps(out["baselines_cost_test"], indent=2))
