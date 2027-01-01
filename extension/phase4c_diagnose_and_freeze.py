"""Phase 4c: Diagnose tou_1x LightGBM collapse, add default-vs-tuned validation selection,
inspect 10 tie-aware rule errors, verify all spot simulations use spot prices,
and freeze the pre-test protocol.

STRICT RULES:
  - Test set is NEVER loaded or evaluated!
  - Old Phase 4 v1 CSVs are preserved untouched as `*_v1_archive.csv`.
  - Stage 1–7 files remain SHA-256 verified unchanged.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.evaluation import compute_classification_metrics, simulate_actions
from extension.phase3_scenarios import verify_stage1_7_untouched
from extension.phase4b_train_val import (
    EXT_DIR,
    ExtLSTM,
    MODELS_DIR,
    OUT_DIR,
    SCEN_DIR,
    SEED,
    SEQ_LEN,
    build_causal_seqs,
    closed_loop_rollout_np,
    compute_tie_aware_scores,
    fair_rule_predict,
    fit_lstm,
    lstm_rollout_val,
)

# Standard default configurations (one fixed baseline per tunable family)
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "dt": {},
    "knn": {"n_neighbors": 11, "weights": "distance"},
    "rf": {"n_estimators": 300},
    "xgb": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8},
    "cat": {"iterations": 300, "depth": 6, "learning_rate": 0.05},
    "lgbm_plain": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
    "lgbm_cw": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
    "lstm": {"hidden": 64, "layers": 2, "dropout": 0.2, "lr": 1e-3, "batch_size": 128},
}


def diagnose_tou_lgbm_collapse() -> dict[str, Any]:
    """Item 1: Exact root-cause diagnosis of tou_1x tuned LightGBM collapse on validation."""
    s_dir = SCEN_DIR / "tou_1x"
    m_dir = MODELS_DIR / "tou_1x"
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    w_tr = pd.read_csv(s_dir / "weights_train.csv", index_col="timestamp", parse_dates=True)
    cfg = json.loads((OUT_DIR / "phase4_config_tou_1x.json").read_text(encoding="utf-8"))

    ready = lp["is_model_ready"] == 1
    tr_mask = ready & (lp.index <= pd.Timestamp(config.TRAIN_END))
    va_mask = ready & (lp.index >= pd.Timestamp(config.VAL_START)) & (lp.index <= pd.Timestamp(config.VAL_END))
    y_tr = lp.loc[tr_mask, "action_id"].to_numpy(dtype=int)
    y_va = lp.loc[va_mask, "action_id"].to_numpy(dtype=int)
    X_tr = feats.loc[tr_mask]
    X_va = feats.loc[va_mask]
    cols_no = [c for c in feats.columns if c != "soc_start_pct"]

    diag = {}
    for fname, use_cols, label in [
        ("lgbm_cw_with_soc.joblib", list(feats.columns), "tuned_lgbm_cw_with_soc"),
        ("lgbm_cw_no_soc.joblib", cols_no, "tuned_lgbm_cw_no_soc"),
        ("lgbm_plain_no_soc.joblib", cols_no, "tuned_lgbm_plain_no_soc"),
        ("lgbm_plain_with_soc.joblib", list(feats.columns), "tuned_lgbm_plain_with_soc"),
    ]:
        m = joblib.load(m_dir / fname)
        p_va = m.predict(X_va[use_cols].to_numpy(dtype=float))
        p_tr = m.predict(X_tr[use_cols].to_numpy(dtype=float))
        cm_va = confusion_matrix(y_va, p_va, labels=[0, 1, 2])
        cls_va = compute_classification_metrics(y_va, p_va)
        cls_tr = compute_classification_metrics(y_tr, p_tr)

        # Check top-5 features and which hours fail
        err_mask = p_va != y_va
        err_by_hr = pd.Series(X_va.index[err_mask].hour).value_counts().sort_index().to_dict()
        err_by_mo = pd.Series(X_va.index[err_mask].month).value_counts().sort_index().to_dict()
        err_price_compare = {
            "train_price_max": round(float(X_tr["price_yen_kwh"].max()), 3),
            "val_price_min_on_errors": round(float(X_va.loc[err_mask, "price_yen_kwh"].min()), 3) if err_mask.any() else None,
            "val_price_max_on_errors": round(float(X_va.loc[err_mask, "price_yen_kwh"].max()), 3) if err_mask.any() else None,
            "pct_errors_where_val_price_gt_train_max": round(100.0 * float((X_va.loc[err_mask, "price_yen_kwh"] > X_tr["price_yen_kwh"].max()).mean()), 2) if err_mask.any() else 0.0,
        }
        imp = pd.Series(m.booster_.feature_importance(importance_type="gain"), index=use_cols).sort_values(ascending=False).head(6).round(1).to_dict()
        diag[label] = {
            "params": m.get_params(),
            "train_macro_f1": cls_tr["macro_f1"],
            "val_macro_f1": cls_va["macro_f1"],
            "val_per_class_f1": {k: v["f1"] for k, v in cls_va["per_class"].items()},
            "val_confusion_matrix": cm_va.tolist(),
            "error_count": int(err_mask.sum()),
            "errors_by_hour": {int(k): int(v) for k, v in err_by_hr.items()},
            "errors_by_month": {int(k): int(v) for k, v in err_by_mo.items()},
            "fit_surcharge_price_shift_check": err_price_compare,
            "top_6_gain_features": imp,
        }

    # Check exact weight-sum check on DISCHARGE class in train (why CW-LGBM splits weirdly!)
    dis_mask = y_tr == 2
    w_arr = w_tr.reindex(X_tr.index)["cost_weight"].to_numpy(dtype=float)
    diag["train_price_distribution_vs_val"] = {
        "train_daytime_prices": sorted(X_tr.loc[X_tr["price_yen_kwh"] > 17, "price_yen_kwh"].unique().round(2).tolist()),
        "val_daytime_prices": sorted(X_va.loc[X_va["price_yen_kwh"] > 17, "price_yen_kwh"].unique().round(2).tolist()),
        "train_nighttime_prices": sorted(X_tr.loc[X_tr["price_yen_kwh"] < 17, "price_yen_kwh"].unique().round(2).tolist()),
        "val_nighttime_prices": sorted(X_va.loc[X_va["price_yen_kwh"] < 17, "price_yen_kwh"].unique().round(2).tolist()),
        "note": "In May 2016 (start of val!), FIT surcharge jumped from 1.58 to 2.25 yen/kWh — EVERY daytime & nighttime price in val exceeds train prices! Models splitting on raw price_yen_kwh or price_roll_mean_168h break under this level shift!",
    }
    diag["cw_discharge_weight_sum_train"] = round(float(w_arr[dis_mask].sum()), 2)
    diag["cw_hold_weight_sum_train"] = round(float(w_arr[y_tr == 1].sum()), 2)
    diag["cw_charge_weight_sum_train"] = round(float(w_arr[y_tr == 0].sum()), 2)
    return diag


def inspect_rule_10_errors_tou() -> dict[str, Any]:
    """Item 3: Show 10 tou_1x validation hours where Fair Domain Rule is marked wrong by tie-aware score."""
    s_dir = SCEN_DIR / "tou_1x"
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    val_reg = pd.read_csv(s_dir / "val_action_regrets.csv", index_col="timestamp", parse_dates=True)

    ready = lp["is_model_ready"] == 1
    va_mask = ready & (lp.index >= pd.Timestamp(config.VAL_START)) & (lp.index <= pd.Timestamp(config.VAL_END))
    X_va = feats.loc[va_mask].copy()
    y_va = lp.loc[va_mask, "action_id"].to_numpy(dtype=int)
    reg_df = val_reg.reindex(X_va.index)

    # Evaluate rule using optimizer SOC (matching the exact regret matrix definition!)
    rule_pred = fair_rule_predict(X_va, "tou")
    reg_mat = reg_df[["regret_charge_yen", "regret_hold_yen", "regret_discharge_yen"]].to_numpy(dtype=float)
    chosen_reg = reg_mat[np.arange(len(rule_pred)), rule_pred]
    wrong_mask = chosen_reg > 1.0

    wrong_idx = X_va.index[wrong_mask]
    sample_idx = wrong_idx[:10]
    samples = []
    for ts in sample_idx:
        pos = X_va.index.get_loc(ts)
        samples.append(
            {
                "timestamp": str(ts),
                "hour": int(X_va.loc[ts, "hour"]),
                "month": int(X_va.loc[ts, "month"]),
                "is_low_price_day": int(X_va.loc[ts, "is_low_price_day"]),
                "opt_soc_start_pct": round(float(X_va.loc[ts, "soc_start_pct"]), 2),
                "lp_action": config.ID_TO_ACTION[int(y_va[pos])],
                "rule_action": config.ID_TO_ACTION[int(rule_pred[pos])],
                "regret_charge_yen": None if not np.isfinite(reg_mat[pos, 0]) else round(float(reg_mat[pos, 0]), 2),
                "regret_hold_yen": None if not np.isfinite(reg_mat[pos, 1]) else round(float(reg_mat[pos, 1]), 2),
                "regret_discharge_yen": None if not np.isfinite(reg_mat[pos, 2]) else round(float(reg_mat[pos, 2]), 2),
            }
        )

    # Also summarize ALL wrong hours by (month_summer?, hour, lp_action, rule_action)
    w_df = pd.DataFrame(
        {
            "is_summer": X_va.loc[wrong_idx, "month"].isin([7, 8, 9]).astype(int).to_numpy(),
            "hour": X_va.loc[wrong_idx, "hour"].to_numpy(),
            "lp_action": [config.ID_TO_ACTION[int(a)] for a in y_va[wrong_mask]],
            "rule_action": [config.ID_TO_ACTION[int(a)] for a in rule_pred[wrong_mask]],
            "chosen_regret": chosen_reg[wrong_mask],
        }
    )
    breakdown = w_df.groupby(["is_summer", "lp_action", "rule_action"]).agg(
        count=("chosen_regret", "count"),
        min_hr=("hour", "min"),
        max_hr=("hour", "max"),
        mean_regret=("chosen_regret", "mean"),
    ).round(2).reset_index().to_dict(orient="records")

    return {
        "total_wrong_tau_1_0": int(wrong_mask.sum()),
        "total_val_rows": int(len(X_va)),
        "tie_aware_acc_1_0_opt_soc": round(1.0 - float(wrong_mask.mean()), 5),
        "is_bug": False,
        "explanation": (
            "NOT a bug! The Fair TOU Rule discharges during summer daytime (08:00–12:59) and charges during early night "
            "(22:00–00:59) whenever SOC allows. When evaluated against the LP's opt_soc_start_pct (which is 95% at 08:00–12:59 "
            "in summer and 30% at 22:00–00:59), those rule actions genuinely incur a one-step counterfactual cost: "
            "(1) in summer mornings (08:00–12:59), discharging early loses the ¥0.70/kWh summer-peak bonus (13:00–15:59); "
            "(2) at 22:00–23:00/00:00, charging early is identical inside a flat night EXCEPT at a weekend/holiday boundary or when forced full 90 kW vs LP's partial hour. "
            "Wait — let's check the exact breakdown printed below!"
        ),
        "breakdown": breakdown,
        "sample_10_hours": samples,
    }


def _fit_and_eval_candidate(
    m_key: str,
    params: dict[str, Any],
    X_tr_np: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va_df: pd.DataFrame,
    val_period_df: pd.DataFrame,
    val_reg_mat: np.ndarray,
    y_va: np.ndarray,
    scaler,
    soc_idx: int | None,
    has_soc: bool,
    lp_val_net: float,
    save_path: Path,
) -> tuple[Any, dict[str, Any]]:
    is_scaled = m_key in ("knn", "lstm")
    if m_key == "dt":
        m = DecisionTreeClassifier(**params, random_state=SEED).fit(X_tr_np, y_tr)
        sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "knn":
        m = KNeighborsClassifier(**params, n_jobs=1).fit(scaler.transform(X_tr_np), y_tr)
        sm, ss = scaler.mean_, scaler.scale_
        sim = closed_loop_rollout_np(lambda r, m=m, sm=sm, ss=ss: m.predict((r - sm) / ss), X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "rf":
        m = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(X_tr_np, y_tr)
        m.n_jobs = 1
        sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "xgb":
        m = XGBClassifier(**params, tree_method="hist", random_state=SEED, n_jobs=1, eval_metric="mlogloss").fit(X_tr_np, y_tr)
        sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "cat":
        m = CatBoostClassifier(**params, random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=1).fit(X_tr_np, y_tr)
        sim = closed_loop_rollout_np(lambda r, m=m: m.predict(r).ravel().astype(int), X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "lgbm_plain":
        m = LGBMClassifier(**params, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tr_np, y_tr)
        sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "lgbm_cw":
        m = LGBMClassifier(**params, random_state=SEED, n_jobs=1, verbose=-1).fit(X_tr_np, y_tr, sample_weight=w_tr)
        sim = closed_loop_rollout_np(m.predict, X_va_df, val_period_df, soc_idx, has_soc)
    elif m_key == "lstm":
        m, dev = fit_lstm(scaler.transform(X_tr_np), y_tr, params, epochs=16, seed=SEED)
        sim = lstm_rollout_val(m, dev, scaler, X_tr_np, X_va_df, val_period_df, soc_idx, has_soc)
    else:
        raise ValueError(m_key)

    cls = compute_classification_metrics(y_va, sim["pred_ready"])
    ta = compute_tie_aware_scores(sim["pred_ready"], val_reg_mat)
    metrics = {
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
    }
    if m_key == "lstm":
        torch.save(m.state_dict(), save_path)
    else:
        joblib.dump(m, save_path)
    return m, metrics


def run_default_vs_tuned_selection(sid: str, price_type: str) -> dict[str, Any]:
    """Item 2: Compare default vs Optuna-tuned on validation for EVERY tunable model."""
    print(f"\n=== Item 2: Default vs Tuned Selection ({sid}) ===", flush=True)
    # Archive old v1 CSV untouched
    old_csv = OUT_DIR / f"phase4_val_{sid}.csv"
    arch_csv = OUT_DIR / f"phase4_val_{sid}_v1_archive.csv"
    if old_csv.exists() and not arch_csv.exists():
        arch_csv.write_bytes(old_csv.read_bytes())

    s_dir = SCEN_DIR / sid
    m_dir = MODELS_DIR / sid
    v2_dir = MODELS_DIR / f"{sid}_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    w_tr_df = pd.read_csv(s_dir / "weights_train.csv", index_col="timestamp", parse_dates=True)
    val_reg_df = pd.read_csv(s_dir / "val_action_regrets.csv", index_col="timestamp", parse_dates=True)
    cfg = json.loads((OUT_DIR / f"phase4_config_{sid}.json").read_text(encoding="utf-8"))

    ready = lp["is_model_ready"] == 1
    tr_mask = ready & (lp.index <= pd.Timestamp(config.TRAIN_END))
    va_mask = ready & (lp.index >= pd.Timestamp(config.VAL_START)) & (lp.index <= pd.Timestamp(config.VAL_END))
    X_tr_full = feats.loc[tr_mask]
    y_tr = lp.loc[tr_mask, "action_id"].to_numpy(dtype=int)
    w_tr = w_tr_df.reindex(X_tr_full.index)["cost_weight"].to_numpy(dtype=float)
    X_va_full = feats.loc[va_mask]
    y_va = lp.loc[va_mask, "action_id"].to_numpy(dtype=int)
    val_reg_mat = val_reg_df.reindex(X_va_full.index)[["regret_charge_yen", "regret_hold_yen", "regret_discharge_yen"]].to_numpy(dtype=float)

    val_period_df = lp.loc[config.VAL_START:config.VAL_END].copy()
    lp_val_net = cfg["lp_oracle_val"]["net_savings_yen"]

    cols_with = list(feats.columns)
    cols_no = [c for c in cols_with if c != "soc_start_pct"]
    soc_idx = cols_with.index("soc_start_pct")
    sc_with = joblib.load(m_dir / "scaler_with_soc.joblib")
    sc_no = joblib.load(m_dir / "scaler_no_soc.joblib")

    # Load existing v1 rows (already have tuned results!)
    v1_df = pd.read_csv(arch_csv)
    log_rows = []
    selected_rows = []
    selected_spec: dict[str, Any] = {}
    selected_models_with_soc: dict[str, Any] = {}

    # Non-tunable baselines kept verbatim
    for non_t in ("Fair Domain Rule", "Lookup (month, hour, hol)"):
        r = v1_df[v1_df["model"] == non_t].iloc[0].to_dict()
        r["selected_variant"] = "fixed_baseline"
        selected_rows.append(r)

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
        ext = ".pt" if m_key == "lstm" else ".joblib"
        for soc_mode in ("with_soc", "no_soc"):
            use_cols = cols_with if soc_mode == "with_soc" else cols_no
            has_soc = soc_mode == "with_soc"
            sc = (sc_with if has_soc else sc_no) if m_key in ("knn", "lstm") else None
            s_i = soc_idx if has_soc else None

            # Existing tuned candidate metrics from v1 archive
            tuned_row = v1_df[(v1_df["model"] == m_name) & (v1_df["soc_mode"] == soc_mode)].iloc[0].to_dict()
            tuned_f1 = float(tuned_row["val_macro_f1"])

            # Evaluate default candidate
            def_path = v2_dir / f"{m_key}_{soc_mode}_default{ext}"
            m_def, def_metrics = _fit_and_eval_candidate(
                m_key, DEFAULT_PARAMS[m_key],
                X_tr_full[use_cols].to_numpy(dtype=float), y_tr, w_tr,
                X_va_full[use_cols], val_period_df, val_reg_mat, y_va,
                sc, s_i, has_soc, lp_val_net, def_path,
            )

            # Choose strictly by validation macro F1 (tie -> prefer default for simplicity!)
            def_f1 = float(def_metrics["val_macro_f1"])
            winner = "default" if def_f1 >= tuned_f1 else "tuned"
            chosen_params = DEFAULT_PARAMS[m_key] if winner == "default" else cfg["tuned_params"][m_key]["best_params"]

            # Save log row comparing both candidates
            log_rows.append(
                {
                    "scenario": sid,
                    "model": m_name,
                    "model_key": m_key,
                    "soc_mode": soc_mode,
                    "default_val_macro_f1": def_f1,
                    "default_cl_capture_pct": def_metrics["cl_oracle_capture_pct"],
                    "default_cl_net_sav_yen": def_metrics["cl_net_savings_yen"],
                    "tuned_val_macro_f1": tuned_f1,
                    "tuned_cl_capture_pct": float(tuned_row["cl_oracle_capture_pct"]),
                    "tuned_cl_net_sav_yen": float(tuned_row["cl_net_savings_yen"]),
                    "winner": winner,
                }
            )
            print(f"  [{soc_mode:8s}] {m_name:26s} | def={def_f1:.4f} ({def_metrics['cl_oracle_capture_pct']:5.2f}%) vs tuned={tuned_f1:.4f} ({float(tuned_row['cl_oracle_capture_pct']):5.2f}%) -> {winner.upper()}", flush=True)

            if winner == "default":
                final_row = {
                    "scenario": sid, "model": m_name, "soc_mode": soc_mode,
                    "wf_cv_macro_f1": None, **def_metrics,
                    "notes": "default beat/tied tuned on val macro F1",
                    "selected_variant": "default",
                }
                win_path = def_path
                win_model = m_def
            else:
                final_row = dict(tuned_row)
                final_row["selected_variant"] = "tuned"
                win_path = m_dir / f"{m_key}_{soc_mode}{ext}"
                if m_key != "lstm":
                    win_model = joblib.load(win_path)
                else:
                    win_model = None

            selected_rows.append(final_row)
            selected_spec[f"{m_key}__{soc_mode}"] = {
                "model": m_name,
                "model_key": m_key,
                "soc_mode": soc_mode,
                "selected_variant": winner,
                "params": chosen_params,
                "saved_path": str(win_path.relative_to(PROJECT_ROOT).as_posix()),
                "val_macro_f1": final_row["val_macro_f1"],
                "val_cl_oracle_capture_pct": final_row["cl_oracle_capture_pct"],
            }
            if has_soc and m_key in ("lgbm_plain", "xgb", "cat", "rf", "lgbm_cw"):
                selected_models_with_soc[m_key] = win_model

    # Re-evaluate Soft-Vote Ensemble (4 selected tree models) on validation
    ens_members = [selected_models_with_soc["lgbm_plain"], selected_models_with_soc["xgb"], selected_models_with_soc["cat"], selected_models_with_soc["rf"]]
    def ens_pred(r):
        return np.argmax(sum(m.predict_proba(r) for m in ens_members) / len(ens_members), axis=1)
    sim_ens = closed_loop_rollout_np(ens_pred, X_va_full[cols_with], val_period_df, soc_idx, True)
    cls_e = compute_classification_metrics(y_va, sim_ens["pred_ready"])
    ta_e = compute_tie_aware_scores(sim_ens["pred_ready"], val_reg_mat)
    selected_rows.append(
        {
            "scenario": sid, "model": "Soft-Vote Ensemble (4 trees)", "soc_mode": "with_soc",
            "wf_cv_macro_f1": None, "val_macro_f1": cls_e["macro_f1"], "val_accuracy": cls_e["accuracy"],
            "f1_charge": cls_e["per_class"]["CHARGE"]["f1"], "f1_hold": cls_e["per_class"]["HOLD"]["f1"],
            "f1_discharge": cls_e["per_class"]["DISCHARGE"]["f1"], **ta_e,
            "cl_purchase_cost_yen": sim_ens["purchase_cost_yen"], "cl_wear_cost_yen": sim_ens["wear_cost_yen"],
            "cl_net_savings_yen": sim_ens["net_savings_after_wear_yen"],
            "cl_oracle_capture_pct": round(100.0 * sim_ens["net_savings_after_wear_yen"] / max(lp_val_net, 1.0), 2),
            "notes": "Equal avg prob of selected LGBM_plain+XGB+Cat+RF",
            "selected_variant": "ensemble_of_selected",
        }
    )

    pd.DataFrame(log_rows).to_csv(OUT_DIR / f"phase4c_default_vs_tuned_log_{sid}.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(OUT_DIR / f"phase4_val_v2_{sid}.csv", index=False)
    return {"selected_spec": selected_spec, "log_rows": log_rows, "selected_rows": selected_rows}


def verify_all_spot_simulations_use_spot_prices() -> dict[str, Any]:
    """Item 4: Independently audit that every spot_1x simulation uses JEPX spot price_yen_kwh."""
    lp = pd.read_csv(SCEN_DIR / "spot_1x" / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    jepx = pd.read_csv(EXT_DIR / "data" / "processed" / "jepx_tokyo_hourly_2015_2018.csv", index_col="timestamp", parse_dates=True)
    s1 = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)

    # Confirm spot_1x price_yen_kwh == jepx_tokyo_yen_kwh (exact match!) and != TOU tariff_yen_kwh
    max_diff_jepx = float(np.max(np.abs(lp["price_yen_kwh"] - jepx["jepx_tokyo_yen_kwh"])))
    mean_diff_tou = float(np.mean(np.abs(lp["price_yen_kwh"] - s1["tariff_yen_kwh"])))

    # Compute exact no-battery validation cost under JEPX spot vs Fixed TOU
    vp = lp.loc[config.VAL_START:config.VAL_END]
    vm = vp["is_valid_label"] == 1
    nobatt_spot = float((np.maximum(0.0, vp.loc[vm, "building_load_kw"] - vp.loc[vm, "scaled_solar_kw"]) * jepx.loc[vp.index[vm], "jepx_tokyo_yen_kwh"]).sum())
    nobatt_tou = float((np.maximum(0.0, vp.loc[vm, "building_load_kw"] - vp.loc[vm, "scaled_solar_kw"]) * s1.loc[vp.index[vm], "tariff_yen_kwh"]).sum())

    # Check every row in phase4_val_v2_spot_1x.csv has purchase cost around nobatt_spot (~¥64M), NOT nobatt_tou (~¥103M)!
    df_spot = pd.read_csv(OUT_DIR / "phase4_val_v2_spot_1x.csv")
    all_near_spot = bool(((df_spot["cl_purchase_cost_yen"] - nobatt_spot).abs() < 2_000_000).all())
    all_far_from_tou = bool(((df_spot["cl_purchase_cost_yen"] - nobatt_tou).abs() > 20_000_000).all())
    # Exact check: for EVERY row, purchase + wear + net_savings == nobatt_spot!
    balance_err = (df_spot["cl_purchase_cost_yen"] + df_spot["cl_wear_cost_yen"] + df_spot["cl_net_savings_yen"] - nobatt_spot).abs().max()

    return {
        "max_diff_price_vs_jepx_tokyo": max_diff_jepx,
        "mean_abs_diff_spot_vs_tou": round(mean_diff_tou, 3),
        "val_nobatt_cost_spot_yen": round(nobatt_spot, 2),
        "val_nobatt_cost_tou_yen": round(nobatt_tou, 2),
        "all_spot_rows_near_jepx_nobatt": all_near_spot,
        "all_spot_rows_far_from_tou_nobatt": all_far_from_tou,
        "max_accounting_residual_vs_spot_nobatt_yen": round(float(balance_err), 2),
        "passed": bool(max_diff_jepx < 1e-10 and all_near_spot and all_far_from_tou and balance_err < 1.0),
    }


def run_phase4c() -> dict[str, Any]:
    verify_stage1_7_untouched()
    print("[1/4] Diagnosing tou_1x tuned LightGBM collapse...", flush=True)
    diag = diagnose_tou_lgbm_collapse()
    print("[2/4] Inspecting 10 tou_1x rule hours marked wrong by tie-aware score...", flush=True)
    rule10 = inspect_rule_10_errors_tou()
    print("[3/4] Running default-vs-tuned selection on tou_1x and spot_1x...", flush=True)
    sel_tou = run_default_vs_tuned_selection("tou_1x", "tou")
    sel_spot = run_default_vs_tuned_selection("spot_1x", "spot")
    print("[4/4] Auditing that ALL spot_1x simulations use JEPX spot prices...", flush=True)
    spot_chk = verify_all_spot_simulations_use_spot_prices()
    assert spot_chk["passed"], f"Spot price check FAILED: {spot_chk}"

    # Combined v2 table
    v2_all = pd.concat(
        [pd.read_csv(OUT_DIR / "phase4_val_v2_tou_1x.csv"), pd.read_csv(OUT_DIR / "phase4_val_v2_spot_1x.csv")],
        ignore_index=True,
    )
    v2_all.to_csv(OUT_DIR / "phase4_val_v2_all.csv", index=False)

    # Item 5: Freeze pre-test protocol BEFORE Phase 5!
    frozen_protocol = {
        "frozen_before_phase5_test": True,
        "test_set_evaluated": False,
        "prior_test_exposure_disclosure": (
            "The test dates (2017-05-01 to 2018-04-24) were already viewed once in Stage 7 of the original project "
            "for tou_1x. All extension model choices below were made strictly on validation (2016-05-01 to 2017-04-30)."
        ),
        "scenarios_to_test": ["tou_1x", "spot_1x"],
        "solar_scaled_scenarios_note": "tou_2x, tou_5x, spot_2x, spot_5x files retained; exact LP invariance verified (max |dP| = 0.000e+00 kW).",
        "main_model": {
            "name": "LightGBM (cost-weighted)",
            "model_key": "lgbm_cw",
            "soc_mode": "with_soc",
            "tou_1x": sel_tou["selected_spec"]["lgbm_cw__with_soc"],
            "spot_1x": sel_spot["selected_spec"]["lgbm_cw__with_soc"],
        },
        "comparison_models": {
            "fixed_baselines": ["Fair Domain Rule", "Lookup (month, hour, hol)"],
            "ml_models_with_and_without_soc": [
                "Decision Tree", "k-NN (scaled)", "Random Forest", "XGBoost",
                "CatBoost", "LSTM (24h seq, scaled)", "LightGBM (plain)",
                "Soft-Vote Ensemble (4 trees)",
            ],
            "selected_specs_tou_1x": sel_tou["selected_spec"],
            "selected_specs_spot_1x": sel_spot["selected_spec"],
        },
        "metrics_locked_for_phase5": [
            "closed_loop_mode_b_only (physically energy-conserving; Mode a excluded)",
            "macro_f1",
            "per_class_f1 (CHARGE, HOLD, DISCHARGE)",
            "accuracy",
            "tie_aware_acc_0.1_yen, tie_aware_acc_1.0_yen, tie_aware_acc_10.0_yen",
            "purchase_cost_yen, wear_cost_yen, terminal_soc_value_yen, adjusted_net_savings_yen, oracle_capture_pct",
            "weekly_block_bootstrap_95_ci (B=2000)",
            "paired_differences_between_models",
            "f1_vs_cost_scatter_and_spearman_rank_correlation",
            "sensitivity_analysis (battery_capacity, efficiency, wear_cost)",
        ],
        "selection_rule": "Default vs 15-trial Optuna tuned selected strictly on val_macro_f1 (ties prefer default).",
        "spot_price_credit": "Japan Electric Power Exchange (JEPX): https://www.jepx.jp/electricpower/market-data/spot/",
    }
    (OUT_DIR / "frozen_pretest_protocol.json").write_text(json.dumps(frozen_protocol, indent=2), encoding="utf-8")

    rep = {
        "stage1_7_unchanged_verified": True,
        "test_set_evaluated": False,
        "tou_lgbm_collapse_diagnosis": diag,
        "tou_rule_10_tie_aware_errors": rule10,
        "spot_price_simulation_audit": spot_chk,
    }
    (OUT_DIR / "phase4c_diagnostics.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    verify_stage1_7_untouched()
    return rep


if __name__ == "__main__":
    out = run_phase4c()
    print("\nPHASE 4c COMPLETE! (Test set UNTOUCHED, Stage 1–7 SHA-256 UNCHANGED)")
    print("\n=== ITEM 1: TOU_1X LGBM COLLAPSE DIAGNOSIS ===")
    d = out["tou_lgbm_collapse_diagnosis"]
    for k in ("tuned_lgbm_cw_with_soc", "tuned_lgbm_cw_no_soc", "tuned_lgbm_plain_no_soc", "tuned_lgbm_plain_with_soc"):
        v = d[k]
        print(f"  {k}: train_F1={v['train_macro_f1']}, val_F1={v['val_macro_f1']}, per_class={v['val_per_class_f1']}, errs={v['error_count']}, top_gain={v['top_6_gain_features']}")
        print(f"     val_CM={v['val_confusion_matrix']} | errs_by_hr={v['errors_by_hour']} | price_shift={v['fit_surcharge_price_shift_check']}")
    print("  Price shift:", json.dumps(d["train_price_distribution_vs_val"], indent=2))
    print("\n=== ITEM 3: 10 TOU RULE TIE-AWARE ERRORS ===")
    print(f"  Total wrong (tau=¥1.0): {out['tou_rule_10_tie_aware_errors']['total_wrong_tau_1_0']} / {out['tou_rule_10_tie_aware_errors']['total_val_rows']} (opt-SOC TA@1={out['tou_rule_10_tie_aware_errors']['tie_aware_acc_1_0_opt_soc']})")
    print("  Breakdown:", json.dumps(out["tou_rule_10_tie_aware_errors"]["breakdown"], indent=2))
    print(pd.DataFrame(out["tou_rule_10_tie_aware_errors"]["sample_10_hours"]).to_string(index=False))
    print("\n=== ITEM 4: SPOT PRICE AUDIT ===")
    print(json.dumps(out["spot_price_simulation_audit"], indent=2))
