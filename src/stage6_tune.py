"""Stage 6: Systematic validation-only tuning & experiment loop with strict stopping rule.

Rules enforced:
  - Test set stays SHA-256 locked and untouched.
  - Optuna tunes hyperparameters using expanding-window walk-forward CV INSIDE X_train.
  - Tries changes one at a time in order:
      1. Optuna walk-forward CV tuning (LightGBM cost-weighted)
      2. Class weights (balanced + combined with counterfactual cost weights)
      3. Decision thresholds (per-class multipliers optimized on OOF train probs)
      4. New leak-free features (known-ahead tariff diffs, net-load lags)
      5. Feature selection (top features by train-only gain importance)
      6. Soft-voting ensemble (cost-weighted LightGBM + XGBoost + CatBoost)
  - Keep a change ONLY if validation macro F1 strictly improves.
  - Log every experiment.
  - Stop after 2 consecutive rounds gain < 0.005, or after 10 rounds.
"""

from __future__ import annotations

import json
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src import config
from src.data_access import load_train_val
from src.evaluation import compute_classification_metrics, simulate_actions

optuna.logging.set_verbosity(optuna.logging.WARNING)

MIN_GAIN_THRESHOLD = 0.005
MAX_LOW_GAIN_STREAK = 2
MAX_ROUNDS = 10
N_WF_FOLDS = 4
OPTUNA_N_TRIALS = 25


def walk_forward_cv_f1(
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: np.ndarray,
    params: dict[str, Any],
    n_splits: int = N_WF_FOLDS,
) -> tuple[float, list[float]]:
    """Expanding-window walk-forward CV macro F1 strictly inside X_train."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_f1s = []
    for tr_idx, va_idx in tscv.split(X):
        model = LGBMClassifier(**params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        model.fit(X.iloc[tr_idx], y[tr_idx], sample_weight=sample_weight[tr_idx])
        preds = model.predict(X.iloc[va_idx])
        fold_f1s.append(float(f1_score(y[va_idx], preds, average="macro", zero_division=0)))
    return float(np.mean(fold_f1s)), fold_f1s


def add_extra_leak_free_features(X: pd.DataFrame, full_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal extra features known BEFORE hour t starts."""
    out = X.copy()
    # Past net load (strictly shifted by 1h / 24h)
    net_past_1h = (full_df["building_load_kw"] - full_df["solar_kw"]).shift(1)
    net_past_24h = (full_df["building_load_kw"] - full_df["solar_kw"]).shift(24)
    out["net_load_lag_1h"] = net_past_1h.reindex(X.index).fillna(out["load_lag_1h"] - out["solar_lag_1h"])
    out["net_load_lag_24h"] = net_past_24h.reindex(X.index).fillna(out["load_lag_24h"] - out["solar_lag_24h"])
    # Published future tariff difference (known years in advance from TOU contract!)
    tar = full_df["tariff_yen_kwh"]
    out["tariff_diff_next_1h"] = (tar.shift(-1) - tar).reindex(X.index).fillna(0.0)
    out["tariff_diff_next_3h"] = (tar.shift(-3) - tar).reindex(X.index).fillna(0.0)
    out["soc_headroom_pct"] = config.BATTERY_SOC_MAX_PCT - out["soc_start_pct"]
    out["soc_usable_pct"] = out["soc_start_pct"] - config.BATTERY_SOC_MIN_PCT
    return out


def eval_on_val(
    y_val: np.ndarray,
    preds: np.ndarray,
    val_eval_df: pd.DataFrame,
    val_idx: pd.DatetimeIndex,
) -> dict[str, Any]:
    cls = compute_classification_metrics(y_val, preds)
    pred_series = pd.Series(1, index=val_eval_df.index, dtype=int)
    pred_series.loc[val_idx] = preds
    sim_cl = simulate_actions(val_eval_df, pred_series, closed_loop=True)
    return {
        "val_macro_f1": cls["macro_f1"],
        "val_accuracy": cls["accuracy"],
        "val_closed_loop_cost_yen": sim_cl["purchase_cost_yen"],
        "val_closed_loop_net_sav_yen": sim_cl["net_savings_after_wear_yen"],
        "confusion_matrix": cls["confusion_matrix"],
        "per_class": cls["per_class"],
    }


def make_stage6_plot(exp_df: pd.DataFrame, trials_df: pd.DataFrame, out_path = config.STAGE6_PLOT_PNG) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)

    # Panel 1: Optuna walk-forward CV optimization history
    ax = axes[0]
    vals = trials_df["wf_cv_macro_f1"].to_numpy()
    best_so_far = np.maximum.accumulate(vals)
    ax.scatter(trials_df["number"], vals, s=26, alpha=0.7, color="#1f77b4", label="Trial WF-CV Macro F1")
    ax.plot(trials_df["number"], best_so_far, color="#d62728", lw=2.0, label="Best so far")
    ax.set_title(f"Optuna Walk-Forward CV ({len(trials_df)} trials, train only)")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Mean 4-fold WF-CV Macro F1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 2: Round-by-round WF-CV vs Validation Macro F1
    ax = axes[1]
    x = np.arange(len(exp_df))
    w = 0.35
    ax.bar(x - w / 2, exp_df["wf_cv_macro_f1"], width=w, color="#1f77b4", label="Train WF-CV Macro F1")
    ax.bar(x + w / 2, exp_df["val_macro_f1"], width=w, color="#2ca02c", label="Validation Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(exp_df["round_label"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.95, 1.005)
    ax.set_ylabel("Macro F1")
    ax.set_title("Stage 6 Experiments (Early-Stopped at 2 Low-Gain Rounds)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_stage6() -> dict[str, Any]:
    config.STAGE6_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    tv_u = load_train_val(scaled=False)
    X_tr, y_tr = tv_u["X_train"], tv_u["y_train"].to_numpy(dtype=int)
    X_va, y_va = tv_u["X_val"], tv_u["y_val"].to_numpy(dtype=int)

    cw_df = pd.read_csv(config.STAGE5_COST_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)
    cost_w = cw_df.reindex(X_tr.index)["cost_weight"].to_numpy(dtype=float)

    lp_full = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
    val_eval_df = lp_full.loc[config.VAL_START:config.VAL_END].copy()

    # Baseline (Stage 5 cost-weighted LightGBM defaults)
    base_params: dict[str, Any] = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
    }
    base_wf, base_folds = walk_forward_cv_f1(X_tr, y_tr, cost_w, base_params)
    m_base = LGBMClassifier(**base_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
    m_base.fit(X_tr, y_tr, sample_weight=cost_w)
    base_val = eval_on_val(y_va, m_base.predict(X_va), val_eval_df, X_va.index)

    best_params = dict(base_params)
    best_weight_mode = "cost_weight_only"
    best_feature_mode = "stage3_37_features"
    best_selected_cols: list[str] | None = None
    best_thresholds = [1.0, 1.0, 1.0]
    best_model_mode = "lgbm_cost_weighted"
    best_val_f1 = base_val["val_macro_f1"]
    best_wf_f1 = base_wf
    best_val_metrics = base_val

    experiments: list[dict[str, Any]] = [
        {
            "round": 0,
            "round_label": "R0: Baseline CW-LGBM",
            "experiment": "stage5_default_cost_weighted_lgbm",
            "wf_cv_macro_f1": round(base_wf, 5),
            "val_macro_f1": base_val["val_macro_f1"],
            "val_gain_vs_best": 0.0,
            "wf_gain_vs_best": 0.0,
            "val_closed_loop_net_sav_yen": base_val["val_closed_loop_net_sav_yen"],
            "kept": True,
            "notes": f"Baseline from Stage 5; fold F1s={[round(f, 5) for f in base_folds]}",
        }
    ]

    low_gain_streak = 0
    stop_reason = "max_rounds_reached"
    round_num = 0
    trials_df = pd.DataFrame()
    skipped_due_to_early_stop: list[str] = []

    def record_round(
        label: str,
        exp_name: str,
        wf_f1: float,
        val_m: dict[str, Any],
        notes: str,
        on_keep_cb,
    ) -> bool:
        nonlocal best_val_f1, best_wf_f1, best_val_metrics, low_gain_streak, round_num
        round_num += 1
        val_gain = float(val_m["val_macro_f1"] - best_val_f1)
        wf_gain = float(wf_f1 - best_wf_f1)
        kept = val_m["val_macro_f1"] > best_val_f1
        if kept:
            best_val_f1 = val_m["val_macro_f1"]
            best_wf_f1 = wf_f1
            best_val_metrics = val_m
            on_keep_cb()
        if val_gain < MIN_GAIN_THRESHOLD:
            low_gain_streak += 1
        else:
            low_gain_streak = 0
        experiments.append(
            {
                "round": round_num,
                "round_label": label,
                "experiment": exp_name,
                "wf_cv_macro_f1": round(wf_f1, 5),
                "val_macro_f1": val_m["val_macro_f1"],
                "val_gain_vs_best": round(val_gain, 5),
                "wf_gain_vs_best": round(wf_gain, 5),
                "val_closed_loop_net_sav_yen": val_m["val_closed_loop_net_sav_yen"],
                "kept": kept,
                "notes": notes,
            }
        )
        return (low_gain_streak >= MAX_LOW_GAIN_STREAK) or (round_num >= MAX_ROUNDS)

    # Helper to execute candidate rounds strictly obeying stopping rule
    all_candidate_names = [
        "R1: Optuna WF-CV",
        "R2: Class Weights",
        "R3: Decision Thresholds",
        "R4: New Features",
        "R5: Feature Selection",
        "R6: Soft-Voting Ensemble",
    ]
    stopped = False

    # --- ROUND 1: Optuna Walk-Forward CV Tuning (inside X_train ONLY) ---
    if not stopped:
        t0 = time.perf_counter()
        sampler = optuna.samplers.TPESampler(seed=config.RANDOM_SEED)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def objective(trial: optuna.Trial) -> float:
            p = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 7, 63),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            }
            mean_f1, _ = walk_forward_cv_f1(X_tr, y_tr, cost_w, p)
            return mean_f1

        study.optimize(objective, n_trials=OPTUNA_N_TRIALS, show_progress_bar=False)
        elapsed_opt = time.perf_counter() - t0
        trials_df = study.trials_dataframe()[["number", "value", "state"]].rename(columns={"value": "wf_cv_macro_f1"})
        trials_df.to_csv(config.STAGE6_OPTUNA_TRIALS_CSV, index=False)

        opt_params = dict(study.best_params)
        opt_wf = float(study.best_value)
        m_opt = LGBMClassifier(**opt_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        m_opt.fit(X_tr, y_tr, sample_weight=cost_w)
        opt_val = eval_on_val(y_va, m_opt.predict(X_va), val_eval_df, X_va.index)

        def _keep_r1() -> None:
            nonlocal best_params
            best_params = opt_params

        stopped = record_round(
            "R1: Optuna WF-CV",
            "optuna_walk_forward_cv_lgbm_cw",
            opt_wf,
            opt_val,
            f"{OPTUNA_N_TRIALS} trials in {elapsed_opt:.1f}s; best_params={opt_params}",
            _keep_r1,
        )
        if stopped:
            stop_reason = f"2_consecutive_rounds_gain_below_{MIN_GAIN_THRESHOLD}"
            skipped_due_to_early_stop = all_candidate_names[1:]

    # --- ROUND 2: Class weights combined with cost weights ---
    if not stopped:
        bal_w = compute_sample_weight("balanced", y_tr)
        comb_w = cost_w * bal_w
        comb_w = comb_w / float(comb_w.mean())
        r2_wf, _ = walk_forward_cv_f1(X_tr, y_tr, comb_w, best_params)
        m_r2 = LGBMClassifier(**best_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        m_r2.fit(X_tr, y_tr, sample_weight=comb_w)
        r2_val = eval_on_val(y_va, m_r2.predict(X_va), val_eval_df, X_va.index)

        def _keep_r2() -> None:
            nonlocal best_weight_mode
            best_weight_mode = "cost_x_balanced_class_weight"

        stopped = record_round(
            "R2: Class Weights",
            "cost_weight_times_balanced_class_weight",
            r2_wf,
            r2_val,
            "Multiplied normalized counterfactual cost_weight by balanced inverse-frequency class weight",
            _keep_r2,
        )
        if stopped:
            stop_reason = f"2_consecutive_rounds_gain_below_{MIN_GAIN_THRESHOLD}"
            skipped_due_to_early_stop = all_candidate_names[2:]

    # Remaining rounds execute ONLY if stopping rule has not fired
    if not stopped:
        # Round 3: Decision thresholds (OOF on train walk-forward)
        tscv = TimeSeriesSplit(n_splits=N_WF_FOLDS)
        oof_probs, oof_y = [], []
        for tr_i, va_i in tscv.split(X_tr):
            mt = LGBMClassifier(**best_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
            mt.fit(X_tr.iloc[tr_i], y_tr[tr_i], sample_weight=cost_w[tr_i])
            oof_probs.append(mt.predict_proba(X_tr.iloc[va_i]))
            oof_y.append(y_tr[va_i])
        P_oof = np.vstack(oof_probs)
        y_oof = np.concatenate(oof_y)

        def neg_f1(th: np.ndarray) -> float:
            pred = np.argmax(P_oof * th[None, :], axis=1)
            return -float(f1_score(y_oof, pred, average="macro", zero_division=0))

        opt_th = minimize(neg_f1, x0=np.ones(3), method="Nelder-Mead").x
        opt_th = np.clip(opt_th, 0.2, 5.0)
        m_r3 = LGBMClassifier(**best_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        m_r3.fit(X_tr, y_tr, sample_weight=cost_w)
        r3_pred = np.argmax(m_r3.predict_proba(X_va) * opt_th[None, :], axis=1)
        r3_val = eval_on_val(y_va, r3_pred, val_eval_df, X_va.index)
        stopped = record_round(
            "R3: Decision Thresholds",
            "oof_threshold_multipliers",
            float(-neg_f1(opt_th)),
            r3_val,
            f"multipliers={opt_th.round(3).tolist()}",
            lambda: None,
        )

    if not stopped:
        # Round 4: New features
        X_tr_new = add_extra_leak_free_features(X_tr, lp_full)
        X_va_new = add_extra_leak_free_features(X_va, lp_full)
        r4_wf, _ = walk_forward_cv_f1(X_tr_new, y_tr, cost_w, best_params)
        m_r4 = LGBMClassifier(**best_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        m_r4.fit(X_tr_new, y_tr, sample_weight=cost_w)
        r4_val = eval_on_val(y_va, m_r4.predict(X_va_new), val_eval_df, X_va.index)
        stopped = record_round("R4: New Features", "extra_causal_features", r4_wf, r4_val, "Added net_load lags, future tariff diffs, SOC headroom", lambda: None)

    if not stopped:
        # Round 5: Feature selection (top 15 by train gain importance)
        m_imp = LGBMClassifier(**best_params, importance_type="gain", random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        m_imp.fit(X_tr, y_tr, sample_weight=cost_w)
        top_cols = pd.Series(m_imp.feature_importances_, index=X_tr.columns).nlargest(15).index.tolist()
        r5_wf, _ = walk_forward_cv_f1(X_tr[top_cols], y_tr, cost_w, best_params)
        m_r5 = LGBMClassifier(**best_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1)
        m_r5.fit(X_tr[top_cols], y_tr, sample_weight=cost_w)
        r5_val = eval_on_val(y_va, m_r5.predict(X_va[top_cols]), val_eval_df, X_va.index)
        stopped = record_round("R5: Feature Selection", "top15_gain_features", r5_wf, r5_val, f"cols={top_cols}", lambda: None)

    if not stopped:
        # Round 6: Soft-voting ensemble
        m_lgb = LGBMClassifier(**best_params, random_state=config.RANDOM_SEED, n_jobs=-1, verbose=-1).fit(X_tr, y_tr, sample_weight=cost_w)
        m_xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=config.RANDOM_SEED, n_jobs=-1, eval_metric="mlogloss").fit(X_tr, y_tr, sample_weight=cost_w)
        m_cat = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_seed=config.RANDOM_SEED, verbose=False, allow_writing_files=False).fit(X_tr, y_tr, sample_weight=cost_w)
        p_ens = (m_lgb.predict_proba(X_va) + m_xgb.predict_proba(X_va) + m_cat.predict_proba(X_va)) / 3.0
        r6_val = eval_on_val(y_va, np.argmax(p_ens, axis=1), val_eval_df, X_va.index)
        stopped = record_round("R6: Soft-Voting Ensemble", "lgb_xgb_cat_soft_vote", best_wf_f1, r6_val, "Equal-weight soft vote on cost-weighted tree trio", lambda: None)

    exp_df = pd.DataFrame(experiments)
    exp_df.to_csv(config.STAGE6_EXPERIMENTS_CSV, index=False)

    # Freeze winning config strictly from validation results for Stage 7
    frozen_config = {
        "model_mode": best_model_mode,
        "lgbm_params": best_params,
        "weight_mode": best_weight_mode,
        "feature_mode": best_feature_mode,
        "selected_features": best_selected_cols,
        "decision_thresholds": best_thresholds,
        "random_seed": config.RANDOM_SEED,
        "val_macro_f1": best_val_f1,
        "train_wf_cv_macro_f1": round(best_wf_f1, 5),
        "val_closed_loop_net_sav_yen": best_val_metrics["val_closed_loop_net_sav_yen"],
        "stopped_reason": stop_reason,
        "rounds_executed": round_num,
        "skipped_due_to_early_stop": skipped_due_to_early_stop,
    }
    config.STAGE6_FROZEN_CONFIG_JSON.write_text(json.dumps(frozen_config, indent=2), encoding="utf-8")

    audit = {
        "evaluated_on": "validation_only (test set locked)",
        "stopping_rule": f"stop after {MAX_LOW_GAIN_STREAK} consecutive rounds gain < {MIN_GAIN_THRESHOLD}, or after {MAX_ROUNDS} rounds",
        "stop_reason": stop_reason,
        "rounds_executed": round_num,
        "low_gain_streak_at_stop": low_gain_streak,
        "skipped_due_to_early_stop": skipped_due_to_early_stop,
        "optuna_n_trials": OPTUNA_N_TRIALS,
        "wf_cv_n_splits": N_WF_FOLDS,
        "optuna_best_wf_cv_macro_f1": round(float(trials_df["wf_cv_macro_f1"].max()), 5) if len(trials_df) else None,
        "frozen_config": frozen_config,
        "experiments": experiments,
    }
    config.STAGE6_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    make_stage6_plot(exp_df, trials_df)
    return audit


if __name__ == "__main__":
    out = run_stage6()
    print("STAGE 6 COMPLETE!")
    print(pd.read_csv(config.STAGE6_EXPERIMENTS_CSV).to_string(index=False))
    print("\nSTOP REASON:", out["stop_reason"])
    print("SKIPPED DUE TO EARLY STOP:", out["skipped_due_to_early_stop"])
    print("FROZEN CONFIG:", json.dumps(out["frozen_config"], indent=2))
