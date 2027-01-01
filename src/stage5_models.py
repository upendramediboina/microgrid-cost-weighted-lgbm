"""Stage 5b: Train all baselines + LightGBM (plain & cost-weighted), evaluate on VAL ONLY."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src import config
from src.data_access import load_train_val
from src.evaluation import (
    compute_classification_metrics,
    naive_tou_rule_predict,
    simulate_actions,
)


def set_all_seeds(seed: int = config.RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BatteryLSTM(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def build_causal_sequences(
    X_curr: np.ndarray,
    seq_len: int = 24,
    X_prefix: np.ndarray | None = None,
) -> np.ndarray:
    """Build strictly causal sequences of length seq_len ending at each row of X_curr."""
    n, f = X_curr.shape
    pad_len = seq_len - 1
    if X_prefix is not None and len(X_prefix) >= pad_len:
        prefix = X_prefix[-pad_len:]
    else:
        prefix = np.repeat(X_curr[:1], pad_len, axis=0)
    combined = np.vstack([prefix, X_curr])
    seqs = np.lib.stride_tricks.sliding_window_view(combined, window_shape=seq_len, axis=0)
    # sliding_window_view returns (n, f, seq_len) -> transpose to (n, seq_len, f)
    return np.ascontiguousarray(seqs.transpose(0, 2, 1), dtype=np.float32)


def train_predict_lstm(
    X_train_s: np.ndarray,
    y_train: np.ndarray,
    X_val_s: np.ndarray,
    y_val: np.ndarray,
    seq_len: int = 24,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train a compact CPU-friendly causal LSTM with deterministic seed."""
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seq_tr = build_causal_sequences(X_train_s, seq_len=seq_len)
    seq_va = build_causal_sequences(X_val_s, seq_len=seq_len, X_prefix=X_train_s)

    ds_tr = TensorDataset(torch.from_numpy(seq_tr), torch.from_numpy(y_train.astype(np.int64)))
    gen = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    model = BatteryLSTM(n_features=X_train_s.shape[1], hidden_size=64, num_layers=2, dropout=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    X_va_t = torch.from_numpy(seq_va).to(device)
    history_loss = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
        history_loss.append(round(total_loss / len(ds_tr), 5))

    model.eval()
    with torch.no_grad():
        logits = model(X_va_t)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

    state_path = config.STAGE5_MODELS_DIR / "lstm_state.pt"
    torch.save(model.state_dict(), state_path)
    return preds, probs, {"device": str(device), "epochs": epochs, "final_train_loss": history_loss[-1]}


def evaluate_model_on_val(
    name: str,
    y_val: np.ndarray,
    y_pred: np.ndarray,
    val_eval_df: pd.DataFrame,
    val_ready_index: pd.DatetimeIndex,
    train_seconds: float,
    lp_val_purchase_cost: float,
    lp_val_net_savings: float,
) -> dict[str, Any]:
    """Compute classification metrics + both simulation cost modes on VALIDATION."""
    cls = compute_classification_metrics(y_val, y_pred)

    # Map model-ready predictions onto the full chronological validation timeline
    # (the 12 maintenance gap hours hold idle; the 27 gap-lag hours default to HOLD=1)
    pred_series = pd.Series(1, index=val_eval_df.index, dtype=int)
    pred_series.loc[val_ready_index] = y_pred

    sim_opt = simulate_actions(val_eval_df, pred_series, closed_loop=False)
    sim_cl = simulate_actions(val_eval_df, pred_series, closed_loop=True)

    return {
        "model": name,
        "train_seconds": round(train_seconds, 2),
        "macro_f1": cls["macro_f1"],
        "accuracy": cls["accuracy"],
        "per_class": cls["per_class"],
        "confusion_matrix": cls["confusion_matrix"],
        "val_cost_opt_soc": {
            "purchase_cost_yen": sim_opt["purchase_cost_yen"],
            "wear_cost_yen": sim_opt["wear_cost_yen"],
            "purchase_savings_vs_no_batt_yen": sim_opt["purchase_savings_vs_no_batt_yen"],
            "net_savings_after_wear_yen": sim_opt["net_savings_after_wear_yen"],
            "cost_gap_vs_oracle_yen": round(sim_opt["purchase_cost_yen"] - lp_val_purchase_cost, 2),
            "savings_capture_pct": round(
                100.0 * sim_opt["net_savings_after_wear_yen"] / max(lp_val_net_savings, 1.0), 2
            ),
        },
        "val_cost_closed_loop": {
            "purchase_cost_yen": sim_cl["purchase_cost_yen"],
            "wear_cost_yen": sim_cl["wear_cost_yen"],
            "purchase_savings_vs_no_batt_yen": sim_cl["purchase_savings_vs_no_batt_yen"],
            "net_savings_after_wear_yen": sim_cl["net_savings_after_wear_yen"],
            "cost_gap_vs_oracle_yen": round(sim_cl["purchase_cost_yen"] - lp_val_purchase_cost, 2),
            "savings_capture_pct": round(
                100.0 * sim_cl["net_savings_after_wear_yen"] / max(lp_val_net_savings, 1.0), 2
            ),
            "min_soc_pct": sim_cl["min_soc_pct"],
            "max_soc_pct": sim_cl["max_soc_pct"],
        },
    }


def make_stage5_plot(
    results: list[dict[str, Any]],
    cost_w_df: pd.DataFrame,
    lp_val_net_savings: float,
    out_path: Path = config.STAGE5_PLOT_PNG,
) -> None:
    """Create a 4-panel Stage 5 comparison figure (validation set only)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)

    names = [r["model"] for r in results]
    f1s = [r["macro_f1"] for r in results]
    cl_sav = [r["val_cost_closed_loop"]["net_savings_after_wear_yen"] / 1000.0 for r in results]
    colors = ["#1f77b4" if "LightGBM" in n else "#7f7f7f" for n in names]
    colors = [
        "#d62728" if "cost-weighted" in n else ("#1f77b4" if "plain" in n else "#7f7f7f")
        for n in names
    ]

    # Panel 1: Validation Macro F1
    ax = axes[0, 0]
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, f1s, color=colors, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.axvline(0.97, color="#ff7f0e", ls="--", lw=1.0, label="97% leakage check threshold")
    for b, v in zip(bars, f1s):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.5)
    ax.set_title("Validation Macro F1 (All Models)")
    ax.set_xlabel("Macro F1")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel 2: Closed-loop Net Savings after Wear Cost (thousand ¥)
    ax = axes[0, 1]
    bars = ax.barh(y_pos, cl_sav, color=colors, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(lp_val_net_savings / 1000.0, color="#2ca02c", ls="--", lw=1.3, label=f"LP Oracle (¥{lp_val_net_savings/1000:.1f}k)")
    ax.axvline(0.0, color="k", lw=0.8)
    for b, v in zip(bars, cl_sav):
        xpos = v + 3 if v >= 0 else v - 3
        ha = "left" if v >= 0 else "right"
        ax.text(xpos, b.get_y() + b.get_height() / 2, f"¥{v:.1f}k", va="center", ha=ha, fontsize=7.5)
    ax.set_title("Closed-Loop Net Savings vs No-Battery (Val, k¥)")
    ax.set_xlabel("Net savings after wear cost (thousand ¥)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel 3: Train-only counterfactual cost weight distribution by class
    ax = axes[1, 0]
    data_box = [
        cost_w_df.loc[cost_w_df["action"] == cname, "regret_best_wrong_yen"].to_numpy()
        for cname in config.ACTION_NAMES
    ]
    ax.boxplot(data_box, tick_labels=config.ACTION_NAMES, showfliers=False)
    ax.set_title("Train-Only Regret: Extra Cost of Best Wrong Action (¥)")
    ax.set_ylabel("Extra LP cost (¥) when forced wrong")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Confusion matrix for Cost-Weighted LightGBM (Validation)
    ax = axes[1, 1]
    cw_res = next(r for r in results if "cost-weighted" in r["model"])
    cm = np.array(cw_res["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(config.ACTION_NAMES)
    ax.set_yticklabels(config.ACTION_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (LP Oracle)")
    ax.set_title(f"Confusion Matrix — {cw_res['model']} (Val)")
    for i in range(3):
        for j in range(3):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_stage5() -> dict[str, Any]:
    """Train all 9 models on TRAIN and evaluate strictly on VALIDATION (test stays locked)."""
    set_all_seeds(config.RANDOM_SEED)
    config.STAGE5_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.STAGE5_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load strictly train & validation (never touches locked test set!)
    tv_u = load_train_val(scaled=False)
    tv_s = load_train_val(scaled=True)
    X_tr, y_tr = tv_u["X_train"], tv_u["y_train"].to_numpy(dtype=int)
    X_va, y_va = tv_u["X_val"], tv_u["y_val"].to_numpy(dtype=int)
    X_tr_s, X_va_s = tv_s["X_train"].to_numpy(dtype=float), tv_s["X_val"].to_numpy(dtype=float)

    # Load train-only counterfactual cost weights
    cw_df = pd.read_csv(config.STAGE5_COST_WEIGHTS_CSV, index_col="timestamp", parse_dates=True)
    cw_aligned = cw_df.reindex(X_tr.index)["cost_weight"].to_numpy(dtype=float)
    assert not np.isnan(cw_aligned).any(), "Missing cost weights for some training rows!"
    assert np.isclose(cw_aligned.mean(), 1.0, atol=1e-5), "Cost weights must have mean 1.0!"

    # Load full validation timeline (strictly inside VAL_START..VAL_END) for physical cost simulation
    lp_full = pd.read_csv(config.STAGE2_LABELS_CSV, index_col="timestamp", parse_dates=True)
    val_eval_df = lp_full.loc[config.VAL_START:config.VAL_END].copy()
    val_valid_mask = val_eval_df["is_valid_label"] == 1
    lp_val_purchase = float(val_eval_df.loc[val_valid_mask, "opt_purchase_cost_yen"].sum())
    lp_val_wear = float(val_eval_df.loc[val_valid_mask, "opt_wear_cost_yen"].sum())
    lp_val_nobatt = float(val_eval_df.loc[val_valid_mask, "no_batt_cost_yen"].sum())
    lp_val_net_sav = lp_val_nobatt - lp_val_purchase - lp_val_wear

    results: list[dict[str, Any]] = []
    preds_df = pd.DataFrame(index=X_va.index)
    preds_df["y_true"] = y_va

    # 1. Majority Class
    t0 = time.perf_counter()
    m_maj = DummyClassifier(strategy="most_frequent")
    m_maj.fit(X_tr, y_tr)
    p_maj = m_maj.predict(X_va)
    results.append(evaluate_model_on_val("Majority Class", y_va, p_maj, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["Majority Class"] = p_maj

    # 2. Simple Domain Rule (Naive TOU — does NOT peek at LP tie-break hours)
    t0 = time.perf_counter()
    p_rule = naive_tou_rule_predict(X_va)
    results.append(evaluate_model_on_val("Simple Rule (Naive TOU)", y_va, p_rule, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["Simple Rule (Naive TOU)"] = p_rule

    # 3. k-NN (scaled)
    t0 = time.perf_counter()
    m_knn = KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1)
    m_knn.fit(X_tr_s, y_tr)
    p_knn = m_knn.predict(X_va_s)
    joblib.dump(m_knn, config.STAGE5_MODELS_DIR / "knn.joblib")
    results.append(evaluate_model_on_val("k-NN (k=11, scaled)", y_va, p_knn, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["k-NN (k=11, scaled)"] = p_knn

    # 4. Random Forest
    t0 = time.perf_counter()
    m_rf = RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_SEED, n_jobs=-1)
    m_rf.fit(X_tr, y_tr)
    p_rf = m_rf.predict(X_va)
    joblib.dump(m_rf, config.STAGE5_MODELS_DIR / "random_forest.joblib")
    results.append(evaluate_model_on_val("Random Forest", y_va, p_rf, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["Random Forest"] = p_rf

    # 5. XGBoost
    t0 = time.perf_counter()
    m_xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        eval_metric="mlogloss",
    )
    m_xgb.fit(X_tr, y_tr)
    p_xgb = m_xgb.predict(X_va)
    joblib.dump(m_xgb, config.STAGE5_MODELS_DIR / "xgboost.joblib")
    results.append(evaluate_model_on_val("XGBoost", y_va, p_xgb, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["XGBoost"] = p_xgb

    # 6. CatBoost
    t0 = time.perf_counter()
    m_cat = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        random_seed=config.RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
    )
    m_cat.fit(X_tr, y_tr)
    p_cat = m_cat.predict(X_va).ravel().astype(int)
    joblib.dump(m_cat, config.STAGE5_MODELS_DIR / "catboost.joblib")
    results.append(evaluate_model_on_val("CatBoost", y_va, p_cat, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["CatBoost"] = p_cat

    # 7. LSTM (PyTorch, 24h causal sequences, scaled)
    t0 = time.perf_counter()
    p_lstm, _, lstm_meta = train_predict_lstm(X_tr_s, y_tr, X_va_s, y_va)
    results.append(evaluate_model_on_val("LSTM (24h seq, scaled)", y_va, p_lstm, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["LSTM (24h seq, scaled)"] = p_lstm

    # 8. LightGBM (plain)
    t0 = time.perf_counter()
    m_lgb_plain = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb_plain.fit(X_tr, y_tr)
    p_lgb_plain = m_lgb_plain.predict(X_va)
    joblib.dump(m_lgb_plain, config.STAGE5_MODELS_DIR / "lgbm_plain.joblib")
    results.append(evaluate_model_on_val("LightGBM (plain)", y_va, p_lgb_plain, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["LightGBM (plain)"] = p_lgb_plain

    # 9. LightGBM (cost-weighted)
    t0 = time.perf_counter()
    m_lgb_cw = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb_cw.fit(X_tr, y_tr, sample_weight=cw_aligned)
    p_lgb_cw = m_lgb_cw.predict(X_va)
    joblib.dump(m_lgb_cw, config.STAGE5_MODELS_DIR / "lgbm_cost_weighted.joblib")
    results.append(evaluate_model_on_val("LightGBM (cost-weighted)", y_va, p_lgb_cw, val_eval_df, X_va.index, time.perf_counter() - t0, lp_val_purchase, lp_val_net_sav))
    preds_df["LightGBM (cost-weighted)"] = p_lgb_cw

    # Save tabular summary CSV
    rows = []
    for r in results:
        rows.append(
            {
                "model": r["model"],
                "macro_f1": r["macro_f1"],
                "accuracy": r["accuracy"],
                "f1_charge": r["per_class"]["CHARGE"]["f1"],
                "f1_hold": r["per_class"]["HOLD"]["f1"],
                "f1_discharge": r["per_class"]["DISCHARGE"]["f1"],
                "opt_soc_cost_yen": r["val_cost_opt_soc"]["purchase_cost_yen"],
                "opt_soc_net_sav_yen": r["val_cost_opt_soc"]["net_savings_after_wear_yen"],
                "closed_loop_cost_yen": r["val_cost_closed_loop"]["purchase_cost_yen"],
                "closed_loop_net_sav_yen": r["val_cost_closed_loop"]["net_savings_after_wear_yen"],
                "closed_loop_capture_pct": r["val_cost_closed_loop"]["savings_capture_pct"],
                "train_seconds": r["train_seconds"],
            }
        )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(config.STAGE5_RESULTS_CSV, index=False)
    preds_df.to_csv(config.STAGE5_REPORTS_DIR / "stage5_val_predictions.csv")

    payload = {
        "evaluated_on": "validation_only (test set locked)",
        "val_period": f"{config.VAL_START} to {config.VAL_END}",
        "val_model_ready_rows": int(len(X_va)),
        "lp_oracle_val": {
            "no_battery_cost_yen": round(lp_val_nobatt, 2),
            "purchase_cost_yen": round(lp_val_purchase, 2),
            "wear_cost_yen": round(lp_val_wear, 2),
            "net_savings_after_wear_yen": round(lp_val_net_sav, 2),
        },
        "lstm_meta": lstm_meta,
        "models": results,
    }
    config.STAGE5_RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_stage5_plot(results, cw_df, lp_val_net_sav)

    return payload


if __name__ == "__main__":
    out = run_stage5()
    print("STAGE 5b COMPLETE!")
    df_sum = pd.read_csv(config.STAGE5_RESULTS_CSV)
    print(df_sum.to_string(index=False))
    print("\nLP Oracle (Val):", out["lp_oracle_val"])
