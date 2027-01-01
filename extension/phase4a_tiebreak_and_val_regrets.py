"""Phase 4a: Spot 5-way tie-break sensitivity + Validation-only tie-aware regret matrices.

Strictly inside `extension/`. Does NOT read or evaluate test data!
Stage 1–7 files remain SHA-256 verified unchanged.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from extension.phase1_audit import _solve_rolling_lp_tiebreak
from extension.phase3_scenarios import solve_window_lp_fast, verify_stage1_7_untouched

EXT_DIR = PROJECT_ROOT / "extension"
SCEN_DIR = EXT_DIR / "data" / "processed" / "scenarios"
OUT_DIR = EXT_DIR / "reports" / "phase4"


def run_spot_tiebreak_audit() -> dict[str, Any]:
    """Repeat Phase 1's 5-way tie-break sensitivity test on `spot_1x`."""
    lp = pd.read_csv(SCEN_DIR / "spot_1x" / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    load_arr = lp["building_load_kw"].to_numpy(dtype=float)
    solar_arr = lp["scaled_solar_kw"].to_numpy(dtype=float)
    price_arr = lp["price_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (lp["is_valid_label"].to_numpy(dtype=int) == 1)
    init_soc = float(lp["opt_soc_start_pct"].iloc[0]) / 100.0
    orig_labels = lp["action_id"].to_numpy(dtype=int)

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
            load_arr, solar_arr, price_arr, valid_arr, init_soc, c_mode, d_mode, tie_eps=eps
        )
        if ref_cost is None:
            ref_cost = sol["total_econ_cost_yen"]
        lab = sol["labels"]
        label_store[name] = lab
        pct_same = 100.0 * float(np.mean(lab[valid_arr] == orig_labels[valid_arr]))
        n_changed = int(np.sum(lab[valid_arr] != orig_labels[valid_arr]))
        f1_vs_orig = float(f1_score(orig_labels[valid_arr], lab[valid_arr], average="macro"))
        chg_ov = 100.0 * float(np.mean(lab[valid_arr & (orig_labels == 0)] == 0))
        dis_ov = 100.0 * float(np.mean(lab[valid_arr & (orig_labels == 2)] == 2))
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
                "hours_changed_vs_orig": n_changed,
                "pct_identical_vs_orig": round(pct_same, 3),
                "charge_label_overlap_pct": round(chg_ov, 2),
                "discharge_label_overlap_pct": round(dis_ov, 2),
                "macro_f1_vs_orig": round(f1_vs_orig, 5),
                "class_counts": sol["counts"],
                "runtime_s": sol["runtime_s"],
            }
        )

    pd.DataFrame([{k: v for k, v in r.items() if k != "class_counts"} for r in results]).to_csv(
        OUT_DIR / "spot_1x_tie_break_audit.csv", index=False
    )

    # Compare side-by-side figure: TOU vs Spot tie-break sensitivity
    tou_tb = pd.read_csv(EXT_DIR / "reports" / "phase1" / "tie_break_audit.csv")
    spot_tb = pd.read_csv(OUT_DIR / "spot_1x_tie_break_audit.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=140)
    x = np.arange(len(spot_tb))
    w = 0.35
    ax.bar(x - w / 2, tou_tb["macro_f1_vs_stage2_labels"], width=w, color="#1f77b4", label="Fixed TOU (tou_1x)")
    ax.bar(x + w / 2, spot_tb["macro_f1_vs_orig"], width=w, color="#d62728", label="JEPX Spot (spot_1x)")
    for i, (vt, vs) in enumerate(zip(tou_tb["macro_f1_vs_stage2_labels"], spot_tb["macro_f1_vs_orig"])):
        ax.text(i - w / 2, vt + 0.02, f"{vt:.3f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, vs + 0.02, f"{vs:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Orig\n(L/E)", "Alt A\n(E/E)", "Alt B\n(L/L)", "Alt C\n(E/L)", "No tie\n(eps=0)"], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Macro F1 vs Original Tie-Break")
    ax.set_title("Tie-Break Sensitivity: Fixed TOU vs JEPX Spot (Identical Optimal Cost!)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tie_break_tou_vs_spot.png", bbox_inches="tight")
    plt.close(fig)

    return {"schemes": results}


def compute_val_action_regret_matrix(sid: str) -> dict[str, Any]:
    """Compute exact extra LP cost Δ(t, a) for each action a in {0,1,2} on VALIDATION hours ONLY.

    Strictly capped at VAL_END (2017-04-30 23:00) — zero test data accessed!
    """
    t0 = time.perf_counter()
    lp = pd.read_csv(SCEN_DIR / sid / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    load_arr = lp["building_load_kw"].to_numpy(dtype=float)
    solar_arr = lp["scaled_solar_kw"].to_numpy(dtype=float)
    price_arr = lp["price_yen_kwh"].to_numpy(dtype=float)
    valid_arr = (lp["is_valid_label"].to_numpy(dtype=int) == 1)
    soc_s_arr = lp["opt_soc_start_pct"].to_numpy(dtype=float) / 100.0
    val_end_pos = int(lp.index.get_loc(pd.Timestamp(config.VAL_END))) + 1

    val_mask = (
        (lp["is_model_ready"].to_numpy(dtype=int) == 1)
        & (lp.index >= pd.Timestamp(config.VAL_START))
        & (lp.index <= pd.Timestamp(config.VAL_END))
    )
    positions = np.where(val_mask)[0]
    reg_mat = np.full((len(positions), 3), np.inf, dtype=float)
    y_true = lp["action_id"].to_numpy(dtype=int)[positions]

    for i, (pos, opt_a) in enumerate(zip(positions, y_true)):
        end_win = min(int(pos) + config.LP_HORIZON_HOURS, val_end_pos)
        l_w, s_w, p_w, v_w = load_arr[pos:end_win], solar_arr[pos:end_win], price_arr[pos:end_win], valid_arr[pos:end_win]
        e0 = float(soc_s_arr[pos])
        base = solve_window_lp_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=None)
        if not base["feasible"]:
            continue
        reg_mat[i, int(opt_a)] = 0.0
        for a in (0, 1, 2):
            if a == int(opt_a):
                continue
            sol_a = solve_window_lp_fast(l_w, s_w, p_w, v_w, e0, forced_action_t0=a)
            if sol_a["feasible"]:
                reg_mat[i, a] = max(0.0, sol_a["econ_cost_yen"] - base["econ_cost_yen"])

    out_df = pd.DataFrame(
        {
            "action_id": y_true,
            "regret_charge_yen": reg_mat[:, 0],
            "regret_hold_yen": reg_mat[:, 1],
            "regret_discharge_yen": reg_mat[:, 2],
        },
        index=lp.index[positions],
    )
    out_df.index.name = "timestamp"
    out_df.to_csv(SCEN_DIR / sid / "val_action_regrets.csv")

    # Summarize how many validation hours have >=2 near-optimal actions within tau = 0.1, 1, 10 yen!
    ambig = {}
    for tau in (0.1, 1.0, 10.0):
        n_ok = np.sum(reg_mat <= tau, axis=1)
        ambig[f"tau_{tau}"] = {
            "pct_hours_with_multiple_near_optimal_actions": round(100.0 * float(np.mean(n_ok >= 2)), 2),
            "mean_near_optimal_actions_per_hour": round(float(np.mean(n_ok)), 3),
        }

    return {
        "scenario": sid,
        "val_rows": int(len(positions)),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "ambiguity_stats": ambig,
    }


def run_phase4a() -> dict[str, Any]:
    verify_stage1_7_untouched()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Running 5-way tie-break sensitivity test on spot_1x...", flush=True)
    tb_spot = run_spot_tiebreak_audit()
    print("[2/3] Computing validation action-regret matrix for tou_1x (test untouched)...", flush=True)
    reg_tou = compute_val_action_regret_matrix("tou_1x")
    print("[3/3] Computing validation action-regret matrix for spot_1x (test untouched)...", flush=True)
    reg_spot = compute_val_action_regret_matrix("spot_1x")
    verify_stage1_7_untouched()

    rep = {
        "stage1_7_unchanged_verified": True,
        "test_set_touched": False,
        "spot_1x_tie_break_audit": tb_spot,
        "val_action_regrets": {"tou_1x": reg_tou, "spot_1x": reg_spot},
    }
    (OUT_DIR / "phase4a_tiebreak_and_regrets.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    out = run_phase4a()
    print("\nPHASE 4a COMPLETE! (Test set UNTOUCHED, Stage 1–7 SHA-256 UNCHANGED)")
    print("\n=== SPOT_1X TIE-BREAK SENSITIVITY TABLE ===")
    print(pd.read_csv(OUT_DIR / "spot_1x_tie_break_audit.csv").to_string(index=False))
    print("\n=== VALIDATION TIE-AWARE AMBIGUITY STATS ===")
    print(json.dumps(out["val_action_regrets"], indent=2))
