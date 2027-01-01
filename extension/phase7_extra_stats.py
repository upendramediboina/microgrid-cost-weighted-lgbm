"""Phase 7 read-only extra post-test analysis for the paper.

Computes full-year paired differences (both with and without terminal credit)
and 4-week block bootstrap 95% CIs alongside the original 1-week bootstrap CIs.
ZERO changes to Stage 1-7 or Phase 1-6 models/files!
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from extension.phase3_scenarios import verify_stage1_7_untouched
from extension.phase4b_train_val import fair_rule_predict, SEED
from extension.phase5_final_test import N_BOOT, simulate_closed_loop_with_hourly_savings

EXT_DIR = PROJECT_ROOT / "extension"
SCEN_DIR = EXT_DIR / "data" / "processed" / "scenarios"
P5_MODELS = EXT_DIR / "models" / "phase5"
P5_REPORTS = EXT_DIR / "reports" / "phase5"
P6_REPORTS = EXT_DIR / "reports" / "phase6"
OUT_DIR = EXT_DIR / "reports" / "phase7"


def hash_dir(paths: list[Path]) -> dict[str, str]:
    out = {}
    for base in paths:
        for p in sorted(base.rglob("*")):
            if p.is_file():
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                out[str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")] = h.hexdigest()
    return out


def compute_paired_1w_and_4w(sid: str, price_type: str) -> pd.DataFrame:
    s_dir = SCEN_DIR / sid
    lp = pd.read_csv(s_dir / "lp_timeline.csv", index_col="timestamp", parse_dates=True)
    feats = pd.read_csv(s_dir / "features.csv", index_col="timestamp", parse_dates=True)
    p5_df = pd.read_csv(P5_REPORTS / f"phase5_test_{sid}.csv").set_index("key")

    tp = lp.loc[config.TEST_START:config.TEST_END].copy()
    vm = (tp["is_valid_label"].to_numpy(dtype=int) == 1)
    l_v = tp["building_load_kw"].to_numpy(float)
    s_v = tp["scaled_solar_kw"].to_numpy(float)
    p_v = tp["price_yen_kwh"].to_numpy(float)
    term_price = float(np.mean(p_v[vm])) * config.BATTERY_EFF_ONE_WAY
    nobatt_h = np.where(vm, np.maximum(0.0, l_v - s_v) * p_v, 0.0)
    lp_sav_h = nobatt_h - np.where(vm, tp["opt_grid_kw"].to_numpy(float) * p_v, 0.0) - np.where(vm, config.BATTERY_WEAR_COST_YEN_KWH * (tp["opt_charge_kw"].to_numpy(float) + tp["opt_discharge_kw"].to_numpy(float)), 0.0)

    ready = lp["is_model_ready"] == 1
    tv_mask = ready & (lp.index <= pd.Timestamp(config.VAL_END))
    te_mask = ready & (lp.index >= pd.Timestamp(config.TEST_START)) & (lp.index <= pd.Timestamp(config.TEST_END))
    X_tv = feats.loc[tv_mask]
    y_tv = lp.loc[tv_mask, "action_id"].to_numpy(int)
    X_te = feats.loc[te_mask]
    cols_with = list(feats.columns)
    cols_no = [c for c in cols_with if c != "soc_start_pct"]
    soc_idx = cols_with.index("soc_start_pct")

    sims = {}
    for mk in ("lgbm_cw", "lgbm_plain", "xgb", "cat", "rf"):
        m = joblib.load(P5_MODELS / sid / f"{mk}_with_soc.joblib")
        fn = m.predict if mk != "cat" else (lambda r, m=m: m.predict(r).ravel().astype(int))
        sims[f"{mk}__with_soc"] = simulate_closed_loop_with_hourly_savings(fn, X_te[cols_with], tp, soc_idx, True, term_price)
    sims["rule__with_soc"] = simulate_closed_loop_with_hourly_savings(
        lambda r: fair_rule_predict(pd.DataFrame(r, columns=cols_with), price_type),
        X_te[cols_with], tp, soc_idx, True, term_price,
    )
    lu_df = X_tv[["month", "hour", "is_low_price_day"]].copy()
    lu_df["y"] = y_tv
    lookup = lu_df.groupby(["month", "hour", "is_low_price_day"])["y"].agg(lambda s: int(s.value_counts().idxmax())).to_dict()
    m_i, h_i, hol_i = cols_no.index("month"), cols_no.index("hour"), cols_no.index("is_low_price_day")
    lu_fn = lambda arr: np.array([lookup.get((int(r[m_i]), int(r[h_i]), int(r[hol_i])), 1) for r in arr], dtype=int)
    sims["lookup__no_soc"] = simulate_closed_loop_with_hourly_savings(lu_fn, X_te[cols_no], tp, None, False, term_price)

    # ISO weeks
    iso = tp.index.isocalendar()
    week_ids = (iso.year * 100 + iso.week).to_numpy()
    unique_weeks = np.unique(week_ids)
    n_w = len(unique_weeks)
    rng = np.random.default_rng(SEED)
    boot_1w = rng.integers(0, n_w, size=(N_BOOT, n_w))
    b4 = 4
    starts_4w = rng.integers(0, n_w, size=(N_BOOT, int(np.ceil(n_w / b4))))
    boot_4w = np.array([[(s + j) % n_w for s in row for j in range(b4)][:n_w] for row in starts_4w], dtype=int)

    w_lp = np.array([float(np.sum(lp_sav_h[week_ids == w])) for w in unique_weeks])
    w_sav = {k: np.array([float(np.sum(v["hourly_net_sav"][week_ids == w])) for w in unique_weeks]) for k, v in sims.items()}
    lp_raw_total = float(np.sum(w_lp))

    # Full-year paired differences: CW-LGBM vs key comparators + plain/xgb vs rule/lookup!
    pairs = [
        ("lgbm_cw__with_soc", "xgb__with_soc"),
        ("lgbm_cw__with_soc", "lgbm_plain__with_soc"),
        ("lgbm_cw__with_soc", "cat__with_soc"),
        ("lgbm_cw__with_soc", "rule__with_soc"),
        ("lgbm_cw__with_soc", "lookup__no_soc"),
        ("xgb__with_soc", "rule__with_soc"),
        ("xgb__with_soc", "lookup__no_soc"),
        ("lgbm_plain__with_soc", "rule__with_soc"),
        ("lgbm_plain__with_soc", "lookup__no_soc"),
    ]
    rows = []
    for a, b in pairs:
        diff_w = w_sav[a] - w_sav[b]
        raw_diff = float(np.sum(diff_w))
        adj_diff = float(sims[a]["adj_net_savings_yen"] - sims[b]["adj_net_savings_yen"])
        d1 = np.sum(diff_w[boot_1w], axis=1)
        d4 = np.sum(diff_w[boot_4w], axis=1)
        # Paired % of oracle (1w and 4w)
        p1 = 100.0 * d1 / np.maximum(np.sum(w_lp[boot_1w], axis=1), 1.0)
        p4 = 100.0 * d4 / np.maximum(np.sum(w_lp[boot_4w], axis=1), 1.0)
        lo1, hi1 = float(np.quantile(d1, 0.025)), float(np.quantile(d1, 0.975))
        lo4, hi4 = float(np.quantile(d4, 0.025)), float(np.quantile(d4, 0.975))
        rows.append(
            {
                "analysis_tag": "EXTRA_POST_TEST_ANALYSIS",
                "scenario": sid,
                "model_a": a,
                "model_b": b,
                "full_year_raw_diff_yen": round(raw_diff, 2),
                "full_year_adj_diff_yen": round(adj_diff, 2),
                "full_year_raw_diff_pp": round(100.0 * raw_diff / lp_raw_total, 2),
                "ci95_1w_lo_yen": round(lo1, 2),
                "ci95_1w_hi_yen": round(hi1, 2),
                "ci95_1w_excl_zero": bool(lo1 > 0 or hi1 < 0),
                "ci95_4w_lo_yen": round(lo4, 2),
                "ci95_4w_hi_yen": round(hi4, 2),
                "ci95_4w_excl_zero": bool(lo4 > 0 or hi4 < 0),
                "ci95_1w_pp_lo": round(float(np.quantile(p1, 0.025)), 2),
                "ci95_1w_pp_hi": round(float(np.quantile(p1, 0.975)), 2),
                "ci95_4w_pp_lo": round(float(np.quantile(p4, 0.025)), 2),
                "ci95_4w_pp_hi": round(float(np.quantile(p4, 0.975)), 2),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"phase7_paired_diffs_1w_4w_{sid}.csv", index=False)
    return df


def main() -> None:
    verify_stage1_7_untouched()
    locked_hashes = hash_dir([P5_REPORTS, P5_MODELS, P6_REPORTS])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for sid, ptype in (("tou_1x", "tou"), ("spot_1x", "spot")):
        df = compute_paired_1w_and_4w(sid, ptype)
        print(f"\n=== EXTRA POST-TEST PAIRED DIFFS (1w & 4w block bootstrap): {sid} ===")
        print(df[["model_a", "model_b", "full_year_raw_diff_yen", "full_year_adj_diff_yen", "ci95_1w_lo_yen", "ci95_1w_hi_yen", "ci95_4w_lo_yen", "ci95_4w_hi_yen", "ci95_4w_excl_zero"]].to_string(index=False))

    verify_stage1_7_untouched()
    assert hash_dir([P5_REPORTS, P5_MODELS, P6_REPORTS]) == locked_hashes, "Phase 5/6 modified!"
    print("\nVERIFIED: Stage 1-7 AND Phase 5/6 files SHA-256 unchanged.")


if __name__ == "__main__":
    main()
