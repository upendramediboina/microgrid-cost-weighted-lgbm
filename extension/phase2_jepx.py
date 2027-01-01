"""Phase 2: Download/parse official JEPX Tokyo day-ahead spot prices (FY2014–FY2018).

Checks:
  - Fiscal-year files (FY YYYY = YYYY-04-01 to (YYYY+1)-03-31, JST / UTC+9, no DST)
  - Units: JPY/kWh ('エリアプライス東京(円/kWh)')
  - Missing values, duplicates, half-hour completeness (exactly 2 half-hours per hour)
  - Aggregates 30-minute slots (codes 1..48) to hourly (0..23) via arithmetic mean
  - Credits Japan Electric Power Exchange (JEPX): https://www.jepx.jp/

All outputs saved strictly under `extension/data/` and `extension/reports/phase2/`.
Stage 1–7 files remain untouched (SHA-256 verified).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config

EXT_DIR = PROJECT_ROOT / "extension"
RAW_JEPX_DIR = EXT_DIR / "data" / "raw" / "jepx"
PROC_DIR = EXT_DIR / "data" / "processed"
OUT_DIR = EXT_DIR / "reports" / "phase2"

DATE_COL = "受渡日"
CODE_COL = "時刻コード"
TOKYO_COL = "エリアプライス東京(円/kWh)"
SYSTEM_COL = "システムプライス(円/kWh)"
VOL_COL = "約定総量(kWh)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_stage1_7_untouched() -> bool:
    saved = json.loads((EXT_DIR / "reports" / "phase1" / "stage1_7_hashes.json").read_text(encoding="utf-8"))
    for rel, expected in saved.items():
        if sha256_file(PROJECT_ROOT / rel) != expected:
            raise AssertionError(f"Stage 1–7 file changed: {rel}")
    return True


def run_phase2() -> dict[str, Any]:
    verify_stage1_7_untouched()
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fy_audit = []
    frames = []
    for fy in range(2014, 2019):
        fpath = RAW_JEPX_DIR / f"spot_summary_{fy}.csv"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing JEPX file: {fpath}")
        df = pd.read_csv(fpath, encoding="cp932")
        for req in (DATE_COL, CODE_COL, TOKYO_COL, SYSTEM_COL, VOL_COL):
            assert req in df.columns, f"Missing column {req} in {fpath.name}"

        df["date"] = pd.to_datetime(df[DATE_COL], format="%Y/%m/%d")
        df["time_code"] = pd.to_numeric(df[CODE_COL], errors="raise").astype(int)
        assert df["time_code"].min() == 1 and df["time_code"].max() == 48
        df["tokyo_yen_kwh"] = pd.to_numeric(df[TOKYO_COL], errors="coerce")
        df["system_yen_kwh"] = pd.to_numeric(df[SYSTEM_COL], errors="coerce")
        df["volume_kwh"] = pd.to_numeric(df[VOL_COL], errors="coerce")

        # Fiscal year calendar check: expected 365*48 (or 366*48 for FY2015 which includes 2016-02-29)
        expected_days = (pd.Timestamp(f"{fy+1}-03-31") - pd.Timestamp(f"{fy}-04-01")).days + 1
        fy_audit.append(
            {
                "fiscal_year": f"FY{fy}",
                "file": fpath.name,
                "sha256": sha256_file(fpath),
                "bytes": int(fpath.stat().st_size),
                "date_start": df["date"].min().strftime("%Y-%m-%d"),
                "date_end": df["date"].max().strftime("%Y-%m-%d"),
                "rows_30m": int(len(df)),
                "expected_rows_30m": int(expected_days * 48),
                "missing_tokyo_price": int(df["tokyo_yen_kwh"].isna().sum()),
                "tokyo_min_yen_kwh": round(float(df["tokyo_yen_kwh"].min()), 2),
                "tokyo_max_yen_kwh": round(float(df["tokyo_yen_kwh"].max()), 2),
                "tokyo_mean_yen_kwh": round(float(df["tokyo_yen_kwh"].mean()), 2),
            }
        )
        frames.append(df[["date", "time_code", "tokyo_yen_kwh", "system_yen_kwh", "volume_kwh"]])

    raw_all = pd.concat(frames, ignore_index=True)
    # Time code 1..48 -> hour 0..23 JST (slot 1 = 00:00–00:30, slot 2 = 00:30–01:00 -> hour 0)
    raw_all["hour"] = (raw_all["time_code"] - 1) // 2
    raw_all["timestamp"] = raw_all["date"] + pd.to_timedelta(raw_all["hour"], unit="h")

    # Verify zero duplicate (date, time_code) across FY files
    assert raw_all.duplicated(subset=["date", "time_code"]).sum() == 0, "Duplicate 30-min JEPX slots!"

    # Save exact project-window 30-min slice metadata
    s1 = pd.read_csv(config.STAGE1_CLEAN_CSV, index_col="timestamp", parse_dates=True)
    proj_start, proj_end = s1.index.min(), s1.index.max()

    hourly = raw_all.groupby("timestamp").agg(
        jepx_tokyo_yen_kwh=("tokyo_yen_kwh", "mean"),
        jepx_tokyo_min_30m=("tokyo_yen_kwh", "min"),
        jepx_tokyo_max_30m=("tokyo_yen_kwh", "max"),
        jepx_system_yen_kwh=("system_yen_kwh", "mean"),
        jepx_volume_sum_kwh=("volume_kwh", "sum"),
        n_half_hours=("tokyo_yen_kwh", "count"),
    )
    hourly.index.name = "timestamp"

    # Reindex strictly onto exact Tsukuba project hours (2015-01-01 00:00 to 2018-04-24 23:00)
    hourly_proj = hourly.reindex(s1.index)
    assert (hourly_proj["n_half_hours"] == 2).all(), "Some project hours do not have exactly 2 half-hour JEPX slots!"
    assert not hourly_proj["jepx_tokyo_yen_kwh"].isna().any(), "Missing JEPX Tokyo hourly price in project window!"

    # Attach FIT surcharge for reference (pure wholesale price remains jepx_tokyo_yen_kwh)
    hourly_proj["fit_surcharge_yen_kwh"] = s1["fit_surcharge_yen_kwh"]
    hourly_proj["jepx_tokyo_plus_fit_yen_kwh"] = hourly_proj["jepx_tokyo_yen_kwh"] + hourly_proj["fit_surcharge_yen_kwh"]
    hourly_proj["tou_tariff_yen_kwh"] = s1["tariff_yen_kwh"]
    hourly_proj["is_low_price_day"] = s1["is_low_price_day"]

    out_csv = PROC_DIR / "jepx_tokyo_hourly_2015_2018.csv"
    hourly_proj.to_csv(out_csv)

    # Summary stats by split (descriptive only!)
    split_stats = {}
    for sname, s0, s1_ts in [
        ("train", config.TRAIN_START, config.TRAIN_END),
        ("val", config.VAL_START, config.VAL_END),
        ("test", config.TEST_START, config.TEST_END),
    ]:
        p = hourly_proj.loc[s0:s1_ts, "jepx_tokyo_yen_kwh"]
        # Intraday spread (daily max - daily min)
        d_spread = p.resample("D").max() - p.resample("D").min()
        split_stats[sname] = {
            "hours": int(len(p)),
            "mean_yen_kwh": round(float(p.mean()), 3),
            "std_yen_kwh": round(float(p.std()), 3),
            "min_yen_kwh": round(float(p.min()), 2),
            "p05_yen_kwh": round(float(p.quantile(0.05)), 2),
            "median_yen_kwh": round(float(p.median()), 2),
            "p95_yen_kwh": round(float(p.quantile(0.95)), 2),
            "max_yen_kwh": round(float(p.max()), 2),
            "mean_daily_spread_yen_kwh": round(float(d_spread.mean()), 2),
            "std_daily_spread_yen_kwh": round(float(d_spread.std()), 2),
            "max_daily_spread_yen_kwh": round(float(d_spread.max()), 2),
        }

    # Check how much daily argmax/argmin hour varies in JEPX vs fixed TOU!
    p_all = hourly_proj["jepx_tokyo_yen_kwh"]
    daily_argmin_hr = p_all.groupby(p_all.index.normalize()).idxmin().dt.hour
    daily_argmax_hr = p_all.groupby(p_all.index.normalize()).idxmax().dt.hour
    n_unique_min_hrs = int(daily_argmin_hr.nunique())
    n_unique_max_hrs = int(daily_argmax_hr.nunique())

    # Diagnostic plot (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), dpi=140)

    # Panel 1: Daily mean & range of JEPX Tokyo spot price vs fixed TOU
    ax = axes[0, 0]
    d_mean = p_all.resample("D").mean()
    d_min = p_all.resample("D").min()
    d_max = p_all.resample("D").max()
    ax.fill_between(d_mean.index, d_min, d_max, alpha=0.25, color="#1f77b4", label="JEPX Tokyo daily min–max")
    ax.plot(d_mean.index, d_mean, lw=1.0, color="#1f77b4", label="JEPX Tokyo daily mean")
    ax.plot(hourly_proj["tou_tariff_yen_kwh"].resample("D").mean(), lw=1.2, color="#d62728", ls="--", label="Fixed TOU daily mean (incl. FIT)")
    ax.set_title("JEPX Tokyo Day-Ahead Spot vs Fixed TOU (2015–2018)")
    ax.set_ylabel("Price (¥/kWh)")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.25)

    # Panel 2: Mean diurnal curve (Weekday vs Sunday/Holiday)
    ax = axes[0, 1]
    for label, mask, color in [
        ("JEPX Weekday/Sat", hourly_proj["is_low_price_day"] == 0, "#1f77b4"),
        ("JEPX Sunday/Holiday", hourly_proj["is_low_price_day"] == 1, "#2ca02c"),
    ]:
        prof = hourly_proj.loc[mask].groupby(hourly_proj.loc[mask].index.hour)["jepx_tokyo_yen_kwh"]
        ax.plot(prof.mean().index, prof.mean().values, lw=2.0, color=color, label=label)
        ax.fill_between(prof.mean().index, prof.quantile(0.25), prof.quantile(0.75), alpha=0.18, color=color)
    ax.set_title("JEPX Tokyo Diurnal Profile (Mean & IQR)")
    ax.set_xlabel("Hour of day (JST)")
    ax.set_ylabel("Price (¥/kWh)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 3: Distribution of daily cheapest (argmin) and peak (argmax) hour
    ax = axes[1, 0]
    bins = np.arange(-0.5, 24.5, 1.0)
    ax.hist(daily_argmin_hr, bins=bins, alpha=0.65, color="#1f77b4", label="Daily cheapest hour")
    ax.hist(daily_argmax_hr, bins=bins, alpha=0.65, color="#d62728", label="Daily priciest hour")
    ax.set_title("Variability of Daily Min/Max Price Hour (JEPX Tokyo)")
    ax.set_xlabel("Hour of day (JST)")
    ax.set_ylabel("Number of days")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: Distribution of intraday spread (daily max - min)
    ax = axes[1, 1]
    spread = d_max - d_min
    ax.hist(spread, bins=40, color="#9467bd", alpha=0.82, edgecolor="white")
    ax.axvline(spread.median(), color="k", ls="--", lw=1.2, label=f"Median: ¥{spread.median():.2f}/kWh")
    ax.set_title("Intraday Price Spread (Daily Max − Min, ¥/kWh)")
    ax.set_xlabel("Spread (¥/kWh)")
    ax.set_ylabel("Number of days")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle("Phase 2: Official JEPX Tokyo Day-Ahead Spot Prices (Source: JEPX)", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase2_jepx_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    verify_stage1_7_untouched()

    audit = {
        "source_credit": "Japan Electric Power Exchange (JEPX) — Day-Ahead Spot Market Summary (https://www.jepx.jp/electricpower/market-data/spot/)",
        "price_column": TOKYO_COL,
        "units": "JPY/kWh (yen per kWh)",
        "timezone": "JST (UTC+9, no DST)",
        "aggregation": "Arithmetic mean of 2 consecutive 30-min slots per hour: time_code 1..48 -> hour = (time_code - 1) // 2",
        "project_window": f"{proj_start} to {proj_end}",
        "total_project_hours": int(len(hourly_proj)),
        "hours_with_exact_2_half_hours": int((hourly_proj["n_half_hours"] == 2).sum()),
        "missing_hourly_values": int(hourly_proj["jepx_tokyo_yen_kwh"].isna().sum()),
        "negative_or_zero_hours": int((hourly_proj["jepx_tokyo_yen_kwh"] <= 0).sum()),
        "unique_daily_argmin_hours": n_unique_min_hrs,
        "unique_daily_argmax_hours": n_unique_max_hrs,
        "fiscal_year_files": fy_audit,
        "split_price_stats": split_stats,
        "output_csv": str(out_csv),
        "stage1_7_unchanged_verified": True,
    }
    (OUT_DIR / "phase2_jepx_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    out = run_phase2()
    print("PHASE 2 JEPX COMPLETE! (All Stage 1–7 files SHA-256 verified UNCHANGED)")
    print(f"Total project hours: {out['total_project_hours']} | Exact 2-slot hours: {out['hours_with_exact_2_half_hours']} | Missing: {out['missing_hourly_values']}")
    print(f"Unique daily cheapest hours: {out['unique_daily_argmin_hours']}/24 | Unique daily priciest hours: {out['unique_daily_argmax_hours']}/24")
    print("\n=== FISCAL YEAR FILES ===")
    for f in out["fiscal_year_files"]:
        print(f"  {f['fiscal_year']} ({f['date_start']}..{f['date_end']}): {f['rows_30m']}/{f['expected_rows_30m']} rows, missing={f['missing_tokyo_price']}, min={f['tokyo_min_yen_kwh']}, mean={f['tokyo_mean_yen_kwh']}, max={f['tokyo_max_yen_kwh']}")
    print("\n=== PROJECT SPLIT STATS (JPY/kWh, wholesale Tokyo area) ===")
    print(json.dumps(out["split_price_stats"], indent=2))
