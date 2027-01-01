"""Stage 1: Inspect, clean, align, verify battery sign, and derive building load."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def _replace_sentinels(series: pd.Series) -> tuple[pd.Series, int]:
    """Convert to numeric and replace -999999 sentinel with NaN."""
    num = pd.to_numeric(series, errors="coerce")
    n_sentinel = int((num == config.MISSING_SENTINEL).sum())
    num = num.mask(num == config.MISSING_SENTINEL, np.nan)
    return num, n_sentinel


def load_summarized_hourly(path: Path = config.RAW_SUMMARIZED_FILE) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load `4 Summarized_data_per_second.csv` (already hourly averages/kWh per hour)."""
    code_row = pd.read_csv(path, encoding="cp932", skiprows=1, nrows=1, header=None).iloc[0].tolist()
    code_row[0] = "timestamp"
    cols = [str(c).strip() for c in code_row]

    df = pd.read_csv(path, encoding="cp932", skiprows=3, header=None, names=cols)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"].astype(str).str.strip().str.lstrip("'"),
        format="%Y/%m/%d %H:%M",
    )

    sentinel_counts: dict[str, int] = {}
    for code, semantic in config.MACHINE_CODE_MAP.items():
        if code in df.columns:
            clean_s, n_sent = _replace_sentinels(df[code])
            df[code] = clean_s
            sentinel_counts[semantic] = n_sent

    rename_map = {k: v for k, v in config.MACHINE_CODE_MAP.items() if k in df.columns}
    df = df.rename(columns=rename_map)
    df = df.sort_values("timestamp").set_index("timestamp")

    # Enforce strict hourly index (check duplicates & missing timestamps)
    assert df.index.duplicated().sum() == 0, "Duplicate timestamps detected in summarized file"
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)
    df.index.name = "timestamp"
    return df, sentinel_counts


def load_hourly_irradiance(path: Path = config.RAW_IRRADIANCE_FILE) -> tuple[pd.Series, int]:
    """Load `3 Raw hourly data solar irradiation yyyymmdd.csv` aligned to Hour-1 (0..23)."""
    irr = pd.read_csv(
        path,
        encoding="cp932",
        skiprows=3,
        header=None,
        names=["Date", "Hour", "irradiance_wm2"],
    )
    irr["irradiance_wm2"], n_sent = _replace_sentinels(irr["irradiance_wm2"])
    # Hour is 1..24 in Japanese BEMS format -> hour-beginning timestamp = Hour - 1 (0..23)
    ts = pd.to_datetime(irr["Date"], format="%Y/%m/%d") + pd.to_timedelta(irr["Hour"] - 1, unit="h")
    s = pd.Series(irr["irradiance_wm2"].values, index=ts, name="irradiance_wm2")
    assert s.index.duplicated().sum() == 0, "Duplicate timestamps detected in irradiance file"
    s = s.sort_index()
    # Physical guard: irradiance cannot be negative
    s = s.mask(s < 0, np.nan)
    return s, n_sent


def load_holidays(path: Path = config.RAW_HOLIDAYS_FILE) -> set[pd.Timestamp]:
    """Load Japanese national holidays from `6 Holidays.csv`."""
    hdf = pd.read_csv(path, encoding="utf-8-sig")
    col = hdf.columns[0]
    dates = pd.to_datetime(hdf[col].astype(str).str.strip(), format="%Y/%m/%d").dt.normalize()
    return set(dates.tolist())


def load_monthly_prices(path: Path = config.RAW_PRICES_FILE) -> pd.DataFrame:
    """Load `5 Electricity prices.csv` and normalize column names (strips trailing space!)."""
    pdf = pd.read_csv(path, encoding="utf-8-sig")
    pdf.columns = [c.strip() for c in pdf.columns]
    # Expected columns: Year, Month, Summer daytime, Summer peaktime, Daytime, Nighttime, FIT surcharge, Solar surcharge
    for c in pdf.columns:
        if c not in ("Year", "Month"):
            pdf[c] = pd.to_numeric(pdf[c], errors="coerce")
    return pdf


def assign_tariff_and_calendar(
    index: pd.DatetimeIndex,
    prices_df: pd.DataFrame,
    holiday_dates: set[pd.Timestamp],
) -> pd.DataFrame:
    """Assign exact hourly TOU tariff (yen/kWh) following Vink et al. (2019), PMC6383063."""
    cal = pd.DataFrame(index=index)
    cal["year"] = index.year
    cal["month"] = index.month
    cal["day"] = index.day
    cal["hour"] = index.hour
    cal["dayofweek"] = index.dayofweek  # Mon=0 .. Sun=6

    norm_dates = index.normalize()
    cal["is_national_holiday"] = norm_dates.isin(holiday_dates).astype(int)
    cal["is_sunday"] = (cal["dayofweek"] == 6).astype(int)
    cal["is_extra_low_price_date"] = [
        int((m, d) in config.EXTRA_LOW_PRICE_MONTH_DAYS)
        for m, d in zip(cal["month"], cal["day"])
    ]
    # Overriding condition: Sunday, national holiday, or one of the 7 extra dates
    cal["is_low_price_day"] = (
        (cal["is_sunday"] == 1)
        | (cal["is_national_holiday"] == 1)
        | (cal["is_extra_low_price_date"] == 1)
    ).astype(int)

    # Merge monthly prices
    p_cols = ["Year", "Month", "Summer daytime", "Summer peaktime", "Daytime", "Nighttime", "FIT surcharge"]
    merged = cal.reset_index().merge(
        prices_df[p_cols],
        left_on=["year", "month"],
        right_on=["Year", "Month"],
        how="left",
    ).set_index("timestamp")

    assert merged["Nighttime"].isna().sum() == 0, "Missing monthly nighttime tariff!"
    assert merged["FIT surcharge"].isna().sum() == 0, "Missing monthly FIT surcharge!"

    is_summer = merged["month"].isin(config.SUMMER_MONTHS)
    is_day = merged["hour"].isin(config.DAYTIME_HOURS)
    is_peak = merged["hour"].isin(config.SUMMER_PEAK_HOURS)
    is_low_day = merged["is_low_price_day"] == 1

    tier = np.full(len(merged), "nighttime", dtype=object)
    base_price = merged["Nighttime"].to_numpy(dtype=float).copy()

    # Non-summer daytime (Oct 1 - Jun 30, 08:00-22:00, not low-price day)
    mask_reg_day = (~is_low_day) & (~is_summer) & is_day
    tier[mask_reg_day.to_numpy()] = "daytime"
    base_price[mask_reg_day.to_numpy()] = merged.loc[mask_reg_day, "Daytime"].to_numpy(dtype=float)

    # Summer daytime (Jul 1 - Sep 30, 08:00-13:00 & 16:00-22:00, not low-price day)
    mask_sum_day = (~is_low_day) & is_summer & is_day & (~is_peak)
    tier[mask_sum_day.to_numpy()] = "summer_daytime"
    base_price[mask_sum_day.to_numpy()] = merged.loc[mask_sum_day, "Summer daytime"].to_numpy(dtype=float)

    # Summer peak (Jul 1 - Sep 30, 13:00-16:00, not low-price day)
    mask_sum_peak = (~is_low_day) & is_summer & is_peak
    tier[mask_sum_peak.to_numpy()] = "summer_peaktime"
    base_price[mask_sum_peak.to_numpy()] = merged.loc[mask_sum_peak, "Summer peaktime"].to_numpy(dtype=float)

    fit = merged["FIT surcharge"].to_numpy(dtype=float)
    out = cal[
        ["is_national_holiday", "is_sunday", "is_extra_low_price_date", "is_low_price_day"]
    ].copy()
    out["tariff_tier"] = tier
    out["base_tariff_yen_kwh"] = base_price
    out["fit_surcharge_yen_kwh"] = fit
    out["tariff_yen_kwh"] = base_price + fit
    assert not out["tariff_yen_kwh"].isna().any(), "NaN values found in tariff_yen_kwh!"
    return out


def fill_short_gaps_and_log(
    df: pd.DataFrame,
    cols: list[str],
    max_gap_hours: int = config.MAX_INTERP_GAP_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linearly interpolate ONLY contiguous NaN runs of length <= max_gap_hours.

    Returns updated DataFrame and a complete gap log DataFrame.
    """
    out = df.copy()
    log_rows: list[dict[str, Any]] = []

    for col in cols:
        s = out[col].copy()
        is_na = s.isna()
        if not is_na.any():
            continue

        # Identify contiguous NaN runs
        grp = (is_na != is_na.shift(1, fill_value=False)).cumsum()
        interp_full = s.interpolate(method="linear", limit_area="inside")

        filled_mask = pd.Series(False, index=s.index)
        for _, idx_vals in s.index[is_na].to_series().groupby(grp[is_na]):
            run_start = idx_vals.iloc[0]
            run_end = idx_vals.iloc[-1]
            run_len = len(idx_vals)
            has_both_bounds = (
                run_start > s.index[0]
                and run_end < s.index[-1]
                and not pd.isna(interp_full.loc[idx_vals]).any()
            )
            if run_len <= max_gap_hours and has_both_bounds:
                action = "interpolated_linear"
                filled_mask.loc[idx_vals] = True
            elif run_len <= max_gap_hours and not has_both_bounds:
                action = "unfilled_edge_gap"
            else:
                action = "unfilled_long_gap"

            log_rows.append(
                {
                    "column": col,
                    "start": run_start.strftime("%Y-%m-%d %H:%M"),
                    "end": run_end.strftime("%Y-%m-%d %H:%M"),
                    "length_hours": int(run_len),
                    "action": action,
                }
            )

        out[col] = s.where(~filled_mask, interp_full)

    gap_log = pd.DataFrame(
        log_rows,
        columns=["column", "start", "end", "length_hours", "action"],
    )
    return out, gap_log


def verify_battery_sign(df: pd.DataFrame) -> dict[str, Any]:
    """Verify sign of battery_kw (10101) against ΔSOC (12152) and power-balance jump test."""
    batt = df["battery_kw"]
    soc = df["battery_soc_pct_raw"]
    grid = df["grid_purchase_kw"]
    solar = df["solar_kw"]

    # Exclude calibration outliers (>100%) and big jumps
    soc_clean = soc.where((soc >= 0) & (soc <= 100))

    results: dict[str, Any] = {}
    for label, dsoc in [
        ("soc_t_minus_prev", soc_clean - soc_clean.shift(1)),
        ("soc_next_minus_t", soc_clean.shift(-1) - soc_clean),
    ]:
        valid = (
            batt.notna()
            & dsoc.notna()
            & (batt.abs() > 2.0)
            & (dsoc.abs() > 0.1)
            & (dsoc.abs() < 40.0)
        )
        pos_b = valid & (batt > 2.0)
        neg_b = valid & (batt < -2.0)
        implied_cap = (-batt[valid]) / (dsoc[valid] / 100.0)
        results[label] = {
            "n_hours": int(valid.sum()),
            "corr_batt_dsoc": round(float(batt[valid].corr(dsoc[valid])), 5),
            "pos_batt_n": int(pos_b.sum()),
            "pos_batt_mean_dsoc_pct": round(float(dsoc[pos_b].mean()), 4),
            "pos_batt_frac_dsoc_neg": round(float((dsoc[pos_b] < 0).mean()), 4),
            "neg_batt_n": int(neg_b.sum()),
            "neg_batt_mean_dsoc_pct": round(float(dsoc[neg_b].mean()), 4),
            "neg_batt_frac_dsoc_pos": round(float((dsoc[neg_b] > 0).mean()), 4),
            "median_implied_capacity_kwh": round(float(implied_cap.median()), 1),
        }

    # Power-balance jump test: load = grid + solar + battery (if +batt = discharge)
    load_plus = grid + solar + batt
    load_minus = grid + solar - batt
    dbatt = batt - batt.shift(1)
    jump = dbatt.abs() > 15.0
    valid_j = jump & load_plus.notna() & load_plus.shift(1).notna()

    results["power_balance_jump_test"] = {
        "n_jump_hours": int(valid_j.sum()),
        "corr_dbatt_d_grid_plus_solar": round(
            float(dbatt[valid_j].corr((grid + solar - (grid + solar).shift(1))[valid_j])),
            5,
        ),
        "med_abs_dload_plus_sign_kw": round(
            float((load_plus - load_plus.shift(1))[valid_j].abs().median()), 2
        ),
        "med_abs_dload_minus_sign_kw": round(
            float((load_minus - load_minus.shift(1))[valid_j].abs().median()), 2
        ),
    }

    # Assert expected convention: +battery_kw = DISCHARGE, -battery_kw = CHARGE
    assert results["soc_t_minus_prev"]["corr_batt_dsoc"] < -0.8, (
        f"Expected strong negative corr(battery_kw, dSOC), got {results['soc_t_minus_prev']['corr_batt_dsoc']}"
    )
    assert (
        results["power_balance_jump_test"]["med_abs_dload_plus_sign_kw"]
        < results["power_balance_jump_test"]["med_abs_dload_minus_sign_kw"]
    ), "Power balance jump test failed for load = grid + solar + battery!"

    results["verified_convention"] = "positive=discharge (into load), negative=charge (from bus)"
    results["verified_load_formula"] = "building_load_kw = grid_purchase_kw + solar_kw + battery_kw"
    return results


def make_diagnostic_plot(df: pd.DataFrame, out_path: Path = config.STAGE1_PLOT_PNG) -> None:
    """Save a 4-panel Stage 1 verification figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

    # Panel 1: Battery power vs ΔSOC (sign verification)
    ax = axes[0, 0]
    soc_clean = df["battery_soc_pct_raw"].where(
        (df["battery_soc_pct_raw"] >= 0) & (df["battery_soc_pct_raw"] <= 100)
    )
    dsoc = soc_clean - soc_clean.shift(1)
    valid = df["battery_kw"].notna() & dsoc.notna() & (df["battery_kw"].abs() > 2) & (dsoc.abs() < 40)
    ax.scatter(df.loc[valid, "battery_kw"], dsoc[valid], s=6, alpha=0.25, color="#1f77b4")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.axvline(0, color="k", lw=0.8, ls="--")
    corr = df.loc[valid, "battery_kw"].corr(dsoc[valid])
    ax.set_title(f"Battery Power (10101) vs ΔSOC (r = {corr:.3f})")
    ax.set_xlabel("battery_kw (+ = discharge, − = charge)")
    ax.set_ylabel("ΔSOC (%) = SOC[t] − SOC[t−1]")
    ax.grid(alpha=0.25)

    # Panel 2: Sample summer week power balance
    ax = axes[0, 1]
    wk = df.loc["2016-07-18":"2016-07-24"]
    ax.plot(wk.index, wk["building_load_kw"], label="Building load", lw=1.6, color="#222222")
    ax.plot(wk.index, wk["grid_purchase_kw"], label="Grid purchase", lw=1.2, alpha=0.85, color="#1f77b4")
    ax.plot(wk.index, wk["solar_kw"], label="Solar (10307)", lw=1.2, color="#ff7f0e")
    ax.plot(wk.index, wk["battery_kw"], label="Battery (+dis/−chg)", lw=1.0, color="#2ca02c")
    ax.set_title("Power Balance — Sample Summer Week (Jul 2016)")
    ax.set_ylabel("kW")
    ax.legend(fontsize=8, ncol=2)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.25)

    # Panel 3: Mean hourly load profile by day type
    ax = axes[1, 0]
    for label, mask, color in [
        ("Weekday (Summer)", (df["is_low_price_day"] == 0) & df.index.month.isin([7, 8, 9]), "#d62728"),
        ("Weekday (Non-summer)", (df["is_low_price_day"] == 0) & ~df.index.month.isin([7, 8, 9]), "#1f77b4"),
        ("Sunday / Holiday", df["is_low_price_day"] == 1, "#2ca02c"),
    ]:
        prof = df.loc[mask].groupby(df.loc[mask].index.hour)["building_load_kw"].mean()
        ax.plot(prof.index, prof.values, label=label, lw=1.8, color=color)
    ax.set_title("Mean Diurnal Building Load Profile")
    ax.set_xlabel("Hour of day (JST)")
    ax.set_ylabel("Mean load (kW)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: Missing data availability timeline (daily % missing)
    ax = axes[1, 1]
    miss_cols = ["grid_purchase_kw", "solar_kw", "battery_kw", "battery_soc_pct_raw", "irradiance_wm2"]
    daily_miss = df[miss_cols].isna().resample("D").mean() * 100.0
    im = ax.imshow(
        daily_miss.T.values,
        aspect="auto",
        cmap="Reds",
        vmin=0,
        vmax=100,
        interpolation="nearest",
    )
    ax.set_yticks(range(len(miss_cols)))
    ax.set_yticklabels(["Grid (10203)", "Solar (10307)", "Battery (10101)", "SOC (12152)", "Irrad. (20104)"], fontsize=8)
    tick_idx = np.linspace(0, len(daily_miss) - 1, 7, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([daily_miss.index[i].strftime("%Y-%m") for i in tick_idx], rotation=25, fontsize=8)
    ax.set_title("Daily Missing % After Short-Gap Fill (≤2 h)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="% missing")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_stage1() -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Execute full Stage 1 pipeline and save processed dataset, logs, and diagnostics."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.STAGE1_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load raw files
    df, sentinel_counts = load_summarized_hourly()
    irr_s, irr_sentinels = load_hourly_irradiance()
    sentinel_counts["irradiance_wm2"] = irr_sentinels
    holidays = load_holidays()
    prices = load_monthly_prices()

    df["irradiance_wm2"] = irr_s.reindex(df.index)

    # 2. Record raw missing counts before cleaning
    core_cols = ["battery_kw", "grid_purchase_kw", "solar_kw", "battery_soc_pct_raw", "irradiance_wm2"]
    raw_missing_counts = {c: int(df[c].isna().sum()) for c in core_cols}

    # 3. Clean small negative night-time solar noise (documented in Vink et al. 2019)
    n_solar_neg = int((df["solar_kw"] < 0).sum())
    df["solar_kw"] = df["solar_kw"].mask(df["solar_kw"] < 0, 0.0)

    # 4. Flag and preserve SOC > 100% calibration artifacts
    df["soc_gt100_flag"] = (df["battery_soc_pct_raw"] > 100.0).astype(int)
    n_soc_gt100 = int(df["soc_gt100_flag"].sum())
    soc_gt100_max = float(df["battery_soc_pct_raw"].max())
    df["battery_soc_pct"] = df["battery_soc_pct_raw"].clip(lower=0.0, upper=100.0)

    # 5. Fill ONLY short gaps (<= 2 hours) and log all gaps
    df, gap_log = fill_short_gaps_and_log(df, cols=core_cols, max_gap_hours=config.MAX_INTERP_GAP_HOURS)
    # Keep clipped SOC synchronized where raw SOC was interpolated
    df["battery_soc_pct"] = df["battery_soc_pct_raw"].clip(lower=0.0, upper=100.0)

    # 6. Verify battery power sign convention
    sign_check = verify_battery_sign(df)

    # 7. Derive building load from verified power balance: L = P_grid + P_solar + P_batt
    df["building_load_kw"] = df["grid_purchase_kw"] + df["solar_kw"] + df["battery_kw"]
    load_stats = {
        "valid_hours": int(df["building_load_kw"].notna().sum()),
        "missing_hours": int(df["building_load_kw"].isna().sum()),
        "negative_hours": int((df["building_load_kw"] < 0).sum()),
        "min_kw": round(float(df["building_load_kw"].min()), 3),
        "p01_kw": round(float(df["building_load_kw"].quantile(0.01)), 3),
        "median_kw": round(float(df["building_load_kw"].median()), 3),
        "mean_kw": round(float(df["building_load_kw"].mean()), 3),
        "p99_kw": round(float(df["building_load_kw"].quantile(0.99)), 3),
        "max_kw": round(float(df["building_load_kw"].max()), 3),
    }

    # Check solar 4-array sum consistency
    array_cols = ["solar_array1_kw", "solar_array2_kw", "solar_array3_kw", "solar_array4_kw"]
    sol_diff = (df["solar_kw"] - df[array_cols].sum(axis=1, min_count=4)).dropna()
    solar_consistency = {
        "mean_diff_kw": round(float(sol_diff.mean()), 4),
        "p99_abs_diff_kw": round(float(sol_diff.abs().quantile(0.99)), 4),
        "max_abs_diff_kw": round(float(sol_diff.abs().max()), 4),
    }

    # 8. Attach exact TOU tariff and calendar flags
    cal = assign_tariff_and_calendar(df.index, prices, holidays)
    df = pd.concat([df, cal], axis=1)

    # Post-cleaning missing counts
    clean_missing_counts = {c: int(df[c].isna().sum()) for c in core_cols + ["building_load_kw"]}
    tariff_tier_summary = (
        df.groupby("tariff_tier")["tariff_yen_kwh"]
        .agg(["count", "min", "max", "mean"])
        .round(3)
        .to_dict(orient="index")
    )

    # Irradiance alignment check
    irr_corr_shift0 = float(df["solar_kw"].corr(df["irradiance_wm2"]))

    audit = {
        "date_start": df.index.min().strftime("%Y-%m-%d %H:%M"),
        "date_end": df.index.max().strftime("%Y-%m-%d %H:%M"),
        "total_hours": int(len(df)),
        "expected_hours": int(len(pd.date_range(df.index.min(), df.index.max(), freq="h"))),
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "sentinel_minus999999_replaced": sentinel_counts,
        "solar_negative_values_clipped_to_zero": n_solar_neg,
        "soc_gt100_calibration_outliers": {
            "count": n_soc_gt100,
            "max_raw_pct": round(soc_gt100_max, 2),
        },
        "raw_missing_hours": raw_missing_counts,
        "clean_missing_hours": clean_missing_counts,
        "gap_counts": {
            "total_runs": int(len(gap_log)),
            "interpolated_runs_le_2h": int((gap_log["action"] == "interpolated_linear").sum()),
            "interpolated_hours": int(gap_log.loc[gap_log["action"] == "interpolated_linear", "length_hours"].sum()),
            "unfilled_long_runs_gt_2h": int((gap_log["action"] == "unfilled_long_gap").sum()),
            "unfilled_edge_runs": int((gap_log["action"] == "unfilled_edge_gap").sum()),
        },
        "battery_sign_verification": sign_check,
        "building_load_stats": load_stats,
        "solar_4array_consistency": solar_consistency,
        "irradiance_solar_corr_hour_minus_1": round(irr_corr_shift0, 5),
        "tariff_tier_summary": tariff_tier_summary,
        "n_holidays_in_csv": int(len(holidays)),
    }

    # 9. Save outputs
    df.to_csv(config.STAGE1_CLEAN_CSV)
    gap_log.to_csv(config.STAGE1_GAP_LOG_CSV, index=False)
    config.STAGE1_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    make_diagnostic_plot(df)

    return df, audit, gap_log


if __name__ == "__main__":
    df_out, audit_out, gap_log_out = run_stage1()
    print("STAGE 1 COMPLETE!")
    print(f"Saved cleaned dataset: {config.STAGE1_CLEAN_CSV} ({df_out.shape})")
    print(f"Saved gap log:         {config.STAGE1_GAP_LOG_CSV} ({len(gap_log_out)} runs)")
    print(f"Saved audit JSON:      {config.STAGE1_AUDIT_JSON}")
    print(f"Saved diagnostic plot: {config.STAGE1_PLOT_PNG}")
    print("\n--- AUDIT SUMMARY ---")
    print(json.dumps(audit_out, indent=2))
    print("\n--- GAP LOG ---")
    print(gap_log_out.to_string(index=False))
