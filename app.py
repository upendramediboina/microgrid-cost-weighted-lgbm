"""Streamlit Dashboard — Tsukuba Microgrid Battery Action Prediction (INR Display Copy).

All original datasets, CSVs, and JSONs remain unmodified in Japanese yen (JPY).
Currency conversion uses ONE fixed display-time rate: 1 JPY = 0.575 INR (approx., 31 Dec 2026).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "reports"
EXT_REPORTS = PROJECT_ROOT / "extension" / "reports"

# Single fixed display-time conversion rate (approximate, 31 December 2026)
JPY_TO_INR = 0.575
INR_NOTE = (
    "Original data is in Japanese yen; converted at one fixed rate for readability "
    "(1 JPY = 0.575 INR, approximate rate, 31 December 2026). "
    "This does not represent Indian electricity prices."
)


def fmt_inr(val: float | int | str, decimals: int = 0) -> str:
    """Format a numeric INR value using the Indian grouping system (e.g. ₹1,12,107)."""
    if val is None or val == "—" or (isinstance(val, float) and pd.isna(val)):
        return "—"
    num = float(val)
    neg = num < 0
    num = abs(num)
    s = f"{num:.{decimals}f}"
    if "." in s:
        int_part, frac_part = s.split(".")
        frac_str = "." + frac_part
    else:
        int_part, frac_str = s, ""
    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        int_fmt = ",".join(reversed(groups)) + "," + last3
    else:
        int_fmt = int_part
    sign = "−" if neg else ""
    return f"{sign}₹{int_fmt}{frac_str}"


def jpy_to_inr_str(jpy_val: float | int | str, decimals: int = 0) -> str:
    if jpy_val is None or jpy_val == "—" or (isinstance(jpy_val, float) and pd.isna(jpy_val)):
        return "—"
    return fmt_inr(float(jpy_val) * JPY_TO_INR, decimals=decimals)


def convert_df_display(
    df: pd.DataFrame,
    money_cols: dict[str, tuple[str, int]],
) -> pd.DataFrame:
    """Return a display copy with JPY columns converted to formatted INR strings (no source mutation)."""
    out = df.copy()
    rename_map = {}
    for col, (new_name, dec) in money_cols.items():
        if col in out.columns:
            out[col] = out[col].apply(lambda v, d=dec: jpy_to_inr_str(v, decimals=d))
            rename_map[col] = new_name
    return out.rename(columns=rename_map)


st.set_page_config(
    page_title="Tsukuba Microgrid — F1 vs Cost Battery Control (INR Display)",
    page_icon="🔋",
    layout="wide",
)

st.title("🔋 Supervised Battery Action Prediction in a Microgrid: F1 vs. Electricity Cost")
st.caption(
    "Tsukuba Research Building (Vink et al., Scientific Data, 2019 — DOI 10.1038/sdata.2019.20) | "
    "JEPX Tokyo Day-Ahead Spot Prices (SIMULATED — credited to JEPX) | "
    "Battery: 326 kWh, ±90 kW, SOC 30%–95%, 95% one-way efficiency | Display currency: INR (₹)"
)

st.warning(f"**Currency Note:** {INR_NOTE}")

st.info(
    "**Main Claim (Extension Study):** Under **simulated JEPX spot prices**, ML models clearly beat both the "
    "fair domain rule and the calendar lookup table. **No statistically proven advantage is found for cost weighting** "
    "over unweighted XGBoost or LightGBM. On the **fixed TOU tariff**, the main model (cost-weighted LightGBM) "
    "**failed severely** (69.86% oracle capture). **All costs use closed-loop Mode (b) only.** "
    "Test dates (2017-05-01 to 2018-04-24) were already viewed once in Stage 7 for `tou_1x`. "
    "One-step tie-aware accuracy is **not** used as performance evidence because it misses repeated errors."
)


@st.cache_data
def load_all():
    out = {
        "paper_df": pd.read_csv(REPORTS / "stage8" / "paper_results_table.csv"),
        "traces": pd.read_csv(REPORTS / "stage7" / "stage7_closed_loop_traces.csv", index_col="timestamp", parse_dates=True),
        "s5_df": pd.read_csv(REPORTS / "stage5" / "stage5_val_metrics.csv"),
        "s6_exp": pd.read_csv(REPORTS / "stage6" / "stage6_experiments.csv"),
        "s7_json": json.loads((REPORTS / "stage7" / "stage7_final_results.json").read_text(encoding="utf-8")),
        "cw_audit": json.loads((REPORTS / "stage5" / "cost_weights_audit.json").read_text(encoding="utf-8")),
        "shap_cw": pd.read_csv(REPORTS / "stage8" / "shap_importance_cw_lgbm.csv"),
        "shap_plain": pd.read_csv(REPORTS / "stage8" / "shap_importance_plain_lgbm.csv"),
        "ph_lookup": json.loads((REPORTS / "posthoc" / "lookup_month_hour_holiday_result.json").read_text(encoding="utf-8")),
        "ph_audit": json.loads((REPORTS / "posthoc" / "posthoc_results.json").read_text(encoding="utf-8")),
    }
    ext_ok = (EXT_REPORTS / "phase5" / "phase5_summary.json").exists()
    out["ext_ok"] = ext_ok
    if ext_ok:
        out["p5_sum"] = json.loads((EXT_REPORTS / "phase5" / "phase5_summary.json").read_text(encoding="utf-8"))
        out["p6_sum"] = json.loads((EXT_REPORTS / "phase6" / "phase6_summary.json").read_text(encoding="utf-8"))
        out["tc_tou"] = pd.read_csv(EXT_REPORTS / "phase6" / "phase6_savings_with_without_credit_tou_1x.csv")
        out["tc_spot"] = pd.read_csv(EXT_REPORTS / "phase6" / "phase6_savings_with_without_credit_spot_1x.csv")
        out["ba_tou"] = pd.read_csv(EXT_REPORTS / "phase6" / "phase6_bootstrap_audit_tou_1x.csv")
        out["ba_spot"] = pd.read_csv(EXT_REPORTS / "phase6" / "phase6_bootstrap_audit_spot_1x.csv")
        out["diag_tou"] = pd.read_csv(EXT_REPORTS / "phase6" / "phase6_diagnostic_trainval_tou_1x.csv")
        out["diag_spot"] = pd.read_csv(EXT_REPORTS / "phase6" / "phase6_diagnostic_trainval_spot_1x.csv")
        out["sens_tou"] = pd.read_csv(EXT_REPORTS / "phase5" / "phase5_sensitivity_tou_1x.csv")
        out["sens_spot"] = pd.read_csv(EXT_REPORTS / "phase5" / "phase5_sensitivity_spot_1x.csv")
        p7_tou = EXT_REPORTS / "phase7" / "phase7_paired_diffs_1w_4w_tou_1x.csv"
        p7_spot = EXT_REPORTS / "phase7" / "phase7_paired_diffs_1w_4w_spot_1x.csv"
        if p7_tou.exists() and p7_spot.exists():
            out["p7_tou"] = pd.read_csv(p7_tou)
            out["p7_spot"] = pd.read_csv(p7_spot)
    return out


data = load_all()
s7_b = data["s7_json"]["baselines_cost_test"]
paper_df = data["paper_df"]

tabs = st.tabs(
    [
        "🧪 Extension: Phase 5 Results",
        "📈 Extension: 1w/4w Paired Diffs & Sensitivity",
        "🧠 Extension: SHAP & Error Analysis",
        "🔬 Extension: Diagnostics (Train/Val Only)",
        "📊 Original Stage 7 (Mode b)",
        "⚡ Original Test Dispatch",
        "🔍 Original Post-Hoc Audits",
    ]
)

with tabs[0]:
    st.subheader("Extension Study — Frozen Phase 5 Test Results (With & Without Terminal Credit, ₹ INR)")
    if not data["ext_ok"]:
        st.warning("Extension outputs not found.")
    else:
        st.caption(
            f"Closed-loop Mode (b) over 2017-05-01 to 2018-04-24 (8,580 model-ready hours). "
            f"Test dates were previously viewed once in Stage 7 for `tou_1x`. `spot_1x` uses **simulated** JEPX wholesale spot prices. "
            f"All money values displayed in INR at 1 JPY = {JPY_TO_INR} INR."
        )
        scen = st.radio("Scenario", ["spot_1x (SIMULATED — JEPX)", "tou_1x (Fixed TOU)"], horizontal=True)
        is_spot = scen.startswith("spot_1x")
        tc_df = data["tc_spot"] if is_spot else data["tc_tou"]
        sid_lbl = "spot_1x" if is_spot else "tou_1x"
        oracle_sav = data["p6_sum"]["terminal_and_bootstrap_audit"][sid_lbl]["lp_raw_net_savings_no_credit_yen"]
        term_p_jpy = data["p6_sum"]["terminal_and_bootstrap_audit"][sid_lbl]["term_valuation_price_yen_kwh"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("LP Oracle Savings", jpy_to_inr_str(oracle_sav), f"term SOC = 30.0% ({fmt_inr(0)} credit)")
        cw = tc_df[tc_df["key"] == "lgbm_cw__with_soc"].iloc[0]
        pl = tc_df[tc_df["key"] == "lgbm_plain__with_soc"].iloc[0]
        rl = tc_df[tc_df["key"] == "rule__with_soc"].iloc[0]
        c2.metric("CW-LightGBM [main]", f"{cw['cl_macro_f1']:.4f} F1", f"{cw['raw_oracle_capture_pct_no_credit']:.2f}% raw / {cw['adj_oracle_capture_pct_with_credit']:.2f}% adj")
        c3.metric("Plain LightGBM", f"{pl['cl_macro_f1']:.4f} F1", f"{pl['raw_oracle_capture_pct_no_credit']:.2f}% raw / {pl['adj_oracle_capture_pct_with_credit']:.2f}% adj")
        c4.metric("Fair Domain Rule", f"{rl['cl_macro_f1']:.4f} F1", f"{rl['raw_oracle_capture_pct_no_credit']:.2f}% raw / {rl['adj_oracle_capture_pct_with_credit']:.2f}% adj")

        if not is_spot:
            st.warning(
                f"**Terminal-credit note (`tou_1x`):** Without terminal battery credit, **CatBoost [with_soc]** has the highest raw capture "
                f"(99.68%, {jpy_to_inr_str(194349.72)}) — NOT Fair Domain Rule (98.39%, {jpy_to_inr_str(191831.91)}). "
                f"The rule only reached 99.89% after receiving a {jpy_to_inr_str(2915.09)} credit for 82.45% final SOC valued at "
                f"the all-hours mean price ({jpy_to_inr_str(term_p_jpy, 2)}/kWh) vs night-charge price ({jpy_to_inr_str(15.18, 2)}/kWh)."
            )

        sc_plot = tc_df.copy()
        sc_plot["raw_sav_inr_str"] = sc_plot["raw_net_savings_yen_no_credit"].apply(lambda v: jpy_to_inr_str(v, 0))
        sc_plot["adj_sav_inr_str"] = sc_plot["adj_net_savings_yen_with_credit"].apply(lambda v: jpy_to_inr_str(v, 0))
        fig_sc = px.scatter(
            sc_plot,
            x="cl_macro_f1",
            y="raw_oracle_capture_pct_no_credit",
            color="soc_mode",
            text="model",
            custom_data=["model", "raw_sav_inr_str", "adj_sav_inr_str"],
            title=f"{sid_lbl}: Closed-Loop Macro F1 vs. Raw Oracle Capture (%, No Terminal Credit)",
            labels={"cl_macro_f1": "Closed-Loop Macro F1", "raw_oracle_capture_pct_no_credit": "Raw Oracle Capture (%)"},
        )
        fig_sc.update_traces(
            textposition="top center",
            textfont_size=8,
            hovertemplate="<b>%{customdata[0]}</b><br>Macro F1: %{x:.4f}<br>Raw Capture: %{y:.2f}%<br>Raw Savings: %{customdata[1]}<br>Adj. Savings: %{customdata[2]}<extra></extra>",
        )
        fig_sc.update_layout(height=470)
        st.plotly_chart(fig_sc, width="stretch")

        tc_disp = convert_df_display(
            tc_df,
            {
                "cl_purchase_cost_yen": ("cl_purchase_cost_inr", 0),
                "cl_wear_cost_yen": ("cl_wear_cost_inr", 0),
                "raw_net_savings_yen_no_credit": ("raw_net_savings_inr_no_credit", 0),
                "terminal_soc_credit_yen": ("terminal_soc_credit_inr", 0),
                "init_soc_debit_yen": ("init_soc_debit_inr", 0),
                "adj_net_savings_yen_with_credit": ("adj_net_savings_inr_with_credit", 0),
            },
        )
        st.dataframe(tc_disp, width="stretch", hide_index=True)
        p5_png = EXT_REPORTS / "phase5" / "phase5_f1_vs_cost.png"
        if p5_png.exists():
            st.image(str(p5_png), caption="Phase 5 F1 vs Adjusted Oracle Capture (%, unitless — no currency on axes)")

with tabs[1]:
    st.subheader("EXTRA POST-TEST ANALYSIS — Full-Year Paired Differences (1-Week & 4-Week Block CIs, ₹ INR) & Sensitivity")
    st.warning(
        "The 4-week block bootstrap CIs, terminal-credit-free table, and full-LP-anchored CIs below were computed "
        "**after testing** as extra diagnostic/reporting analysis. Original Phase 5 1-week CI bounds are preserved verbatim (converted at display time to ₹ INR)."
    )
    paired_money = {
        "full_year_raw_diff_yen": ("full_year_raw_diff_inr", 0),
        "full_year_adj_diff_yen": ("full_year_adj_diff_inr", 0),
        "ci95_1w_lo_yen": ("ci95_1w_lo_inr", 0),
        "ci95_1w_hi_yen": ("ci95_1w_hi_inr", 0),
        "ci95_4w_lo_yen": ("ci95_4w_lo_inr", 0),
        "ci95_4w_hi_yen": ("ci95_4w_hi_inr", 0),
    }
    if "p7_spot" in data:
        st.markdown("**Simulated JEPX Spot (`spot_1x`) — Full-Year Paired Differences (`B=2,000`, ₹ INR):**")
        st.dataframe(convert_df_display(data["p7_spot"], paired_money), width="stretch", hide_index=True)
        st.markdown("**Fixed TOU (`tou_1x`) — Full-Year Paired Differences (`B=2,000`, ₹ INR):**")
        st.dataframe(convert_df_display(data["p7_tou"], paired_money), width="stretch", hide_index=True)

    st.markdown("**Bootstrap >100% Audit (`tou_1x` vs `spot_1x`, Old Phase 5 Values Kept Verbatim, ₹ INR):**")
    ba_all = pd.concat([data["ba_tou"], data["ba_spot"]], ignore_index=True)
    ba_disp = convert_df_display(
        ba_all,
        {
            "max_week_gain_over_lp_yen": ("max_week_gain_over_lp_inr", 0),
            "min_week_gain_over_lp_yen": ("min_week_gain_over_lp_inr", 0),
            "min_boot_lp_sum_yen": ("min_boot_lp_sum_inr", 0),
            "oracle_diff_ci95_lo_yen": ("oracle_diff_ci95_lo_inr", 0),
            "oracle_diff_ci95_hi_yen": ("oracle_diff_ci95_hi_inr", 0),
            "full_year_diff_yen": ("full_year_diff_inr", 0),
        },
    ).rename(columns={"weeks_model_beats_lp_gt1yen": "weeks_beat_lp_gt_rs0.58", "weeks_model_loses_lp_gt1yen": "weeks_lose_lp_gt_rs0.58"})
    st.dataframe(ba_disp, width="stretch", hide_index=True)

    sens_money = {
        "wear_cost_yen_kwh": ("wear_cost_inr_kwh", 2),
        "lp_oracle_adj_sav_yen": ("lp_oracle_adj_sav_inr", 0),
        "cw_lgbm_adj_sav_yen": ("cw_lgbm_adj_sav_inr", 0),
    }
    st.markdown("**Sensitivity Analysis (`CW-LGBM [with_soc]`, Frozen Models, ₹ INR):**")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("`tou_1x` Sensitivity (₹ INR)")
        st.dataframe(convert_df_display(data["sens_tou"], sens_money), width="stretch", hide_index=True)
    with c2:
        st.caption("`spot_1x` (SIMULATED) Sensitivity (₹ INR)")
        st.dataframe(convert_df_display(data["sens_spot"], sens_money), width="stretch", hide_index=True)

with tabs[2]:
    st.subheader("Extension Phase 6 — TreeSHAP & Hour/Season Error Analysis (Read-Only on Frozen Phase 5 Models)")
    st.error(
        "**One-step tie-aware accuracy (`TA@1`) misses repeated errors.** On `tou_1x`, `CW-LGBM` had **307 exact error hours** "
        "(**103 consecutive 3-hour `DISCHARGE → HOLD` streaks** at 08:00–10:00; Winter raw capture collapsed to **19.61%**), "
        "yet `TA@1` flagged only **1 error hour**."
    )
    for png_name, cap in [
        ("phase6_shap_comparison.png", "TreeSHAP Mean |SHAP| Comparison — Frozen Phase 5 Models (unitless SHAP values)"),
        ("phase6_error_analysis.png", "Error Rate by Hour & Seasonal Raw Oracle Capture (%, no currency on axes)"),
    ]:
        p = EXT_REPORTS / "phase6" / png_name
        if p.exists():
            st.image(str(p), caption=cap)

with tabs[3]:
    st.subheader("DIAGNOSTIC ONLY (Train → Validation, NOT New Results) — Cost-Weighting Ablations (₹ INR)")
    st.warning(
        "Trained strictly on `train` (2015-01 to 2016-04) and evaluated on `validation` (2016-05 to 2017-04) with zero test access. "
        "Labeled **DIAGNOSTIC ONLY**, not new test results."
    )
    diag_png = EXT_REPORTS / "phase6" / "phase6_diagnostic_ablation.png"
    if diag_png.exists():
        st.image(str(diag_png), caption="Controlled Cost-Weighting Diagnostics (%, F1 × 100 — no currency on axes)")
    diag_money = {
        "val_raw_sav_yen": ("val_raw_sav_inr", 0),
        "val_adj_sav_yen": ("val_adj_sav_inr", 0),
    }
    c1, c2 = st.columns(2)
    with c1:
        st.caption("`tou_1x` Diagnostics (Train → Val, ₹ INR)")
        st.dataframe(convert_df_display(data["diag_tou"], diag_money), width="stretch", hide_index=True)
    with c2:
        st.caption("`spot_1x` Diagnostics (Train → Val, ₹ INR)")
        st.dataframe(convert_df_display(data["diag_spot"], diag_money), width="stretch", hide_index=True)

with tabs[4]:
    st.subheader("Original Stage 7 One-Shot Test Summary — Fixed TOU, Closed-Loop Mode (b) Only (₹ INR)")
    paper_disp = convert_df_display(
        paper_df,
        {
            "Purchase_Cost_JPY": ("Purchase_Cost_INR", 0),
            "Wear_Cost_JPY": ("Wear_Cost_INR", 0),
            "Net_Savings_JPY": ("Net_Savings_INR", 0),
        },
    )
    st.dataframe(paper_disp, width="stretch", hide_index=True)

    plot_df = paper_df[paper_df["Macro_F1"] != "—"].copy()
    plot_df["Macro_F1_num"] = plot_df["Macro_F1"].astype(float)
    plot_df["Net_Savings_INR_val"] = plot_df["Net_Savings_JPY"].astype(float) * JPY_TO_INR
    plot_df["Net_Savings_INR_fmt"] = plot_df["Net_Savings_INR_val"].apply(lambda v: fmt_inr(v, 0))
    lp_oracle_inr = float(s7_b["lp_oracle_net_savings_after_wear_yen"]) * JPY_TO_INR

    col_a, col_b = st.columns(2)
    with col_a:
        fig_f1 = px.bar(
            plot_df,
            y="Model",
            x="Macro_F1_num",
            color="Protocol",
            orientation="h",
            title="Closed-Loop Macro F1 (Original Stage 7 / Post-Hoc)",
            labels={"Macro_F1_num": "Macro F1"},
            range_x=[0, 1.05],
        )
        fig_f1.update_layout(yaxis=dict(autorange="reversed"), height=460, legend_title="")
        st.plotly_chart(fig_f1, width="stretch")
    with col_b:
        fig_sav = px.bar(
            plot_df,
            y="Model",
            x="Net_Savings_INR_val",
            color="Protocol",
            orientation="h",
            custom_data=["Net_Savings_INR_fmt"],
            title="Closed-Loop Net Savings vs No-Battery (₹ INR, Test)",
            labels={"Net_Savings_INR_val": "Net Savings (₹ INR)"},
        )
        fig_sav.update_traces(
            hovertemplate="<b>%{y}</b><br>Net Savings: %{customdata[0]}<extra></extra>",
        )
        fig_sav.add_vline(
            x=lp_oracle_inr,
            line_dash="dash",
            line_color="green",
            annotation_text=f"LP Oracle ({fmt_inr(lp_oracle_inr)})",
        )
        fig_sav.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis=dict(tickprefix="₹", tickformat=",.0f"),
            height=460,
            legend_title="",
        )
        st.plotly_chart(fig_sav, width="stretch")
    st.caption(f"Note: Plotly x-axis ticks use standard comma grouping with ₹ prefix; hover labels and tables use Indian grouping (e.g. {fmt_inr(lp_oracle_inr)}). {INR_NOTE}")

with tabs[5]:
    st.subheader("Original Stage 7 Closed-Loop Dispatch & SOC Explorer")
    traces = data["traces"]
    date_range = st.date_input(
        "Select date window",
        value=(pd.Timestamp("2017-07-17").date(), pd.Timestamp("2017-07-24").date()),
        min_value=traces.index.min().date(),
        max_value=traces.index.max().date(),
    )
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        sub = traces.loc[str(date_range[0]):str(date_range[1])]
        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(x=sub.index, y=sub["opt_battery_kw"], name="LP Oracle (kW)", line=dict(color="green", dash="dash")))
        fig_d.add_trace(go.Scatter(x=sub.index, y=sub["cw_lgbm_cl_battery_kw"], name="CW-LightGBM CL (kW)", line=dict(color="crimson")))
        fig_d.add_trace(go.Scatter(x=sub.index, y=sub["plain_lgbm_cl_battery_kw"], name="Plain LightGBM CL (kW)", line=dict(color="royalblue", width=1.2)))
        fig_d.update_layout(title="Battery Power (+Discharge / −Charge, kW)", yaxis_title="kW", height=360)
        st.plotly_chart(fig_d, width="stretch")
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=sub.index, y=sub["opt_soc_start_pct"], name="LP Oracle SOC (%)", line=dict(color="green", dash="dash")))
        fig_s.add_trace(go.Scatter(x=sub.index, y=sub["cw_lgbm_cl_soc_start_pct"], name="CW-LightGBM CL SOC (%)", line=dict(color="crimson")))
        fig_s.add_hline(y=30, line_dash="dot", line_color="gray")
        fig_s.add_hline(y=95, line_dash="dot", line_color="gray")
        fig_s.update_layout(title="Battery SOC at Start of Hour (%)", yaxis_title="SOC (%)", height=310)
        st.plotly_chart(fig_s, width="stretch")

with tabs[6]:
    st.subheader("Original Post-Hoc Checks & Energy-Balance Audit (ALL MARKED POST-HOC, ₹ INR)")
    eb = data["ph_audit"]["energy_balance_and_mode_a_audit"]
    lu_sav_jpy = data["ph_lookup"]["result"]["net_savings_after_wear_yen"]
    st.markdown(
        f"- **`Lookup Table (month, hour, holiday)` [POST-HOC]:** Accuracy `0.99988`, Macro F1 `0.99978`, net savings `{jpy_to_inr_str(lu_sav_jpy)}` (`99.42%`).\n"
        "- **Closed-loop Mode (b) Energy Balance:** Max AC residual `2.274e-13 kW`, max SOC residual `5.684e-14 kWh`, `0.0 kWh` discarded.\n"
        "- **Mode (a) excluded:** Hourly resets discard `13,354.1 kWh` across `296` hours (`288` partial-charge `05:00` mornings)."
    )
    sample_df = convert_df_display(
        pd.DataFrame(eb["sample_day_2017_05_08"]),
        {
            "tariff_yen_kwh": ("tariff_inr_kwh", 2),
            "mode_a_extra_cost_yen": ("mode_a_extra_cost_inr", 2),
        },
    )
    st.dataframe(sample_df, width="stretch", hide_index=True)
    with st.expander("Original Stage 5/6 Logs & Cost Weights (₹ INR)"):
        cw_df = pd.DataFrame(data["cw_audit"]["by_class"]).T.reset_index().rename(columns={"index": "Action"})
        cw_disp = convert_df_display(
            cw_df,
            {
                "raw_mean_yen": ("raw_mean_inr", 2),
                "raw_median_yen": ("raw_median_inr", 2),
                "raw_p95_yen": ("raw_p95_inr", 2),
            },
        )
        st.dataframe(cw_disp, width="stretch", hide_index=True)
        s6_disp = convert_df_display(
            data["s6_exp"],
            {"val_closed_loop_net_sav_yen": ("val_closed_loop_net_sav_inr", 0)},
        )
        st.dataframe(s6_disp, width="stretch", hide_index=True)
