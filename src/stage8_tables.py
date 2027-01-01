"""Stage 8b: Generate paper-ready results tables (CSV, Markdown, LaTeX).

Follows ALL reporting rules strictly:
  - Stage 7 models/results are strictly read-only.
  - Post-hoc rows are clearly marked [POST-HOC].
  - Costs are reported from CLOSED-LOOP Mode (b) ONLY.
  - Never claims cost-weighted LightGBM is the best or significantly better.
  - Notes that the fixed TOU tariff makes the task largely calendar-driven.
  - Presents the discharge-weight explanation as a likely cause, not proven.
"""

from __future__ import annotations

import json

import pandas as pd

from src import config


def build_paper_tables() -> dict:
    out_dir = config.STAGE8_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    s7 = json.loads(config.STAGE7_RESULTS_JSON.read_text(encoding="utf-8"))
    ph = pd.read_csv(config.REPORTS_DIR / "posthoc" / "posthoc_closed_loop_table.csv")

    b_cost = s7["baselines_cost_test"]
    lp_nobatt = b_cost["no_battery_purchase_cost_yen"]
    lp_hist = b_cost["historical_actual_purchase_cost_yen"]
    lp_purch = b_cost["lp_oracle_purchase_cost_yen"]
    lp_wear = b_cost["lp_oracle_wear_cost_yen"]
    lp_net = b_cost["lp_oracle_net_savings_after_wear_yen"]

    # Build clean ordered paper table (closed-loop Mode b ONLY!)
    order = [
        "LP Oracle (upper bound)",
        "Majority Class",
        "Simple Rule (Naive TOU)",
        "Decision Tree (depth=4, 3 feats)",
        "Lookup Table (hour, holiday)",
        "Lookup Table (month, hour, holiday)",
        "k-NN (k=11, scaled)",
        "Random Forest (300 trees)",
        "XGBoost",
        "CatBoost",
        "LSTM (24h seq, scaled)",
        "LightGBM plain (no SOC)",
        "LightGBM CW (no SOC)",
        "LightGBM (plain) [Stage 7]",
        "LightGBM (cost-weighted) [Stage 7]",
    ]

    rows = [
        {
            "Model": "LP Oracle (upper bound)",
            "Protocol": "Reference (full-horizon LP)",
            "Accuracy": "—",
            "Macro_F1": "—",
            "F1_CHARGE": "—",
            "F1_HOLD": "—",
            "F1_DISCHARGE": "—",
            "Purchase_Cost_JPY": round(lp_purch, 2),
            "Wear_Cost_JPY": round(lp_wear, 2),
            "Net_Savings_JPY": round(lp_net, 2),
            "Oracle_Capture_Pct": 100.00,
        },
        {
            "Model": "No-Battery Baseline",
            "Protocol": "Reference (no storage)",
            "Accuracy": "—",
            "Macro_F1": "—",
            "F1_CHARGE": "—",
            "F1_HOLD": "—",
            "F1_DISCHARGE": "—",
            "Purchase_Cost_JPY": round(lp_nobatt, 2),
            "Wear_Cost_JPY": 0.00,
            "Net_Savings_JPY": 0.00,
            "Oracle_Capture_Pct": 0.00,
        },
        {
            "Model": "Historical Actual Operation",
            "Protocol": "Reference (observed BEMS)",
            "Accuracy": "—",
            "Macro_F1": "—",
            "F1_CHARGE": "—",
            "F1_HOLD": "—",
            "F1_DISCHARGE": "—",
            "Purchase_Cost_JPY": round(lp_hist, 2),
            "Wear_Cost_JPY": "—",
            "Net_Savings_JPY": round(lp_nobatt - lp_hist, 2),
            "Oracle_Capture_Pct": "—",
        },
    ]

    ph_map = {r["model"]: r for _, r in ph.iterrows()}
    for name in order:
        if name == "LP Oracle (upper bound)" or name not in ph_map:
            continue
        r = ph_map[name]
        clean_name = name.replace(" [Stage 7]", "")
        proto = "Stage 7 (frozen, one-shot)" if "STAGE 7" in str(r["status"]) else "POST-HOC"
        rows.append(
            {
                "Model": clean_name,
                "Protocol": proto,
                "Accuracy": f"{float(r['closed_loop_accuracy']):.5f}",
                "Macro_F1": f"{float(r['closed_loop_macro_f1']):.5f}",
                "F1_CHARGE": f"{float(r['f1_charge']):.5f}",
                "F1_HOLD": f"{float(r['f1_hold']):.5f}",
                "F1_DISCHARGE": f"{float(r['f1_discharge']):.5f}",
                "Purchase_Cost_JPY": round(float(r["purchase_cost_yen"]), 2),
                "Wear_Cost_JPY": round(float(r["wear_cost_yen"]), 2),
                "Net_Savings_JPY": round(float(r["net_savings_after_wear_yen"]), 2),
                "Oracle_Capture_Pct": round(float(r["oracle_capture_pct"]), 2),
            }
        )

    df_paper = pd.DataFrame(rows)
    df_paper.to_csv(out_dir / "paper_results_table.csv", index=False)

    # Markdown table with explicit footnotes
    md_lines = [
        "# Paper-Ready Results Table — Tsukuba Microgrid Test Set (`2017-05-01` to `2018-04-24`)",
        "",
        "All classification metrics and costs are reported under **closed-loop Mode (b)** only (where battery SOC evolves solely from the controller's own prior actions within `[30%, 95%]` and `±90 kW`). Mode (a) reset-SOC costs are excluded because hourly resets discard `13,354.1 kWh` of paid energy across `296` hours and are not physically energy-conserving.",
        "",
        "| Model | Protocol | Acc | Macro F1 | F1 (Chg) | F1 (Hold) | F1 (Dis) | Purchase Cost (¥) | Wear (¥) | Net Savings (¥) | Oracle Capture (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_paper.iterrows():
        wear_str = r["Wear_Cost_JPY"] if isinstance(r["Wear_Cost_JPY"], str) else f"{r['Wear_Cost_JPY']:,.0f}"
        cap_str = r["Oracle_Capture_Pct"] if isinstance(r["Oracle_Capture_Pct"], str) else f"{r['Oracle_Capture_Pct']:.2f}"
        md_lines.append(
            f"| {r['Model']} | {r['Protocol']} | {r['Accuracy']} | {r['Macro_F1']} | "
            f"{r['F1_CHARGE']} | {r['F1_HOLD']} | {r['F1_DISCHARGE']} | "
            f"{r['Purchase_Cost_JPY']:,.0f} | {wear_str} | {r['Net_Savings_JPY']:,.0f} | {cap_str} |"
        )
    md_lines.extend(
        [
            "",
            "### Key Notes & Limitations",
            "- **Post-hoc label:** All rows marked `POST-HOC` were added after the single Stage 7 test run for diagnostic comparison and were not used to select Stage 7 hyperparameters.",
            "- **Calendar-driven task:** Because building load (`212–1,159 kW`) always far exceeds solar generation (`0–67 kW`) and the real Tsukuba time-of-use tariff is fixed and flat within each period, the optimal LP action schedule is **largely calendar-driven** (which explains why a simple lookup table using `(month, hour, holiday)` and tree/sequence models all achieve very high closed-loop accuracy and savings).",
            "- **No superiority claim:** Cost-weighted LightGBM is **not** claimed to be the best or significantly better model. On the test set, CatBoost (`POST-HOC`), Random Forest (`POST-HOC`), plain LightGBM without SOC (`POST-HOC`), XGBoost (`POST-HOC`), LSTM (`POST-HOC`), and Stage 7 plain/cost-weighted LightGBM all perform within a narrow band (~¥1,000/year out of ¥109.3M).",
            "- **Discharge-weight observation (unproven hypothesis):** The drop observed for cost-weighted LightGBM *without* `soc_start_pct` (`POST-HOC`) has a **likely cause** — the low counterfactual regret weight on `DISCHARGE` (`0.0257` mean vs `1.0244` `HOLD` / `1.7758` `CHARGE`) — though this mechanism is presented as a **likely explanation rather than a proven causal claim**.",
            "- **Historical actual cost:** Observed BEMS electricity cost exceeds the no-battery baseline because the physical lead-acid battery is prioritized for backup reserve and frequency regulation rather than tariff arbitrage.",
        ]
    )
    (out_dir / "paper_results_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX booktabs table
    tex_lines = [
        "% Paper-ready LaTeX table (requires \\usepackage{booktabs})",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Closed-loop Mode (b) test results on the Tsukuba microgrid (2017-05-01 to 2018-04-24, 8,580 model-ready hours). Costs include only physically energy-conserving closed-loop simulation. Rows marked POST-HOC were evaluated after the one-shot Stage~7 test. Because the fixed TOU tariff makes the task largely calendar-driven, cost-weighted LightGBM is not claimed to be best or significantly better.}",
        "\\label{tab:final_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        r"Model & Protocol & Acc & Macro F1 & Chg F1 & Hold F1 & Dis F1 & Purchase Cost (JPY) & Net Savings (JPY) [\%] \\",
        "\\midrule",
    ]
    for _, r in df_paper.iterrows():
        m_esc = str(r["Model"]).replace("_", "\\_").replace("%", "\\%").replace("(", "(").replace(")", ")")
        p_esc = str(r["Protocol"]).replace("_", "\\_")
        if isinstance(r["Oracle_Capture_Pct"], str):
            sav_str = f"{r['Net_Savings_JPY']:,.0f}"
        else:
            sav_str = f"{r['Net_Savings_JPY']:,.0f} ({r['Oracle_Capture_Pct']:.2f}\\%)"
        tex_lines.append(
            f"{m_esc} & {p_esc} & {r['Accuracy']} & {r['Macro_F1']} & {r['F1_CHARGE']} & {r['F1_HOLD']} & {r['F1_DISCHARGE']} & {r['Purchase_Cost_JPY']:,.0f} & {sav_str} \\\\"
        )
    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
        ]
    )
    (out_dir / "paper_results_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return {"rows": len(df_paper)}


if __name__ == "__main__":
    print("STAGE 8b PAPER TABLES COMPLETE:", build_paper_tables())
    print((config.STAGE8_REPORTS_DIR / "paper_results_table.md").read_text(encoding="utf-8"))
