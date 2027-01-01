# Supervised Battery Action Prediction in a Microgrid: F1 vs. Electricity Cost

Interactive Streamlit dashboard and full reproducible code repository for studying whether a higher classification **macro F1** score leads to lower closed-loop electricity cost in supervised battery control (`CHARGE`, `HOLD`, `DISCHARGE`), comparing a fixed time-of-use (TOU) retail tariff against simulated wholesale spot prices.

> **Currency Note:** The original data and results are Japanese and recorded in **Japanese yen (JPY)**. For readability, the Streamlit dashboard converts monetary values **at display time only** using one fixed approximate rate: **`1 JPY = 0.575 INR`** (31 December 2026), formatted in Indian numbering (e.g., `₹1,12,107`). This does **not** represent Indian electricity prices. Result CSV/JSON files remain unmodified in JPY.

---

## Credits & Simulation Notice

- **Tsukuba Microgrid Dataset:** Vink, K., Ankyu, E., & Koyama, M. (2019). *Multiyear microgrid data from a research building in Tsukuba, Japan.* **Scientific Data**, 6, 190020. DOI: [10.1038/sdata.2019.20](https://doi.org/10.1038/sdata.2019.20) | Dataset: [10.6084/m9.figshare.c.4176698](https://doi.org/10.6084/m9.figshare.c.4176698)
- **JEPX Spot Prices:** Japan Electric Power Exchange (JEPX) Day-Ahead Spot Market Summary (`FY2014–FY2018`, Tokyo area). Official portal: [https://www.jepx.jp/en/electricpower/market/data/](https://www.jepx.jp/en/electricpower/market/data/)
- **Important:** All `spot_1x` scenarios represent **simulated wholesale exposure** applied to the Tsukuba building telemetry rather than its actual retail TOU bill.

---

## Main Findings (Closed-Loop Mode (b) Only)

Test window: `2017-05-01` to `2018-04-24` (`8,580` model-ready hours; **previously viewed once in Stage 7 for `tou_1x`**). Battery: `326 kWh`, `±90 kW`, SOC `30%–95%`, `95%` one-way efficiency, wear cost `¥0.50/kWh`.

1. **Simulated JEPX Spot Prices (`spot_1x`, SIMULATED):**
   - ML models clearly outperform both the **Fair Domain Rule** (`+¥95,254` to `+¥97,712`; 4-week block 95% CIs exclude zero) and the **`(month, hour, holiday)` Lookup Table** (`+¥208,241` to `+¥210,825`; 4-week CIs exclude zero).
   - Macro F1 correlates positively with savings (`Spearman ρ = 0.7404, p = 0.00029` across all 19 models; `ρ = 0.8667, p = 0.00117` for `with_soc` models).
   - **No proven advantage for cost weighting:** `CW-LightGBM [with_soc]` (`89.81%` raw / `89.84%` adjusted capture, `0.9076` F1) shows no statistically supported gain over unweighted `XGBoost` (`+¥2,458`, 4-week CI `[−¥1,820, +¥7,029]`) or unweighted `LightGBM` (`+¥1,502`, 4-week CI `[−¥2,597, +¥6,362]`).
2. **Fixed TOU Tariff (`tou_1x`) — Including Poor Results:**
   - The fixed-tariff task is largely calendar-driven: a `(month, hour, holiday)` lookup achieves `0.99978` macro F1 and `99.42%` raw oracle capture.
   - Macro F1 does not significantly track cost (`ρ = 0.4320, p = 0.06477` overall; `ρ = 0.1662, p = 0.64639` with SOC).
   - **Main model failure:** `CW-LightGBM [with_soc]` **failed severely** (`69.86%` capture, `0.9202` F1, `−¥57,629` vs `XGBoost`, 4-week CI `[−¥91,778, −¥25,085]`). Train/validation-only diagnostic ablations indicate this is driven by non-uniform sample weighting interacting with raw price-level features under the May 2016 FIT surcharge shift (`39.90% → 99.14%` val raw capture when raw price levels are dropped alone).
   - **Terminal credit correction:** Without terminal battery credit, **`CatBoost [with_soc]`** leads (`99.68%`), not the `Fair Domain Rule` (`98.39%`). The rule only reached `99.89%` via a `¥2,915` mean-price terminal credit for ending at `82.45%` SOC after night charging.
3. **Why One-Step Tie-Aware Accuracy Is Not Used as Performance Evidence:** On `tou_1x`, `CW-LightGBM` produced `307` exact error hours (`103` consecutive 3-hour `DISCHARGE → HOLD` streaks at `08:00–10:00`, collapsing Winter capture to `19.61%`), yet one-step `TA@1` flagged only `1` hour.
4. **Tie-Break Sensitivity:** Opposite LP tie-breaks change `35.3%` of `tou_1x` labels (`F1 = 0.3384`) at near-identical cost (`−¥499` out of `¥331.18M`), and `4.68%` of `spot_1x` labels (`F1 = 0.93427`) at zero cost difference.

---

## Run the Dashboard Locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses only precomputed result files under `reports/` and `extension/reports/` and requires **no model binaries or raw datasets** (`streamlit`, `pandas`, `plotly` only).

---

## Reproducing Training & Experiments

Raw datasets, JEPX downloads, and trained model binaries are **excluded from this repository**. To reproduce the full ML pipeline (Stages 1–8 and Extension Phases 1–7):

1. Install full dependencies:
   ```bash
   pip install -r requirements-full.txt
   ```
2. Download the Tsukuba microgrid CSVs separately from Figshare ([10.6084/m9.figshare.c.4176698](https://doi.org/10.6084/m9.figshare.c.4176698)) into `data/raw/`, and the JEPX Tokyo day-ahead spot summaries (`FY2014–FY2018`) from [JEPX](https://www.jepx.jp/en/electricpower/market/data/) (automated by `extension/phase2_jepx.py`).
3. Run pipeline scripts in order (`src/stage1_clean.py` … `src/stage8_tables.py`, then `extension/phase1_audit.py` … `extension/phase7_extra_stats.py`).
