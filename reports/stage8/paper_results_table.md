# Paper-Ready Results Table — Tsukuba Microgrid Test Set (`2017-05-01` to `2018-04-24`)

All classification metrics and costs are reported under **closed-loop Mode (b)** only (where battery SOC evolves solely from the controller's own prior actions within `[30%, 95%]` and `±90 kW`). Mode (a) reset-SOC costs are excluded because hourly resets discard `13,354.1 kWh` of paid energy across `296` hours and are not physically energy-conserving.

| Model | Protocol | Acc | Macro F1 | F1 (Chg) | F1 (Hold) | F1 (Dis) | Purchase Cost (¥) | Wear (¥) | Net Savings (¥) | Oracle Capture (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LP Oracle (upper bound) | Reference (full-horizon LP) | — | — | — | — | — | 109,346,337 | 61,108 | 194,968 | 100.00 |
| No-Battery Baseline | Reference (no storage) | — | — | — | — | — | 109,602,412 | 0 | 0 | 0.00 |
| Historical Actual Operation | Reference (observed BEMS) | — | — | — | — | — | 109,738,966 | — | -136,554 | — |
| Majority Class | POST-HOC | 0.79942 | 0.29618 | 0.00000 | 0.88853 | 0.00000 | 109,602,412 | 0 | 0 | 0.00 |
| Simple Rule (Naive TOU) | POST-HOC | 0.79814 | 0.62379 | 0.00000 | 0.87369 | 0.99767 | 109,349,500 | 61,080 | 191,832 | 98.39 |
| Decision Tree (depth=4, 3 feats) | POST-HOC | 0.94674 | 0.90028 | 0.99768 | 0.96668 | 0.73647 | 109,358,794 | 60,895 | 182,723 | 93.72 |
| Lookup Table (hour, holiday) | POST-HOC | 0.94744 | 0.90144 | 0.99942 | 0.96713 | 0.73776 | 109,358,463 | 60,683 | 183,265 | 94.00 |
| Lookup Table (month, hour, holiday) | POST-HOC | 0.99988 | 0.99978 | 0.99942 | 0.99993 | 1.00000 | 109,347,895 | 60,683 | 193,834 | 99.42 |
| k-NN (k=11, scaled) | POST-HOC | 0.96107 | 0.92014 | 0.84488 | 0.97626 | 0.93927 | 109,394,698 | 50,305 | 157,409 | 80.74 |
| Random Forest (300 trees) | POST-HOC | 0.99988 | 0.99978 | 0.99942 | 0.99993 | 1.00000 | 109,347,895 | 60,683 | 193,834 | 99.42 |
| XGBoost | POST-HOC | 0.99965 | 0.99935 | 0.99942 | 0.99978 | 0.99884 | 109,348,161 | 60,854 | 193,396 | 99.19 |
| CatBoost | POST-HOC | 0.99942 | 0.99891 | 0.99942 | 0.99964 | 0.99767 | 109,347,037 | 61,026 | 194,350 | 99.68 |
| LSTM (24h seq, scaled) | POST-HOC | 0.99895 | 0.99787 | 0.99710 | 0.99942 | 0.99709 | 109,347,757 | 60,873 | 193,782 | 99.39 |
| LightGBM plain (no SOC) | POST-HOC | 0.99988 | 0.99978 | 0.99942 | 0.99993 | 1.00000 | 109,347,895 | 60,683 | 193,834 | 99.42 |
| LightGBM CW (no SOC) | POST-HOC | 0.96527 | 0.92295 | 0.99942 | 0.97874 | 0.79070 | 109,420,237 | 40,981 | 141,195 | 72.42 |
| LightGBM (plain) | Stage 7 (frozen, one-shot) | 0.99942 | 0.99891 | 0.99884 | 0.99964 | 0.99825 | 109,348,225 | 60,895 | 193,292 | 99.14 |
| LightGBM (cost-weighted) | Stage 7 (frozen, one-shot) | 0.99953 | 0.99913 | 0.99942 | 0.99971 | 0.99825 | 109,347,813 | 60,949 | 193,650 | 99.32 |

### Key Notes & Limitations
- **Post-hoc label:** All rows marked `POST-HOC` were added after the single Stage 7 test run for diagnostic comparison and were not used to select Stage 7 hyperparameters.
- **Calendar-driven task:** Because building load (`212–1,159 kW`) always far exceeds solar generation (`0–67 kW`) and the real Tsukuba time-of-use tariff is fixed and flat within each period, the optimal LP action schedule is **largely calendar-driven** (which explains why a simple lookup table using `(month, hour, holiday)` and tree/sequence models all achieve very high closed-loop accuracy and savings).
- **No superiority claim:** Cost-weighted LightGBM is **not** claimed to be the best or significantly better model. On the test set, CatBoost (`POST-HOC`), Random Forest (`POST-HOC`), plain LightGBM without SOC (`POST-HOC`), XGBoost (`POST-HOC`), LSTM (`POST-HOC`), and Stage 7 plain/cost-weighted LightGBM all perform within a narrow band (~¥1,000/year out of ¥109.3M).
- **Discharge-weight observation (unproven hypothesis):** The drop observed for cost-weighted LightGBM *without* `soc_start_pct` (`POST-HOC`) has a **likely cause** — the low counterfactual regret weight on `DISCHARGE` (`0.0257` mean vs `1.0244` `HOLD` / `1.7758` `CHARGE`) — though this mechanism is presented as a **likely explanation rather than a proven causal claim**.
- **Historical actual cost:** Observed BEMS electricity cost exceeds the no-battery baseline because the physical lead-acid battery is prioritized for backup reserve and frequency regulation rather than tariff arbitrage.
