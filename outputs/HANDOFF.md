# HANDOFF: results for the paper (TIESF 2027)

Everything here is computed from real data and checked twice: once by automated tests and once by recomputing every number from the saved predictions. Copy the numbers exactly. More detail: `outputs/RESULTS.md`, `outputs/METHODOLOGY.md`, `outputs/LIMITATIONS.md`, `DEFENSE_GUIDE.md`.

## What we did, in one paragraph (for Methods)
- **Data:**
  - Hourly data, 12 Dec 2023 to 12 Dec 2026 (26,328 hours per site), at two grid points: Jakarta (6.15° S, 106.84° E; coastal metropolitan centre) and Karawang (6.29° S, 107.25° E; inland industrial corridor).
  - Weather comes from the Open-Meteo Historical Weather API (ERA5-based reanalysis). PM2.5 comes from the Open-Meteo Air Quality API (CAMS global model), so it is **modelled, not measured by sensors**.
- **Targets:** we forecast PM2.5 and wet-bulb temperature exactly **24 hours ahead**, using only information available at forecast time. No future weather is used.
- **Models:** we compared four.
  - M1 persistence ("same as 24 h ago").
  - M2 Random Forest.
  - M3 XGBoost.
  - M4 physics-informed XGBoost: the same features and settings as M3, plus four physics feature groups.
- **Physics features (M4 only):**
  - Stull (2011) wet-bulb temperature.
  - FAO-56 vapour pressure deficit (VPD).
  - Wind stagnation / ventilation coefficient (boundary-layer height × wind speed).
  - Rain scavenging: first-order wet removal with Λ = 8.4×10⁻⁵·P^0.79 s⁻¹.
- **Validation:**
  - Rolling-origin with four 6-month test folds (Jan 2025 – Dec 2026), each trained only on earlier data.
  - A 48-hour embargo between the last training label and the first test forecast.
  - No hyperparameter tuning. All four models are scored on identical samples.
  - Automated tests check timestamp alignment and the absence of future leakage.

## Main numbers (pooled test set, n = 17,040 forecasts per row)
| Site | Target | Persistence MAE | Random Forest MAE | XGBoost MAE | Physics-XGBoost MAE | Best R² |
|---|---|---|---|---|---|---|
| Jakarta | PM2.5 (µg/m³) | 16.32 | **14.31** | 15.04 | 15.09 | 0.46 (RF) |
| Jakarta | Wet-bulb (°C) | 0.550 | **0.502** | 0.520 | 0.523 | 0.53 (RF) |
| Karawang | PM2.5 (µg/m³) | 23.60 | **20.26** | 20.78 | 20.53 | 0.63 (RF) |
| Karawang | Wet-bulb (°C) | 0.559 | **0.514** | 0.529 | 0.530 | 0.57 (RF) |

## Key findings (use these sentences)
1. **Machine learning beats the simple "same as yesterday" forecast.** PM2.5 MAE is 8–14 % lower and wet-bulb MAE is 5–9 % lower.
2. **The Random Forest was the most accurate model** for both targets at both sites. It beat XGBoost in every bootstrap resample.
3. **Adding physics features to XGBoost did not give a meaningful general improvement.**
   - Changes in MAE were −0.3 % (Jakarta PM2.5), −0.7 % (Jakarta wet-bulb), **+1.2 % (Karawang PM2.5, 95 % CI of MAE gain +0.07 to +0.44 µg/m³)** and −0.2 % (Karawang wet-bulb). Only the Karawang PM2.5 gain is statistically clear.
   - That gain is largest in the rainy season (+2.4 %), which fits the rain-scavenging physics.
   - Main reason for the small effect: the models already received temperature, humidity, wind, rain and boundary-layer height, and tree models can learn these combinations themselves. The wet-bulb and VPD physics features are near-duplicates of existing inputs.
4. **All models do worse in the dry season** (May–Oct) than in the rainy season (Nov–Apr).
5. **The models under-predict pollution peaks and miss sudden wet-bulb drops.**
   - The highest PM2.5 in the test set was 326.9 µg/m³ in Karawang on 15 Oct 2026 06:00; physics-XGBoost predicted 153.5.
   - Wet-bulb fell to about 18.5 °C during dry-air episodes on 26 Jul 2026, while the models predicted about 23 °C.
   - For rare extremes (top 5 %), the ML models detected almost none (≤ 5 %) and persistence detected 20–26 %. **This is not yet an early-warning system.**
6. **Late 2026 (Jul–Dec) wet-bulb:** every ML model was worse than persistence, because it met dry-air conditions that were rare in training.
7. **SHAP:**
   - The current PM2.5 level, season, time of day and solar radiation are the strongest predictors.
   - Physics features account for 7–22 % of the model's attributions.
   - SHAP shows what the model uses, not what causes pollution.

## 3 largest errors (physics-XGBoost), for the discussion section
| Site, target | Time (WIB) | Reference | Predicted |
|---|---|---|---|
| Jakarta PM2.5 | 1 Dec 2025 20:00 | 148.5 | 56.3 |
| Jakarta PM2.5 | 5 Dec 2025 21:00 | 144.4 | 57.0 |
| Jakarta PM2.5 | 5 Jun 2025 23:00 | 161.1 | 73.9 |
| Karawang PM2.5 | 15 Oct 2026 06:00 | 326.9 | 153.5 |
| Karawang PM2.5 | 1 Dec 2025 22:00 | 260.8 | 99.8 |
| Karawang PM2.5 | 11 Oct 2026 06:00 | 285.0 | 139.5 |
| Jakarta wet-bulb | 26 Jul 2026 04:00 | 18.5 °C | 23.3 °C |
| Karawang wet-bulb | 26 Jul 2026 00:00 | 18.4 °C | 22.9 °C |

1 Dec 2025 has huge errors at both sites, so it is a good "anomaly date" for the chemistry section.

## ⚠️ Important corrections to earlier group messages
- **"Karawang PM2.5 is 38 % higher than Jakarta"** is true for the whole dataset (ratio 1.38), but the cause is a change in the data, not a real increase.
  - In 2024 the two sites were equal (ratio 0.99).
  - On the evening of **12 Nov 2024**, the date the CAMS global model was upgraded, Karawang PM2.5 jumped overnight (about 21 → 234 µg/m³) and NO₂ doubled. Jakarta did not change.
  - Most likely a model-version artefact. If you mention the 38 %, you must mention this.
- **Do not claim an urban heat island.** Two gridded points cannot show it. The wet-bulb difference between the sites is only a few tenths of a °C.
- **Do not call PM2.5 "measured" or "observed".** Write "CAMS-modelled PM2.5".
- **Wet-bulb never went above 27.9 °C**, so we studied humid-heat variability, not dangerous heatwaves.
- **Wet-bulb temperature ≠ WBGT.** We used wet-bulb temperature only.

## Figures to put in the paper (`outputs/figures/`)
| # | File | Use it to show |
|---|---|---|
| 1 | `fig1_error_comparison.png` | main result: MAE/RMSE of all 4 models |
| 2 | `fig3_seasonal.png` | rainy vs dry season |
| 3 | `fig_event_pm25_KRW.png` | predicted vs reference PM2.5 during the worst pollution week (peaks under-predicted) |
| 4 | `fig_event_wb_JKT.png` | predicted vs reference wet-bulb around the hottest wet-bulb hour |
| 5 | `shap_beeswarm_M4_KRW_pm25.png` | SHAP for PM2.5 |
| 6 | `shap_beeswarm_M4_JKT_wb.png` | SHAP for wet-bulb |
| opt. | `fig2_jakarta_vs_karawang.png`, `fig4_fold_mae.png` | site comparison (add the CAMS-upgrade caption); stability over time |

## Suggested abstract result sentence
"Across 17,040 held-out 24-h forecasts per site and target, all machine-learning models outperformed persistence. A Random Forest was the most accurate model (PM2.5 MAE 14.3 µg/m³ in Jakarta and 20.3 µg/m³ in Karawang; wet-bulb MAE 0.50–0.51 °C). Adding physics-derived features (wet-bulb temperature, vapour pressure deficit, ventilation/stagnation and rain scavenging) to XGBoost changed MAE by −0.7 % to +1.2 %. Only the Karawang PM2.5 improvement was statistically significant, and it was strongest in the rainy season, consistent with wet scavenging. All models under-predicted rare pollution peaks."

## AI-use disclosure (put in the Methods or Acknowledgements)
"Code for data processing, modelling and figures was developed with the assistance of an AI coding assistant (Claude, Anthropic) under the team's direction. All results were computed from the stated public datasets and checked with automated leakage tests and independent recomputation."
No AI-use rule was found in the TIESF guidebook; disclosure is still the safe choice.

## Paper format reminder (guidebook)
- At most 12 pages excluding references. Arial 12, line spacing 1, margins 4-3-3-3 cm, A4.
- Submit both Word and PDF.
- Abstract at most 350 words, with 4–6 keywords.

## How to rerun
`bash run.sh` in the project folder, about 5 minutes. See `README.md`.
