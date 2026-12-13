# Results

All numbers below are computed from `outputs/predictions.csv`. The lead agent recomputed them independently, and they match `metrics.csv` exactly.
- Test set: 4 rolling-origin folds, Jan 2025 – Dec 2026.
- n = 17,040 hourly 24-h-ahead forecasts per site × target.
- PM2.5 is in µg/m³ and refers to the CAMS-modelled reference. Wet-bulb temperature (Tw) is in °C.

## 1. Overall accuracy (pooled over folds F1–F4)
| Site | Target | M1 persistence MAE / RMSE / R² | M2 random forest | M3 XGBoost | M4 physics-XGBoost |
|---|---|---|---|---|---|
| Jakarta | PM2.5 | 16.32 / 22.48 / 0.246 | **14.31 / 19.02 / 0.460** | 15.04 / 19.80 / 0.415 | 15.09 / 19.76 / 0.417 |
| Jakarta | Tw | 0.550 / 0.709 / 0.458 | **0.502 / 0.659 / 0.533** | 0.520 / 0.683 / 0.498 | 0.523 / 0.687 / 0.492 |
| Karawang | PM2.5 | 23.60 / 34.27 / 0.474 | **20.26 / 28.89 / 0.626** | 20.78 / 29.23 / 0.618 | 20.53 / 29.13 / 0.620 |
| Karawang | Tw | 0.559 / 0.720 / 0.500 | **0.514 / 0.671 / 0.566** | 0.529 / 0.688 / 0.544 | 0.530 / 0.691 / 0.540 |

- **All three ML models beat persistence** in every pooled row. PM2.5 MAE is 8–14 % lower and Tw MAE 5–9 % lower than persistence.
- **Random Forest (M2) is the most accurate model in all four rows.** It beats M3 in 100 % of block-bootstrap resamples in each row.

## 2. Physics-informed vs standard XGBoost (M4 vs M3)
Each comparison uses identical rows and hyperparameters. The CI is a 95 % moving-block bootstrap of MAE_M3 − MAE_M4; positive values mean M4 is better.

| Site | Target | MAE M3 → M4 | Relative change | 95 % CI of MAE difference | Bootstrap reps where M4 is better |
|---|---|---|---|---|---|
| Jakarta | PM2.5 | 15.04 → 15.09 | −0.3 % | [−0.20, +0.16] | 40 % |
| Jakarta | Tw | 0.520 → 0.523 | −0.7 % | [−0.011, +0.003] | 12 % |
| Karawang | PM2.5 | 20.78 → 20.53 | **+1.2 %** | [+0.07, +0.44] | 99 % |
| Karawang | Tw | 0.529 → 0.530 | −0.2 % | [−0.007, +0.005] | 40 % |

**Finding.** The physics features did not give a meaningful general improvement.
- The only statistically supported gain is a small one (1.2 %) for Karawang PM2.5. It comes mostly from the rainy season, where the gain is 2.4 % (CI [+0.20, +0.70]). This fits the rain-scavenging and stagnation features being most useful when it rains.
- Even with this gain, M4 was still no better than the Random Forest. For Karawang PM2.5 in the rainy season, M4 and M2 are statistically tied (M4 vs M2: −0.2 %, CI [−0.40, +0.25]).
- For wet-bulb temperature the physics features add nothing. Tw is already a near-deterministic function of temperature and humidity, and the model already has those, along with the past wet-bulb values (§ LIMITATIONS 3).

## 3. Rainy (Nov–Apr) vs dry (May–Oct) season, MAE
| Site | Target | Season | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|---|
| Jakarta | PM2.5 | rainy | 15.76 | **13.82** | 14.29 | 14.50 |
| Jakarta | PM2.5 | dry | 16.84 | **14.78** | 15.74 | 15.63 |
| Jakarta | Tw | rainy | 0.519 | **0.469** | 0.480 | 0.481 |
| Jakarta | Tw | dry | 0.579 | **0.533** | 0.556 | 0.562 |
| Karawang | PM2.5 | rainy | 21.69 | **18.59** | 19.09 | 18.63 |
| Karawang | PM2.5 | dry | 25.36 | **21.80** | 22.35 | 22.29 |
| Karawang | Tw | rainy | 0.518 | **0.480** | 0.493 | 0.496 |
| Karawang | Tw | dry | 0.598 | **0.546** | 0.562 | 0.561 |

All models are less accurate in the dry season, for both targets and both sites.

## 4. Fold-level MAE (M1 / M2 / M3 / M4)
| Site, target | F1 (H1 2025) | F2 (H2 2025) | F3 (H1 2026) | F4 (H2 2026) |
|---|---|---|---|---|
| JKT PM2.5 | 17.85 / **15.33** / 15.65 / 15.73 | 18.46 / **16.26** / 16.80 / 16.74 | 14.85 / **13.23** / 13.73 / 13.91 | 13.86 / **12.20** / 13.83 / 13.82 |
| JKT Tw | 0.543 / **0.464** / 0.485 / 0.492 | 0.560 / **0.478** / 0.497 / 0.491 | 0.540 / **0.481** / 0.491 / 0.497 | **0.558** / 0.594 / 0.614 / 0.624 |
| KRW PM2.5 | 22.37 / **20.15** / 20.57 / 20.27 | 25.20 / **21.55** / 21.95 / 21.76 | 20.02 / **17.16** / 17.79 / 17.48 | 27.10 / **22.35** / 22.98 / 22.81 |
| KRW Tw | 0.521 / **0.459** / 0.480 / 0.476 | 0.598 / 0.512 / 0.518 / **0.506** | 0.529 / **0.479** / 0.485 / 0.497 | **0.592** / 0.616 / 0.643 / 0.651 |

**Notable negative result.** In F4 (Jul–Dec 2026), every ML model is *worse than persistence* for wet-bulb at both sites. F4 contains unusually dry-air episodes in July 2026, when Tw fell to about 18–20 °C. Similar episodes were rare in the training years: 14–30 hours with Tw below 20 °C in 2026, versus 0–19 hours in earlier years. Against M3 fold by fold, M4 wins 3 of 8 comparisons for Tw and 6 of 8 for PM2.5, all by small margins.

## 5. Three largest M4 errors per site × target
Each listed event is at least 24 h apart from the others. The full table, with all four models, is in `worst_errors.csv`.

| Site, target | Target time (WIB) | Reference | M4 | Context |
|---|---|---|---|---|
| JKT PM2.5 | 2025-12-01 20:00 | 148.5 | 56.3 | sudden evening spike, rainy season |
| JKT PM2.5 | 2025-12-05 21:00 | 144.4 | 57.0 | sudden evening spike |
| JKT PM2.5 | 2025-06-05 23:00 | 161.1 | 73.9 | night-time spike, dry season |
| JKT Tw | 2026-07-26 04:00 | 18.5 | 23.3 | dry-air intrusion (RH ≈ 50 %) |
| JKT Tw | 2026-07-27 06:00 | 19.5 | 23.3 | same episode |
| JKT Tw | 2026-07-10 10:00 | 20.6 | 24.4 | dry-air episode |
| KRW PM2.5 | 2026-10-15 06:00 | 326.9 | 153.5 | highest value in the whole dataset; morning peak |
| KRW PM2.5 | 2025-12-01 22:00 | 260.8 | 99.8 | same date as the Jakarta spike |
| KRW PM2.5 | 2026-10-11 06:00 | 285.0 | 139.5 | October 2026 dry-season episode |
| KRW Tw | 2026-07-26 00:00 | 18.4 | 22.9 | dry-air intrusion |
| KRW Tw | 2026-07-24 22:00 | 19.9 | 23.9 | same episode |
| KRW Tw | 2026-07-10 05:00 | 19.5 | 23.0 | dry-air episode |

Pattern: the ML models **under-predict peaks** in PM2.5 and **miss sudden wet-bulb drops**. They regress towards typical values.

## 6. Extreme / upper-tail event detection (supplementary)
Thresholds come from the pre-test period only (2023-12-12 → 2024-12-31). The scores are CSI (critical success index) and POD (probability of detection).

| Site, target, threshold | Test base rate | CSI M1 / M2 / M3 / M4 | POD M1 / M2 / M3 / M4 |
|---|---|---|---|
| JKT PM2.5 > 103.8 (P95) | 3.8 % | **0.112** / 0.000 / 0.009 / 0.010 | **0.20** / 0.00 / 0.01 / 0.01 |
| JKT PM2.5 > 55.5 (ISPU "unhealthy", hourly proxy) | 35 % | 0.511 / **0.560** / 0.537 / 0.538 | 0.68 / 0.75 / 0.74 / 0.75 |
| JKT Tw > 26.3 (P95) | 1.2 % | **0.131** / 0.000 / 0.010 / 0.015 | **0.23** / 0.00 / 0.01 / 0.02 |
| KRW PM2.5 > 95.2 (P95)* | 33 % | 0.553 / **0.592** / 0.584 / 0.588 | 0.71 / 0.77 / 0.76 / 0.76 |
| KRW PM2.5 > 55.5 | 60 % | 0.784 / **0.828** / 0.820 / 0.821 | 0.88 / 0.92 / 0.92 / 0.92 |
| KRW Tw > 26.3 (P95) | 1.2 % | **0.150** / 0.010 / 0.035 / 0.042 | **0.26** / 0.01 / 0.04 / 0.05 |

\* The Karawang PM2.5 "P95" is exceeded 33 % of the time in the test period. This is because CAMS PM2.5 at Karawang roughly doubled after a CAMS model upgrade on 12 Nov 2024 (§ LIMITATIONS 2), so in the test period this threshold no longer marks an extreme.

**Interpretation**
- For *rare* upper-tail events (base rate 1–4 %), the ML regressors almost never predict an exceedance. Persistence detects about 20–26 % of them.
- Continuous error minimisation (MAE/RMSE) therefore **does not produce a useful early-warning system** for extremes. That would need a dedicated classifier, quantile loss or event-weighted training.
- Continuous wet-bulb prediction alone does not establish heatwave detection. In addition, Tw never exceeded 27.9 °C in this data, well below physiological danger limits. This study observes *upper-tail* humid heat, not dangerous heat.

## 7. SHAP feature importance (F4 models, 2,000 test rows)
| Site, target | Top-5 features in M4 (mean \|SHAP\|) | Physics-feature share of total \|SHAP\| |
|---|---|---|
| JKT PM2.5 | pm2_5_lag0, nitrogen_dioxide_lag0, doy_sin, **stull_tw_mean72**, shortwave_radiation_lag1 | 12 % |
| JKT Tw | **stull_tw**, wet_bulb_lag0, doy_sin, shortwave_radiation_lag1, hour_cos | 22 % |
| KRW PM2.5 | pm2_5_lag0, pm2_5_lag24, doy_sin, pm2_5_lag48, shortwave_radiation_lag1 | 7 % |
| KRW Tw | wet_bulb_lag0, **stull_tw**, doy_sin, hour_cos, soil_moisture_lag24 | 20 % |

- The current PM2.5 level, season (doy_sin), time of day and solar radiation dominate.
- The physics features get 7–22 % of attributions. For Tw, most of that goes to `stull_tw`, which is almost the same quantity as `wet_bulb_lag0` (they agree to within 0.05 °C). XGBoost splits credit between near-duplicate features, so a high SHAP rank here does **not** mean the features add information, and SHAP shows association inside the model, **not causation**.

## 8. Jakarta vs Karawang (descriptive only)
- **PM2.5.** Over the whole period, Karawang's mean CAMS PM2.5 is 1.38× Jakarta's. But this ratio was **0.99 in 2024** and **1.60 in 2025–26**. The change happens abruptly on 12 Nov 2024, the date of the CAMS model upgrade. The "Karawang is 38 % more polluted" statement therefore cannot be presented as a real-world finding without this caveat.
- **Wet-bulb.** The two sites differ by at most a few tenths of a °C, month by month. Karawang has slightly lower Tw in the dry season (Jul–Sep).
- Two ~45 km gridded reanalysis points cannot establish an urban heat island (§ LIMITATIONS 4).
- **Forecast difficulty.** Karawang PM2.5 is harder to forecast in absolute terms (MAE 20.3 vs 14.3) but easier relative to its variability (R² 0.63 vs 0.46).

## Recommended figures (in `outputs/figures/`)
1. `fig1_error_comparison.png`: main result, all models × targets × sites.
2. `fig3_seasonal.png`: rainy vs dry.
3. `fig4_fold_mae.png`: shows the F4 wet-bulb failure honestly.
4. `fig_event_pm25_KRW.png`: the highest PM2.5 episode, showing peak under-prediction.
5. `shap_beeswarm_M4_KRW_pm25.png` and `shap_beeswarm_M4_JKT_wb.png`.
6. `fig2_jakarta_vs_karawang.png`: descriptive comparison. The caption must mention the CAMS upgrade.
