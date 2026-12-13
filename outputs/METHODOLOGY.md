# Methodology

## 1. Study sites and data
| Site | Role | Weather grid point | Air-quality grid point |
|---|---|---|---|
| Jakarta (JKT) | coastal metropolitan centre | 6.15° S, 106.84° E, 10 m | 6.20° S, 106.80° E |
| Karawang (KRW) | inland industrial corridor | 6.29° S, 107.25° E, 15 m | 6.30° S, 107.30° E |

- Period: 2023-12-12 00:00 to 2026-12-12 23:00 local time (WIB, UTC+7), hourly, 26,328 hours per site. There are no gaps or duplicate timestamps.
- Weather: Open-Meteo Historical Weather API (ERA5-based reanalysis). We re-downloaded the data from the API and it matched the CSVs exactly (`docs/DATA_AUDIT.md`).
- PM2.5 and co-pollutants: Open-Meteo Air Quality API, i.e. the **CAMS global atmospheric-composition model** (~0.4° ≈ 45 km grid). PM2.5 values are **modelled concentrations, not sensor measurements**. Throughout this work they are called "reference" values.
- Only boundary-layer height (BLH) has missing values: 2024-01-01 07:00 to 2024-07-01 06:00 at both sites, a gap in the upstream source. It was not imputed. The tree models handle missing values natively.
- The original CSVs are read-only. Their SHA-256 hashes are logged on every run (`outputs/run_log.txt`).

## 2. Prediction task
- Forecast origin *t* (every hour). Target = value at exactly *t* + 24 h.
  - Target 1: PM2.5 concentration (µg/m³).
  - Target 2: wet-bulb temperature T_w (°C), Open-Meteo `wet_bulb_temperature_2m`.
- Models only see information available at time ≤ *t*. No future weather is used, so this is a true 24-hour-ahead forecast. In particular, there is no "perfect forecast" of tomorrow's weather.
- The timeline is reindexed to a complete hourly index before any lag is calculated. Targets are created with a −24 h shift on that index and are never interpolated or filled.

## 3. Features
**Common features**: the same set is given to M2, M3 and M4.
- Raw weather lags (0, 1, 3, 6, 12, 24 h) of these variables:
  - temperature, relative humidity, precipitation, surface pressure, cloud cover
  - wind speed (m/s), wind-direction sin/cos, gusts
  - shortwave radiation, BLH, topsoil moisture
- Trailing 24-hour statistics:
  - means of temperature, relative humidity, wind and BLH
  - sums of precipitation and radiation
- PM2.5 lags (0, 1, 2, 3, 6, 12, 24, 48, 72 h), plus its trailing 24-hour mean, maximum and standard deviation.
- PM10, CO and NO₂ at the current hour and as trailing 24-hour means.
- Wet-bulb lags (0, 1, 2, 3, 6, 12, 24, 48 h).
- Calendar features: hour of day and day of year (as sin/cos), day of week, weekend flag, Indonesian public-holiday flag.

Every window is trailing only. There is no centred rolling window, no backward fill and no interpolation.

**Physics features**: given to M4 only, so M4 is the only model that differs. Each is calculated from information at time ≤ *t*.
| Feature group | Equation | Status / source |
|---|---|---|
| Wet-bulb temperature | Stull (2011): T_w = T·atan(0.151977·(RH+8.313659)^½) + atan(T+RH) − atan(RH−1.676331) + 0.00391838·RH^1.5·atan(0.023101·RH) − 4.686035 | Empirical fit. Valid for RH 5–99 % and T −20 to 50 °C at sea-level pressure; RH is clipped to [5, 99]. Coefficients confirmed in Brimicombe et al. (2023). Features: T_w, 24-h maximum, 72-h mean, wet-bulb depression T − T_w |
| Vapour pressure deficit | e_s = 0.6108·exp(17.27T/(T+237.3)) kPa; VPD = e_s·(1 − RH/100) | FAO-56 Tetens (Allen et al., 1998). Features: VPD and its 24-h mean |
| Wind stagnation / ventilation | Ventilation coefficient VC = BLH × U₁₀ (m²/s); log₁₀VC; stagnant hour if U₁₀ < 3.2 m/s; number of stagnant hours in the past 24 h; 24-h mean VC | **Empirical proxy.** The 3.2 m/s threshold comes from daily stagnation definitions (Wang & Angell, 1999; Horton et al., 2012) and is applied hourly here |
| Rain scavenging | First-order wet removal dC/dt = −ΛC, with Λ = A·P^B, A = 8.4×10⁻⁵ s⁻¹, B = 0.79 (P in mm/h). Features: fraction of particles remaining after the past 6 h and 24 h, exp(−ΣΛ·3600 s); hours since precipitation ≥ 0.5 mm | **Empirical parametrisation** (UK Met Office NAME model, large-scale rain). It ignores particle size and the difference between convective and stratiform rain |

The Open-Meteo wet-bulb and VPD columns equal the Stull and Tetens formulas to within 0.05 °C and 0.01 kPa. As a result, the current-hour T_w and VPD physics features contain little information that is new to a tree model (§ LIMITATIONS).

## 4. Models
| ID | Model | Inputs |
|---|---|---|
| M1 | Persistence: ŷ(t+24) = value(t), the same hour yesterday | — |
| M2 | Random Forest: 300 trees, min_samples_leaf 5, max_features 0.33, max_samples 0.7 | common |
| M3 | XGBoost: 600 trees, learning rate 0.03, depth 6, subsample 0.8, colsample 0.8, min_child_weight 5, λ 1, hist | common |
| M4 | Physics-informed XGBoost with **identical hyperparameters** to M3 | common + physics |

- Hyperparameters were fixed before the experiment. No tuning was done on any validation or test data.
- Random seed 42 throughout.
- A separate model is trained for each site × target × fold.

## 5. Validation: rolling origin, expanding window, 48 h embargo
| Fold | Test forecast origins |
|---|---|
| F1 | 2025-01-01 → 2025-06-30 |
| F2 | 2025-07-01 → 2025-12-31 |
| F3 | 2026-01-01 → 2026-06-30 |
| F4 | 2026-07-01 → 2026-12-11 23:00 (last origin with a valid target) |

- Training uses all origins whose **label time** (origin + 24 h) is ≤ test start − 48 h. This gives a 48-hour embargo between the last training label and the first evaluated forecast origin.
- Each fold trains on all data before that fold, so the training set grows from about 12 to about 30 months.
- Within each site × target × fold, all four models are scored on the **same** rows: the target exists and the persistence value exists. A code assertion enforces this.
- Seasons are assigned by target month: rainy = Nov–Apr, dry = May–Oct.

## 6. Evaluation
- Accuracy metrics: MAE, RMSE and R² for each model × site × target. They are reported pooled over folds, per fold, and per season.
- M4 vs M3 relative improvement = (MAE_M3 − MAE_M4)/MAE_M3.
- Uncertainty: a moving-block bootstrap (blocks of 168 h, 1,000 resamples) gives a 95 % CI for the MAE difference.
- Worst cases: the three largest M4 errors for each site × target, at least 24 h apart.
- Extreme-event detection:
  - Thresholds are fixed from the pre-test period only (target times up to 2024-12-31): PM2.5 > 55.5 µg/m³ (the ISPU/US-EPA "unhealthy" breakpoint), the site 95th percentile of PM2.5, and the site 95th percentile of T_w.
  - Scores: POD, FAR, CSI and F1.
  - The 55.5 µg/m³ breakpoint is defined for 24-h means; applying it to hourly values is a proxy.
- Event plots show a 7-day window centred on the **maximum** reference value in the test period. This rule is objective and leaves no room for choosing favourable examples.
- SHAP: TreeExplainer on the F4 M3 and M4 models, 2,000 test rows sampled with seed 42.

## 7. Safeguards and automated tests (`tests/`)
- **Target alignment:** y(t) = raw(t + 24 h), and the last 24 origins have no target.
- **Future perturbation:** all raw inputs after a cutoff τ are changed. Every common and physics feature at origins ≤ τ must stay unchanged, which proves that no feature uses future data. This includes the guard against circular use of the wet-bulb target.
- **Embargo:** the 48-hour embargo holds and training and test origins never overlap.
- **Persistence:** M1 equals the value at the forecast origin.
- **No interpolation:** evaluated targets equal the raw values.
- **Physics units:** Stull T_w(20 °C, 50 %) = 13.7 °C; VPD = 0 at RH 100 %; the scavenging fraction is 1 when there is no rain.
- **Feature lists:** the common and physics lists do not overlap, and no target column is used as a feature.
- **Evaluation recompute:** metrics recomputed from `predictions.csv` match the reported tables.

## 8. Software
Python 3.13, pandas 3.1, NumPy, scikit-learn 1.10, XGBoost 3.4, SHAP 0.54 and Matplotlib, run on CPU. The whole pipeline runs with one command: `bash run.sh`.
