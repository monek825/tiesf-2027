# Experiment Plan (approved by lead, 2026-12-13)

Title: Physics-Guided Machine Learning for Early Prediction of Urban Heatwaves and PM2.5 Air Pollution.
Source of decisions: `docs/whatsapp_export/_chat.txt` (latest message wins: 13/12/26 16:09–16:16, team coordinator; chat export kept private, not in repo).

## Data (read-only originals in project root; never modify)
| Location | Role | Weather CSV | Air-quality CSV |
|---|---|---|---|
| Jakarta (JKT) | coastal metro centre | open-meteo-6.15S106.84E10m.csv | open-meteo-6.20S106.80E10m.csv |
| Karawang (KRW) | inland industrial corridor | open-meteo-6.29S107.25E15m.csv | open-meteo-6.30S107.30E15m.csv |

- Each CSV: 3 metadata lines (header+values+blank) then hourly table. `pd.read_csv(f, skiprows=3)`.
- Times are local WIB (UTC+7), naive, 2023-12-12 00:00 → 2026-12-12 23:00, 26,328 rows, no gaps/dups.
- Only NaNs: `boundary_layer_height (m)` 4,368 rows in each weather file. Do NOT impute; XGBoost/RF handle NaN natively (sklearn 1.10).
- PM2.5 = Open-Meteo Air Quality API (CAMS global model, ~0.4° grid) → **modelled**, call it "reference", never "observed/sensor".
- Weather = Open-Meteo gridded model/reanalysis → "reference".

## Pipeline
1. Merge weather+AQ per location on time, `reindex` to complete hourly `pd.date_range` BEFORE any shift/rolling.
2. Convert wind km/h → m/s (÷3.6).
3. Forecast origin t; targets at exactly t+24h via `shift(-24)` on the hourly index:
   - `y_pm25` = pm2_5(t+24) ; `y_wb` = wet_bulb_temperature_2m (Open-Meteo column)(t+24).
   - Targets never interpolated/filled. Rows with NaN target dropped from train/eval.
4. All features use only data at times ≤ t: `shift(k≥0)`, trailing `rolling(window, min_periods=window)` (never `center=True`), no bfill, no ffill across gaps.

### Common features (M2, M3, M4 identical)
- Raw met: temperature_2m, relative_humidity_2m, precipitation, surface_pressure, cloud_cover, wind_speed_10m (m/s), wind_dir sin & cos, wind_gusts_10m (m/s), shortwave_radiation, boundary_layer_height, soil_moisture_0_to_7cm. Lags 0,1,3,6,12,24 h.
- Trailing 24h: mean of T, RH, wind speed, BLH; sum of precipitation and shortwave_radiation.
- Pollutant history: pm2_5 lags 0,1,2,3,6,12,24,48,72; pm2_5 trailing-24h mean/max/std; pm10, carbon_monoxide, nitrogen_dioxide lag 0 and trailing-24h mean.
- Wet-bulb history (Open-Meteo column): lags 0,1,2,3,6,12,24,48 only (no rolling stats — those are physics features).
- Time: hour sin/cos (of origin), day-of-year sin/cos, day-of-week, weekend flag, Indonesian public-holiday flag (`holidays.Indonesia`).
- EXCLUDED from common (derived/physics-like): apparent_temperature, vapour_pressure_deficit column, et0, soil temp, direct/diffuse radiation, sunshine, uv_index, ozone, so2.

### M4-only physics features (computed in `physics.py`, at time ≤ t)
1. Wet-bulb, Stull (2011) empirical fit from T (°C), RH (%): `Tw = T·atan(0.151977·(RH+8.313659)^0.5) + atan(T+RH) − atan(RH−1.676331) + 0.00391838·RH^1.5·atan(0.023101·RH) − 4.686035`. Valid RH 5–99 %, T −20–50 °C, sea-level pressure. Features: Tw(t), Tw trailing-24h max, Tw trailing-72h mean, wet-bulb depression T−Tw.
2. VPD, FAO-56 Tetens: `es = 0.6108·exp(17.27T/(T+237.3))` kPa; `VPD = es·(1−RH/100)`. Features: VPD(t), VPD trailing-24h mean.
3. Stagnation/ventilation (EMPIRICAL PROXY): ventilation coefficient `VC = BLH(m) × U10(m/s)` (m²/s); log10(VC); stagnant-hour flag `U10 < 3.2 m/s` (threshold from daily stagnation definitions, applied hourly = proxy); count of stagnant hours in trailing 24h; VC trailing-24h mean.
4. Rain scavenging (EMPIRICAL PARAMETRISATION of first-order removal dC/dt = −ΛC): `Λ = A·P^B` (P mm/h), default A = 8.4e-5 s⁻¹, B = 0.79 (UK Met Office NAME large-scale rain; to be confirmed by literature agent). Features: remaining fraction `exp(−Σ Λ(P_i)·3600)` over trailing 6 h and 24 h; hours since last precipitation ≥ 0.5 mm (capped 168).
Physics features are for BOTH targets.

## Models
- M1 persistence: ŷ(t+24) = value(t).
- M2 RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, max_samples=0.7, n_jobs=-1, random_state=42).
- M3 XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist", random_state=42, n_jobs=-1) on common features.
- M4 identical XGB hyperparameters on common + physics features.
- No hyperparameter tuning anywhere (fixed a priori). Separate models per location × target.

## Validation: rolling origin, expanding window
| Fold | Test forecast origins (inclusive) |
|---|---|
| F1 | 2025-01-01 00:00 → 2025-06-30 23:00 |
| F2 | 2025-07-01 00:00 → 2025-12-31 23:00 |
| F3 | 2026-01-01 00:00 → 2026-06-30 23:00 |
| F4 | 2026-07-01 00:00 → last origin with a valid target |
- Train = origins whose label time (origin+24h) ≤ test_start − 48h (timestamp-based 48 h embargo). Expanding from 2023-12-12 (+warm-up NaNs allowed).
- Eval set per fold/location/target identical for M1–M4: target non-null and persistence non-null.
- Season by target timestamp month: rainy = Nov–Apr, dry = May–Oct.

## Evaluation
MAE, RMSE, R² by model × location × target (pooled over folds), by fold, by season. Relative improvement M4 vs M3 = (MAE_M3 − MAE_M4)/MAE_M3. Moving-block bootstrap (block 168 h, 1000 reps, seed 42) 95% CI of MAE_M3 − MAE_M4. Three largest |errors| of M4 per location × target (with origin and target timestamps, all models' predictions).
Extreme events (thresholds from pre-test period 2023-12-12 → 2024-12-31 only): PM2.5 > 55.5 µg/m³ (ISPU/EPA "unhealthy" breakpoint, defined for 24-h mean → applied hourly as a proxy) and > location P95; Tw > location P95. Report POD, FAR, CSI per model. Continuous Tw prediction ≠ heatwave detection.
Event plots: per location, 7-day window centred on the maximum reference value in the test period (objective, no cherry-picking).
SHAP: TreeExplainer on M4 (and M3 for comparison) of fold F4, 2,000 test rows sampled with seed 42; beeswarm + bar per location × target.

## Claims policy
No UHI claim from two gridded points. SHAP ≠ causality. PM2.5 is CAMS-modelled. Report negative results honestly.
