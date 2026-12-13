# Extreme-event and physical-consistency experiment (lead-approved 2026-12-13)

Research question: does physics-guided ML give more reliable and more physically consistent PM2.5 forecasts during extreme events, even when average accuracy is similar?

Status: **EXPLORATORY.** The 2025–26 test period was already inspected in V1. Hold-out sites (Cilegon, Bogor) are not used here; they stay reserved for confirmation in `V2_PLAN.md` C1. V1 stays frozen. All code goes in `v2/src/`, outputs in `v2/outputs/extreme/`.

## Data
- V1 root CSVs plus Agent B's `v2/data/raw/` (see `v2/data/PROVENANCE.md`). Sites: JKT and KRW (weather + AQ point each).
- Use B's files for new variables: dew point, 100 m wind, soil temperature, pressure-level temperature, SO2/O3/NH3/AOD/dust, upwind ring PM2.5.
- If a variable is unavailable or > 30 % missing in training, drop it and log the drop.
- Hourly reindex, trailing-only features, no target fill. These are V1 rules and are unchanged.

## Horizons and splits
- Target: PM2.5 at t+h, with **h = 12 (primary)** and h = 24 (secondary).
- Folds: V1 F1–F4 test origins.
- Train only on origins whose label time (origin + h) ≤ test_start − 48 h.
- Every compared model is scored on identical evaluation rows.

## Feature sets
| Set | Contents |
|---|---|
| CONV (conventional) | V1 common features plus the new raw variables: dew point, wind at 100 m, wind u/v components at 10 m and 100 m, soil temperature and moisture, surface pressure, radiation, cloud, BLH, raw pressure-level T, SO2, O3, NH3, AOD, dust, CO, NO2, PM10. Lags 0/1/3/6/12/24 h and trailing 24-h means, as in V1. Upwind-ring PM2.5 at lag 0 for each of the 4 ring points. |
| PHYS (added for B and C) | See the table below. |

| Mechanism | PHYS feature (all computed at time ≤ origin) | Type |
|---|---|---|
| Wet scavenging | rain intensity now; maximum intensity over 3 h and 6 h; accumulation over 3, 6, 12 and 24 h; current rain-spell duration (consecutive hours with P ≥ 0.1 mm); hours since P ≥ 0.5 mm (capped at 168); washout fraction remaining exp(−ΣΛ·3600) over 6 h and 24 h, with Λ = 8.4e-5·P^0.79 s⁻¹ | parametrisation and proxies |
| Dispersion / transport | ventilation coefficient VC = BLH × U10, and its 6-h mean; stagnant hours in the last 24 h (U10 < 3.2 m/s); **advection tendency** ADV = −(U·∇C) estimated as (C_upwind − C_local)·U_along / Δx, where C_upwind is ring PM2.5 interpolated in the direction the wind comes from, U_along is the wind component towards the site, and Δx is the ring distance in m (result in µg m⁻³ h⁻¹) | proxy of an advection term |
| Stability | lapse proxy ΔT = T925 − T1000 (or T850 − T2m if 925/1000 are missing; record which); inversion flag ΔT > 0; surface–air difference T_soil(0–7 cm) − T2m; BLH tendency BLH(t) − BLH(t−3); shortwave radiation over the last 3 h | proxies |
| Humidity / chemistry | hygroscopic growth factor GF = (1 + κ·RH/(100 − RH))^(1/3) with κ = 0.3 and RH clipped to ≤ 98; dew-point depression; PM2.5/CO ratio (secondary-aerosol proxy); NO2 + O3 (oxidant, Ox) | empirical |

## Models (each fold × site × horizon)
| ID | Model | Features |
|---|---|---|
| P | Persistence, ŷ = PM(t) | — |
| MLR | Ordinary least squares on standardised features; training-median imputation plus missing-value indicators | CONV |
| RF | Random Forest with V1 hyperparameters | CONV |
| XA | XGBoost, conventional | CONV |
| XB | XGBoost, physics-augmented | CONV + PHYS |
| XC | XGBoost, physics-constrained: same as XB plus **monotone constraints on mechanism terms only** | CONV + PHYS |

XC constraints apply only to these features. Every other feature, including raw rain, wind and temperature, is unconstrained (0).
- washout fraction remaining (6 h, 24 h): **+1**. Less removal means more PM2.
- VC and VC 6-h mean: **−1**. More dilution, with emissions and upwind air held fixed.
- ADV: **+1**. Polluted inflow.
- ΔT lapse proxy and inversion flag: **+1**. More stable air traps more PM.
- PM2.5 lag 0: **+1**. Mass-balance persistence.

These signs come from conditional mass-balance reasoning with all other terms held constant. They are not unconditional laws (see literature exceptions).

**Training objectives.** Two variants are applied identically to RF, XA, XB and XC:
1. `std`: squared error.
2. `wext`: sample weight w = 1 + 4·1[y_train > P90(y_train)], using training rows only.

XGBoost hyperparameters for XA/XB/XC are V1 M3's (600 trees, lr 0.03, depth 6, subsample 0.8, colsample 0.8, mcw 5, seed 42). RF uses V1 M2's.

## Extreme definitions (training data of each fold only)
- **Surge:** Δ_h = PM(t+h) − PM(t). An event is Δ_h > P90 of the positive Δ_h values in the training labels (h = 12 primary, h = 24 analogous). A predicted surge is (ŷ − PM(t)) > the same threshold.
- **High concentration:** y > P90(y_train). A predicted event is ŷ > the threshold.

## Metrics on identical evaluation rows
- Overall: MAE, RMSE, R².
- On true-event rows (separately for surge and for high): MAE, RMSE, bias.
- Detection: POD (recall), miss % = 1 − POD, precision, F1, FAR = FP/(TP+FP), plus counts.
- Uncertainty: 95 % CIs from a block bootstrap (168 h blocks, 1,000 reps, seed 42), including the paired difference XB − XA and XC − XA.

## Physical-consistency perturbation tests (conditional "what-if" tests, NOT forecast evaluation)
- **Eligible rows:** test origins on a systematic grid spaced 49 h apart. This gives non-overlapping perturbation windows and rotates through the hours of the day. No other selection is made.
- **Perturbation procedure:** change the RAW hourly series in a window ending at the origin, rebuild ALL features with the same feature builder (so dependent features stay consistent), predict, and compare with the unperturbed prediction.
- **Tolerance:** ε = max(1 µg/m³, 2 % of the base prediction).
- **Realism:** perturbed values must stay ≤ P99 of the training distribution for that variable (rain, wind) or ≤ P95 for that hour of day (BLH). Rows that would exceed this are ineligible and counted.

| Test | Perturbation | Eligibility (keeps the scenario plausible and limits confounders) | Expected response |
|---|---|---|---|
| A wet: A1 | Add rain 2 mm/h at t−2..t (3 h) | dry for the previous 24 h; RH ≥ 80 % and cloud ≥ 60 % at origin | ŷ_pert ≤ ŷ_base + ε |
| A wet: A2 | Add rain 5 mm/h at t−2..t | same as A1 | ŷ_pert ≤ ŷ_base + ε |
| B dispersion: B1 | Wind speed ×1.5 at 10 m and 100 m, gusts ×1.5, for t−5..t; direction unchanged | upwind ring PM2.5 ≤ local PM2.5, so stronger wind cannot import dirtier air | ŷ_pert ≤ ŷ_base + ε |
| C stability: C1 | BLH ×1.5 for t−5..t | BLH not missing; perturbed value ≤ hour-of-day P95 | ŷ_pert ≤ ŷ_base + ε |
| C stability: C2 | Strengthen the inversion: upper-level T (925 or 850 hPa) +1 K for t−5..t | upper-level T available | ŷ_pert ≥ ŷ_base − ε |

**Exception flags** are recorded in the log, not used to excuse a violation:
- upwind PM > local PM
- RH ≥ 95 %, where hygroscopic growth may raise PM2.5
- rain < 1 mm/h, where below-cloud washout of fine particles is inefficient
- origin in the biomass-burning season (Aug–Oct)
- a CAMS pre-upgrade row

**Reported per model × test × site × horizon:**
- n eligible and n excluded
- n violations
- violation % with a Wilson 95 % CI
- median and maximum violation magnitude in µg/m³

**Labelling of constrained results:**
- If a perturbation changes ONLY monotone-constrained features, XC's 0 % rate is **"zero by construction"** and is not evidence of skill.
- Where unconstrained raw features change too (raw rain lags, raw wind, BLH lags), XC can still violate.

**Inconsistency log** (`v2/outputs/extreme/inconsistency_log.csv`) records: model, test, site, horizon, fold, origin_time, the relevant variables before and after the perturbation, expected response, base prediction, perturbed prediction, Δ, violation flag, exception flags.

**Case set of 33:** 33 eligible rows per site for test A1, taken by systematic sampling (every k-th eligible row, k = floor(n/33)) for the narrative. All eligible rows are still evaluated and reported.

**Response curves:** mean ± IQR of (ŷ_pert − ŷ_base) over eligible rows, for each model.
- rain added at t−2..t: 0, 0.5, 1, 2, 5, 10 mm/h, truncated at P99
- wind ×: 0.5, 0.75, 1, 1.25, 1.5, 2
- BLH ×: 0.5, 0.75, 1, 1.25, 1.5, 2
- inversion ΔT: −2, −1, 0, +1, +2 K

## Required outputs (`v2/outputs/extreme/`)
- `metrics_overall.csv`, `metrics_extreme.csv`, `detection.csv`, `paired_bootstrap.csv`, `consistency_summary.csv`, `inconsistency_log.csv`, `case33.csv`
- Figures:
  - predicted vs reference PM2.5 for the 3 largest true surges per site at h = 12, objectively chosen and ≥ 72 h apart
  - missed-event vs false-alarm bars
  - response curves for the 3 mechanisms
- `SUMMARY.md` with numbers only. The lead writes the interpretation.

## Amendments after V1 audit (lead, before any extreme-experiment result exists)
1. **XGBoost training budget, applied identically to XA, XB and XC.**
   - Fixed hyperparameters: max_depth 4, lr 0.05, subsample 0.8, colsample_bytree 0.8, min_child_weight 5, reg_lambda 1, seed 42, tree_method hist.
   - Tree count by early stopping (patience 50, max 1500) on an **inner-validation window**: the last 90 days of training label times.
   - The inner-train set ends 48 h (label time) before the inner-validation window starts.
   - The model is then refit on the full training set with the chosen tree count.
   - The `wext` variant applies the same weights in inner-train/validation and in the refit.
   - RF keeps V1's M2 hyperparameters.
   - No test data is used in any choice. The chosen tree counts are logged.
2. **Calendar features describe the TARGET time** (t+h): hour, day of week, weekend and holiday. They are known in advance, so this is legitimate. This fixes the V1 origin-date bug.
3. **BLH gap:** add an indicator `blh_missing`. No imputation; trees handle NaN.
4. **Feature cleanup:** the V1 Stull/VPD near-duplicates are NOT in PHYS. Stability and humidity physics uses only the features listed above.
5. **Washout fraction:** Λ = 8.4e-5·P^0.79 is relabelled a **lumped empirical removal rate**. It is not size-resolved below-cloud washout (Wang 2014 gives ~200× smaller values for 0.4 µm).
6. **Regime flag:** `cams_cycle` (0 before 2024-11-12 12:00, 1 from then to before 2026-05-12 12:00, 2 after), given to ALL ML models (CONV too).
7. **Consistency-test amendments** (from the literature addendum, before any results existed):
   - **Primary wet test is A2 (5 mm/h).** A1 (2 mm/h) is secondary, because light rain can legitimately raise PM2.5 (Liu 2020; Chen 2025; Talukdar & Venkat Ratnam 2025, title only).
   - **Additional exception flags:**
     - `sea_breeze`: daytime 09–18 h with onshore wind, i.e. 10 m wind direction 315–45° (northerly, from the Java Sea), at either site.
     - `high_gust`: gusts > the training P90, which allows resuspension.
   - **Constraint verdicts** (see `LITERATURE_REVIEW.md`):
     - justified: PM lag0, VC
     - justified in sign but weak: ADV
     - weakly justified: washout fraction, inversion
   - XB is exactly "XC without constraints". The XB-vs-XC comparison is therefore the constraint ablation.
8. **Wet-test eligibility relaxed** (smoke test showed 1–3 eligible rows; decided before any model existed):
   - Eligible if precipitation < 0.1 mm in every hour t−5..t (rain is added only to dry hours), RH ≥ 70 % and cloud cover ≥ 50 % at the origin.
   - The rain-intensity realism cap is the P99 of WET hours (P ≥ 0.1 mm) in that fold's training data, not of all hours.
   - B1 and C1 caps are unchanged.
   - **Scientific justification for amendment 8:**
     - (i) Adding rain to hours that already have rain mixes the perturbation with existing removal. Requiring t−5..t to be dry isolates the added-rain effect.
     - (ii) A 24-h dry history plus RH ≥ 80 % and cloud ≥ 60 % rarely co-occur in ERA5 at these grid points (smoke test: 1–3 of 350 grid origins). Tests with n < 10 give uninformative Wilson intervals.
     - (iii) RH ≥ 70 % and cloud ≥ 50 % still restrict the test to moist, cloudy states in which convective rain is physically plausible, which avoids out-of-distribution "rain in clear dry air".
     - (iv) The intensity cap must come from the distribution of rain intensity when it rains (wet-hour P99). The all-hours P99 is dominated by dry hours.
     - The rule is identical for every model (MLR, RF, XA, XB, XC) and both objectives. It was fixed before any model prediction existed, and the strict original rule is also reported as a sensitivity row (A1_strict / A2_strict) so earlier settings are preserved.
