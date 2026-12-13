# FINAL HANDOFF: TIESF 2027
**Physics-Guided Machine Learning for Early Prediction of Urban Heatwaves and PM2.5 Air Pollution**

Every number here has been independently verified:
- V1: recomputed by the lead.
- V2: recomputed by the lead.
- V3: 19/19 checks passed with zero discrepancy (`v3/outputs/VERIFY_NUMBERS.md`).

Code audit: no leakage, embargo held, identical evaluation rows, thresholds set from training data only (`v3/AUDIT_CODE.md`, `SCIENTIFIC_AUDIT.md`).

Full tables:
- `v3/outputs/FINAL_TABLE.md`, the main one
- `outputs/RESULTS.md` (V1)
- `v2/outputs/extreme/CONSOLIDATED.md` (V2)

## 1. Status of the three research objectives
| Objective | Status | Where |
|---|---|---|
| Forecasting 12 h and 24 h ahead | ✅ PM2.5: 12 h + 24 h. Tw: 24 h (V1) and 12 h + 24 h (V3) | V1, V2, V3 |
| Extreme events: top-10 % PM2.5 surges, Tw surges, compound hazards | ✅ All three. Compound events at 12 h are effectively absent (n = 1 per site) | V2, V3 |
| Physical inconsistency, conventional vs physics-guided | ✅ PM2.5 what-if tests (rain, wind, BLH, inversion). Tw thermodynamic laws | V2, V3 |

**What the teammate added (V3, `v3/`):**
- Tw forecasting with a hard physics structure. T and the dew-point depression are forecast, then Stull's formula gives Tw, constrained to Td ≤ Tw ≤ T.
- A hard-constrained PM2.5 model (XH).
- Compound hazard evaluation.
- Fixed-level hazard thresholds.
- The separation of "rain rises" seen in real data from what-if violations.

**Not done (optional):**
- Confirmatory hold-out sites (Cilegon/Bogor).
- Ground-sensor validation (US Embassy data downloaded).
- An ablation separating XH's constraints from its removed features.

**Status of all extra results: EXPLORATORY.** The 2025–26 test period had already been inspected in V1.

## 2. Verified headline numbers
PM2.5 is CAMS-modelled (µg/m³). Tw is wet-bulb temperature (°C). Values are given as JKT | KRW.
- CONV = conventional XGBoost (XA).
- PGML variants:
  - XB = physics features
  - XC = monotone constraints on mechanism terms
  - XH = hard constraints on all perturbable inputs
- std = standard loss; wext = extreme-weighted loss.
- `*` = 95 % paired block-bootstrap CI excludes 0.
- **(bc) = zero by construction. That is not evidence of skill.**

### Average accuracy (std loss)
| | 12 h CONV | 12 h best PGML | 24 h CONV | 24 h best PGML |
|---|---|---|---|---|
| PM2.5 MAE | 13.8 \| 20.0 | 13.7* (XC) \| 19.7* (XC) | 14.3 \| 20.1 | 14.3 \| 20.0 |
| Tw MAE | 0.46 \| 0.47 | PGML-hard 0.49* \| 0.51* (worse) | 0.49 \| 0.50 | 0.51* \| 0.53* (worse) |

V1 (24 h, the original 4-model study): Random Forest was best. Physics-feature XGBoost changed MAE by −0.7 % to +1.2 %.

### PM2.5 extreme surges (rise > training P90; std loss)
| | CONV (XA) | XB | XC | XH | RF |
|---|---|---|---|---|---|
| 12 h surge MAE | 37.9 \| 34.9 | 37.4* \| 36.7* | 37.5 \| 36.1* | 37.3 \| 36.1* | 37.0 \| 33.6 |
| 12 h surges missed % | 98.9 \| 46.5 | 98.7 \| 50.4* | 99.2 \| 48.4* | 96.6* \| 50.4* | 99.0 \| 42.9 |
| 24 h surge MAE | 42.0 \| 48.9 | 42.1 \| 48.2 | 41.9 \| 47.4* | 42.2 \| 48.8 | 41.3 \| 48.2 |
| 24 h surges missed % | 100 \| 89.7 | 100 \| 89.8 | 99.9 \| 88.9 | 99.9 \| 91.5* | 100 \| 89.5 |

- Surge false-alarm ratio is 61–78 % at JKT and 34–49 % at KRW for all models, with no systematic PGML change.
- With extreme-weighted training, 12-h JKT surges missed fall from about 99 % to 82–84 % for every XGBoost, and surge MAE falls by about 10 µg/m³. That is a far larger effect than any physics variant produces.

### Wet-bulb (Tw) surges (std loss), CONV vs PGML-hard
| | 12 h CONV | 12 h PGML | 24 h CONV | 24 h PGML |
|---|---|---|---|---|
| Surge MAE °C | 0.73 \| 0.71 | 0.72 \| 0.76 | 0.98 \| 0.97 | 0.91* \| 0.86* |
| Surges missed % | 75.9 \| 74.0 | 75.4 \| 73.1 | 86.2 \| 85.9 | 80.5* \| 77.7* |
| False alarms (FAR) | 103 (53 %) \| 144 (51 %) | 158 (63 %) \| 270 (65 %) | 130 (55 %) \| 99 (50 %) | 281 (65 %) \| 249 (62 %) |

At 24 h PGML catches more Tw surges but raises about 2× more false alarms. The net critical success index rises only slightly (≈ 0.12 → 0.14 at JKT and 0.12 → 0.16 at KRW; lead calculation from the table counts).

### Compound hazards (PM2.5 surge AND Tw surge at the same time)
- **24 h:** n = 90 at JKT and 111 at KRW. Both systems miss 94.6–100 %, with no significant difference.
- **12 h:** n = 1 per site, which is uninformative.

### Physical inconsistency (% of controlled tests violating expected physics)
- **PM2.5**, pooled over tests A2 (rain +5 mm/h), B1 (wind ×1.5), C1 (BLH ×1.5) and C2 (inversion +1 K):
  - CONV: 2.1 \| 0.5 % (12 h) and 5.1 \| 1.2 % (24 h)
  - XB: 3.1 \| 1.8 % and 6.8 \| 3.1 %
  - XC: 2.5 \| 0.5 % and 6.5 \| 2.3 %
  - XH: 0 (bc)
- **Rain test alone** (pooled over sites, horizons and objectives): CONV ≈ 5.5 %, XB ≈ 15.5 %, XC ≈ 12 %, XH 0 (bc). The softer physics models were *less* consistent with expected rain scavenging than the conventional model.
- **Tw thermodynamic:**
  - True law violations (Td > T, Tw > T or Tw < Td): CONV 0.1–1.9 %, PGML 0 (bc).
  - Mismatch between separately forecast T, Td and Tw (> 0.5 K): CONV 1.5–5.2 %, PGML 0 (bc).

## 3. Final scientific conclusion
1. **Average accuracy.** Physics-guided ML does **not** improve the average accuracy of 12- or 24-h forecasts. For PM2.5 it is equal, within ≤ 0.3 µg/m³. For Tw the hard-constrained model is 0.02–0.06 °C worse.
2. **Extreme events.**
   - For PM2.5, physics guidance does **not** consistently improve forecasts: effects are small and change sign between Jakarta and Karawang.
   - For Tw at 24 h, the hard thermodynamic structure detects more surges (−6 to −8 points missed, std loss) at the price of about 2× more false alarms.
   - Compound PM2.5 + heat surges are missed by every model.
3. **Physical consistency.**
   - Hard constraints guarantee zero violations, but **by construction**.
   - Soft physics features made PM2.5 forecasts *less* consistent with rain-scavenging expectations. The training data itself (CAMS PM2.5 vs ERA5 rain) does not show PM falling after rain: hour-matched, it is +4.4 µg/m³ at JKT 12 h after heavy rain.
4. **What helped most.** Extreme-weighted training changed extreme-event skill far more than any physics method did.

**One-sentence conclusion:** *In this dataset, physical knowledge can make forecasts physically consistent by design at little or no cost in accuracy, but it did not by itself make extreme PM2.5 or compound-hazard forecasting more reliable; how models are trained on rare events mattered more.*

## 4. Contribution and novelty (supportable claims only)
- A **controlled, leakage-tested comparison** of conventional ML vs three levels of physics guidance (soft features, mechanism-level monotone constraints, hard constraints) for **two coupled tropical hazards** (PM2.5 and humid heat) at a coastal-metro site and an inland-industrial site in Indonesia.
- **Extreme-event and compound-hazard evaluation**, not just average error, using thresholds taken only from training data.
- A **physical-consistency test protocol** (controlled what-if perturbations, with exception flags), which explicitly separates "zero by construction" from empirical skill.
- **Data-quality findings** relevant to anyone using these products:
  - The CAMS 12 Nov 2024 (IFS 49R1) regional step change.
  - CAMS PM2.5 does not respond to ERA5 rain as scavenging physics predicts.

Do not call this "the first" study of anything; we have not done a systematic novelty search.

## 5. Ready-to-use paper paragraphs
**Methodology.**
- **Data.** Hourly ERA5-based meteorology and CAMS-modelled PM2.5 (Open-Meteo, Dec 2023–Dec 2026) were used for Jakarta (coastal metropolitan) and Karawang (inland industrial).
- **Targets and validation.** We forecast PM2.5 and wet-bulb temperature 12 h and 24 h ahead, using only information available at the forecast time. Validation used four rolling-origin folds (2025–2026) with a 48-h embargo, with identical evaluation samples for all models. Hyperparameters were fixed, and tree counts were chosen on inner validation windows within the training data.
- **Models.** Conventional XGBoost was compared with three physics-guided variants:
  - (i) physics-derived features for wet scavenging, ventilation and advection, stability, and humidity;
  - (ii) monotone constraints on mechanism terms;
  - (iii) hard constraints. For PM2.5, all perturbable inputs were sign-constrained. For wet-bulb temperature, temperature and dew-point depression were forecast and combined with Stull's (2011) formula, bounded by Td ≤ Tw ≤ T.
- **Benchmarks.** Persistence, Random Forest and multiple linear regression.
- **Extreme events.** Defined as the top 10 % of training-period rises (surges) or levels. Compound hazards were simultaneous PM2.5 and wet-bulb surges.
- **Physical consistency.** Assessed with controlled perturbations: adding rain, strengthening wind, deepening the boundary layer, or strengthening an inversion before the forecast time. We also checked thermodynamic bounds.

**Results.**
- **Average accuracy.** Physics guidance did not change average accuracy: 12-h PM2.5 MAE was 13.7–13.8 µg/m³ in Jakarta and 19.7–20.0 µg/m³ in Karawang. The hard-constrained wet-bulb model was 0.02–0.06 °C less accurate.
- **PM2.5 surges.** Effects were small and site-dependent. At 12 h, physics features reduced surge MAE in Jakarta (37.9 → 37.4 µg/m³) but increased it in Karawang (34.9 → 36.7 µg/m³), and missed 3.9 percentage points more Karawang surges.
- **Wet-bulb surges at 24 h.** The hard model missed fewer surges (86.2 → 80.5 % in Jakarta; 85.9 → 77.7 % in Karawang) but produced about twice as many false alarms.
- **Compound events.** No model detected more than 5.4 % of compound PM2.5–heat events.
- **Training objective.** Extreme-weighted training reduced missed Jakarta PM2.5 surges from 99 % to 82–84 %, a larger change than any physics method produced.
- **Physical consistency.**
  - Hard constraints eliminated physical violations by construction.
  - Physics-feature models violated the rain-scavenging expectation more often than conventional models (≈15.5 % vs ≈5.5 % of rain tests).
  - Conventional wet-bulb forecasts broke thermodynamic bounds in up to 1.9 % of cases.

**Discussion.**
- **Why physics did not help.** Tree models already receive the raw variables from which most physics features are derived, so the added features carry little new information. In V1, 11 of 14 physics features could be reconstructed from conventional inputs with R² ≥ 0.9.
- **Why rain "violations" appear.** The reference PM2.5 comes from an atmospheric model (CAMS) driven by its own rainfall, not by the ERA5 rainfall given to our models. In the training data, PM2.5 did not fall after heavy ERA5 rain, so models that learn from data can contradict textbook scavenging. Physical inconsistency tests therefore reveal mismatches between data and physics, not only model errors.
- **What hard constraints do.** They enforce physical plausibility at little cost, but some of the PM2.5 constraints impose universal signs (for example, more rain always lowers PM2.5) that the literature shows are conditional. That makes them a design choice, not a law.
- **The biggest obstacle.** Predicting rare surges remains hard: the models regress towards typical values. Loss functions that target extremes had more effect than physics.

**Conclusion.** Physics-guided machine learning can guarantee physically consistent forecasts of PM2.5 and humid heat at little or no cost in average accuracy. In our tropical Indonesian case study, however, it did not reliably improve forecasts of extreme pollution surges or of compound pollution–heat events. Future work should validate against ground sensors, use independent test periods and sites, and combine physical structure with extreme-focused training.

## 6. Scientific limitations
1. **PM2.5 is CAMS model output, not sensor data.** The CAMS IFS 49R1 upgrade (12 Nov 2024) caused a regional step change, and rain in CAMS ≠ rain in ERA5.
2. **Exploratory status.** All V2/V3 results are exploratory, because the test period was inspected in V1. There is no independent confirmation yet; the hold-out sites and ground sensors are prepared but unused.
3. **XH constraints and features.** 56 XH constraints impose universal signs on raw rain, wind, BLH and 925-hPa temperature, which the literature treats as conditional. XH also drops the wind u/v and BLH-tendency features, so XH vs XB mixes the constraint effect with a feature-set effect.
4. **The Tw "identity mismatch"** compares three separately trained models with a 0.5 K tolerance, about the size of the MAE. Only bound violations are true thermodynamic-law violations.
5. **Perturbation tests are what-if checks** that change one mechanism at a time. Real rain also changes humidity, radiation and wind. CIs assume independent cases and are therefore too narrow.
6. **Compound hazards are very rare at 12 h** (n = 1). The 24-h compound result rests on 90–111 events.
7. **Physiological danger.** Wet-bulb never exceeded 27.9 °C, well below physiological danger levels, so this is upper-tail humid heat, not lethal heat.
8. **Multiple comparisons.** Many comparisons were made and no correction was applied. Isolated `*` results should be treated cautiously.
9. **No hyperparameter search** beyond inner-validation tree counts.

## 7. Recommended tables and figures for the paper
**Tables**
- Table 1: data and sites (`docs/DATA_AUDIT.md`).
- Table 2: models and physics features (`v2/EXTREME_PLAN.md`).
- Table 3: the PM2.5 part of `v3/outputs/FINAL_TABLE.md`, std rows.
- Table 4: the Tw and compound parts of FINAL_TABLE.
- Table 5: inconsistency %.

**Figures**
1. `v3/outputs/fig_final_extreme_mae.png`: extreme-event MAE, CONV vs PGML.
2. `v3/outputs/fig_final_miss_falsealarm.png`: missed events vs false alarms.
3. `v3/outputs/fig_final_inconsistency.png`: physical inconsistency, with (bc) labels.
4. `v2/outputs/extreme/fig_surge_episodes_KRW_h12.png`: predicted vs reference during the largest surges.
5. `v2/outputs/extreme/fig_response_wet.png`: rain response curves.
6. Optional: `v3/outputs/fig_v3_compound_episodes.png`; V1 `outputs/figures/fig1_error_comparison.png`.

## 8. Claims we must avoid
- ❌ "Physics-guided AI predicts extreme pollution better." (Not supported. The effects are mixed and site-dependent.)
- ❌ "Our model has 0 % physical errors, so it is more accurate / more reliable." (The 0 % is by construction and has no link to forecast skill.)
- ❌ "Rain cleans the air in our data." (The CAMS reference does not show this after ERA5 rain.)
- ❌ "Observed / measured PM2.5." (It is CAMS-modelled.)
- ❌ "We can warn of heatwaves or compound events." (Compound events are missed at ≥ 94.6 %. Tw stayed ≤ 27.9 °C.)
- ❌ "Jakarta has an urban heat island" or "Karawang is 38 % more polluted." (Both rest on two grid points and the CAMS upgrade artefact.)
- ❌ "SHAP shows what causes pollution." (SHAP shows association inside the model.)
- ❌ "First / novel worldwide." (We did no systematic novelty search.)
- ❌ Presenting V2/V3 results as confirmatory.

## 9. Reproduce
```bash
bash run.sh                                 # V1, ~5 min
bash v2/run_extreme.sh && .venv/bin/python -m v2.src.consistency && .venv/bin/python -m v2.src.consolidate   # V2, ~20 min
bash v3/run_v3.sh                           # V3, ~15 min (needs V2 models)
.venv/bin/python v3/src/verify_and_final.py # final table, figures, verification
```
