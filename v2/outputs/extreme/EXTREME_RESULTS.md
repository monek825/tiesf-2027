# Extreme-event and physical-consistency experiment: results (EXPLORATORY)

All numbers come from `predictions.csv`, `consistency_summary.csv` and `case33.csv`. The 12-h metrics were recomputed independently by the lead and matched. Full tables are in `CONSOLIDATED.md`.

**Status:** this experiment is exploratory. The 2025–26 test period was already inspected in V1, and no independent site was used here.

## Method (short)
- **Data and folds.** Sites JKT and KRW, at forecast horizons 12 h (primary) and 24 h. Four rolling-origin folds (2025-01 → 2026-12), a 48 h label embargo, and identical evaluation rows across models: n = 17,052 per site × horizon.
- **Models**
  - **P** persistence
  - **MLR** multiple linear regression
  - **RF** random forest
  - **XA** conventional XGBoost: 177 features (weather incl. 100 m wind, soil temperature, pressure-level temperature, pollutants, upwind PM2.5, target-time calendar, CAMS-cycle flag)
  - **XB** XA + 24 physics features: rain intensity, accumulation, duration and lumped removal; ventilation coefficient, stagnation and advection tendency; lapse proxy T925−T1000; surface–air ΔT; BLH tendency; hygroscopic growth factor; Ox; PM/CO
  - **XC** XB + monotone constraints on PM lag0 (+), washout fraction (+), ventilation (−), advection (+) and lapse/inversion (+)
- **Fairness**
  - XA, XB and XC share hyperparameters.
  - Tree count is chosen by early stopping on an inner 90-day window that sits before the test fold.
  - The same two objectives are given to every model: `std` (squared error) and `wext` (extreme-weighted: weight 5 when y > training P90).
- **Extreme definitions** (thresholds from each fold's training data only)
  - Surge: Δ_h > P90 of the positive Δ_h values.
  - High: y > P90 of y.
- **Consistency tests.** Raw inputs are perturbed in the hours before the origin, all features are rebuilt, and the model is asked again.
  - Tests:
    - A2 rain 5 mm/h (primary)
    - A1 rain 2 mm/h
    - B1 wind ×1.5 (only where upwind air is not dirtier)
    - C1 BLH ×1.5
    - C2 925-hPa temperature +1 K (stronger stability)
  - Expected direction: PM does not increase (A, B, C1); PM does not decrease (C2).
  - Tolerance: ε = max(1 µg/m³, 2 %).
  - Eligible rows: a systematic 49-h grid. No cherry-picking.
  - These are conditional "what-if" checks, not forecast evaluation.

## Key results at h = 12 (std objective unless stated)
| Metric | JKT RF | JKT XA | JKT XB | JKT XC | KRW RF | KRW XA | KRW XB | KRW XC |
|---|---|---|---|---|---|---|---|---|
| Overall MAE (µg/m³) | 13.75 | 13.84 | 13.78 | 13.69 | 19.82 | 19.96 | 19.83 | 19.72 |
| Surge-event MAE | 37.0 | 37.9 | 37.4 | 37.5 | 33.6 | 34.9 | 36.7 | 36.1 |
| Surges missed (%) | 99.0 | 98.9 | 98.7 | 99.2 | 42.9 | 46.5 | 50.4 | 48.4 |
| Surge false-alarm ratio | 0.71 | 0.71 | 0.70 | 0.78 | 0.38 | 0.38 | 0.38 | 0.38 |
| High-PM event MAE | 33.2 | 33.4 | 32.6 | 32.7 | 27.7 | 28.9 | 29.8 | 29.4 |
| High-PM events missed (%) | 95.1 | 95.1 | 93.0 | 94.5 | 19.2 | 22.0 | 23.7 | 23.0 |

**With extreme-weighted training (`wext`), surges missed (%):**

| Site | RF | XA | XB | XC |
|---|---|---|---|---|
| JKT | 95.6 | 82.1 | 83.6 | 84.0 |
| KRW | 30.2 | 26.2 | 27.1 | 27.9 |

Surge MAE falls about 10 µg/m³ (JKT) and 7–9 µg/m³ (KRW), and overall MAE rises by about 1–1.5 µg/m³.

**Paired block bootstrap, physics minus conventional, 95 % CI (std).** Negative MAE means physics is better.

| Comparison | JKT result | KRW result |
|---|---|---|
| XB−XA, surge MAE | −0.51 [−0.94, −0.08] | **+1.75 [+1.04, +2.36]** |
| XB−XA, high-PM MAE | −0.85 [−1.20, −0.45] | +0.89 [+0.40, +1.30] |
| XB−XA, surge POD | — | −3.8 pp [−5.8, −1.5] |
| XC−XA, overall MAE | −0.15 [−0.23, −0.07] | −0.24 [−0.46, −0.06] |
| XC−XA, surge MAE | −0.45 [−0.90, +0.03] | +1.15 [+0.50, +1.74] |

With `wext`, every XB−XA and XC−XA surge or high-PM difference has a CI that includes 0.

**Physical inconsistency, h = 12, JKT + KRW pooled: % of eligible tests violated [Wilson 95 % CI]**
| Test | n | MLR | RF | XA | XB | XC |
|---|---|---|---|---|---|---|
| A2 rain 5 mm/h | 126 | 0.0 [0, 3.0] | 0.0 [0, 3.0] | 1.6 [0.4, 5.6] | **7.9 [4.4, 14.0]** | 4.8 [2.2, 10.0] |
| A1 rain 2 mm/h | 126 | 0.0 | 0.0 | 0.0 | 2.4 [0.8, 6.8] | 0.8 [0.1, 4.4] |
| B1 wind ×1.5 | 339 | 0.0 | 0.3 | 0.9 | 1.5 | 0.9 |
| C1 BLH ×1.5 | 328 | 2.7 | 0.9 | 3.7 | 4.3 | 3.4 |
| C2 inversion +1 K | 700 | 0.0 | 0.1 | 0.3 | 1.0 | 0.3 |

**h = 24 rain test A2:** XA 18.3 %, XB 31.0 %, XC 27.8 %, RF 10.3 %, MLR 0 %. The rain violations are concentrated at JKT.
- **Zero by construction:** none. Every test also changes unconstrained raw-lag features, so XC can still violate.
- **33-case sets** (h = 12, 66 cases per test across both sites; `consolidated_case33.csv`) show the same ordering. For A2, violations were RF 0, XA 2, XB 4 and XC 4 out of 66.

## Interpretation (lead)
1. **Average accuracy is a tie.** Overall MAE differences between XA, XB and XC are ≤ 0.24 µg/m³ (about 1 %). Monotone constraints (XC) give the smallest overall MAE at both sites at 12 h, by a statistically detectable but tiny margin.
2. **Physics does NOT reliably improve extreme-event forecasting.**
   - At Jakarta, physics features slightly reduce extreme-event error (by about 0.5–0.9 µg/m³).
   - At Karawang they make it worse (by about 0.9–1.8 µg/m³) and miss 2–4 percentage points more surges.
   - The effect changes sign between sites and disappears under extreme-weighted training.
3. **The training objective matters far more than physics.** Extreme weighting cuts missed Jakarta surges from about 99 % to 82–84 % and surge MAE by about 10 µg/m³. Physics features change these by under 1 point.
4. **Physics-guided models were *less* physically consistent for rain, not more.**
   - Adding heavy rain raised the 12-h forecast in 7.9 % (XB) and 4.8 % (XC) of cases, versus 1.6 % (XA) and 0 % (RF).
   - Wind, BLH and inversion tests show low violation rates (≤ 4.3 %) for every model, with overlapping CIs.
   - Monotone constraints reduced XB's violations but did not remove them, because raw rain lags stay unconstrained.
   - On average all models lower PM when rain is added, but by < 1.2 µg/m³. That is far smaller than their typical error.
5. **Why rain "violations" happen.** In the pre-test data, the CAMS reference itself does not fall after ERA5 heavy rain. Hour-matched, PM2.5 12 h after ≥ 5 mm/3 h rain onset is +4.4 µg/m³ at JKT and +0.6 at KRW relative to dry hours. CAMS uses its own forecast rain, not ERA5's.
   - So a model that follows the data can contradict textbook scavenging.
   - The violations show disagreement between the training data and the expected physics. They are not proof that the models are "wrong" about the CAMS series.

## Limitations
- The test period was already inspected, so this experiment is exploratory and not confirmatory.
- PM2.5 is CAMS-modelled. Rain is ERA5, so the two products' rain fields are inconsistent. The CAMS 49R1 step on 12 Nov 2024 is regional and shifts KRW thresholds: KRW "surges" occur in about 17 % of test hours.
- T925−T1000 is never positive in this product, so the inversion flag is constant. Shallow nocturnal inversions would need T1000−T2m (data fetched, not yet modelled).
- 12-h persistence is a weak baseline because the 12-h shift pairs night with day (MAE 27 at JKT, 68 at KRW). A "same hour yesterday" baseline would be fairer.
- The perturbation tests change one mechanism while holding the others fixed. Real rain also changes RH, radiation and wind, so the tests probe the model's logic, not reality.
- Realism caps excluded 40–60 % of grid rows for B1 and C1. The strict wet rule (A*_strict, n = 1–7) is uninformative.
- Wilson CIs do not correct for multiple comparisons. Many tests and models were compared.
