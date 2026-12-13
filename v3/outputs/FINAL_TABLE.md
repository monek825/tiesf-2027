# FINAL TABLE: conventional ML (CONV) vs physics-guided ML (PGML) — EXPLORATORY

Test period 2025-26 was already seen in V1/V2, so all numbers are exploratory. PM2.5 is **CAMS-modelled** PM2.5 (µg/m³); Tw is Open-Meteo wet-bulb (°C). Cells: JKT and KRW are separate rows.
Numbers independently recomputed from raw prediction files (see VERIFY_NUMBERS.md). Surge = rise over the horizon above the training-fold P90 of positive rises; high level = above training P90 of level; fixed hazard: PM2.5 ≥ 125.5 µg/m³, Tw ≥ 26 °C.
`*` = 95 % paired 7-day-block bootstrap CI of (PGML − CONV) excludes 0 (either direction; compare the numbers for sign). No `*` = not significant or not bootstrapped (FP, FAR, high-level and hazard miss are not bootstrapped; XB/XC bootstrap from V2, XH/Tw from V3).
`0 (bc)` = zero violations by construction (model structure), not an empirical result. Other zeros are empirical.

## PM2.5 — each cell: XA CONV / XB PGML-soft / XC PGML-monotone / XH PGML-hard / RF benchmark
Inconsistency % = pooled controlled tests A2 (rain +5 mm/h), B1 (wind ×1.5), C1 (BLH ×1.5), C2 (inversion +1 K); n ≈ 60–300 eligible cases per test, so CIs are wide (figure shows Wilson CIs).

| case (site h objective) | overall MAE µg/m³ | surge MAE µg/m³ | surge miss % | surge FP (FAR %) | high-level miss % | fixed-hazard miss % | inconsistency % | n surge |
|---|---|---|---|---|---|---|---|---|
| JKT 12 h std | 13.8 / 13.8 / 13.7* / 13.8 / 13.7 | 37.9 / 37.4* / 37.5 / 37.3 / 37.0 | 98.9 / 98.7 / 99.2 / 96.6* / 99.0 | 25 (71.4%) / 28 (70.0%) / 25 (78.1%) / 50 (61.7%) / 22 (71.0%) | 95.1 / 93.0 / 94.5 / 91.7 / 95.1 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 2.1 / 3.1 / 2.5 / 0 (bc) / 0.6 | 899 |
| JKT 12 h wext | 14.9 / 14.8 / 14.8 / 14.8 / 14.0 | 27.5 / 27.8 / 28.0 / 27.8 / 33.4 | 82.1 / 83.6 / 84.0 / 82.4 / 95.6 | 307 (65.6%) / 309 (67.8%) / 310 (68.3%) / 321 (67.0%) / 95 (70.4%) | 67.9 / 64.6 / 65.5 / 64.6 / 87.4 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 0.8 / 2.0 / 1.4 / 0 (bc) / 0.7 | 899 |
| JKT 24 h std | 14.3 / 14.3 / 14.3 / 14.3 / 14.3 | 42.0 / 42.1 / 41.9 / 42.2 / 41.3 | 100.0 / 100.0 / 99.9 / 99.9 / 100.0 | 7 (100.0%) / 0 (–%) / 0 (0.0%) / 2 (66.7%) / 0 (–%) | 93.8 / 95.0 / 94.4 / 94.0 / 96.7 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 5.1 / 6.8 / 6.5 / 0 (bc) / 2.3 | 803 |
| JKT 24 h wext | 15.9 / 15.9 / 16.0 / 15.6* / 14.7 | 35.2 / 34.5* / 34.7* / 35.0 / 37.9 | 98.1 / 97.5 / 98.1 / 97.0* / 99.3 | 35 (70.0%) / 46 (69.7%) / 32 (68.1%) / 56 (70.0%) / 25 (80.6%) | 73.7 / 73.1 / 72.1 / 72.1 / 92.1 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 0.8 / 5.2 / 2.7 / 0 (bc) / 3.7 | 803 |
| KRW 12 h std | 20.0 / 19.8 / 19.7* / 19.8 / 19.8 | 34.9 / 36.7* / 36.1* / 36.1* / 33.6 | 46.5 / 50.4* / 48.4* / 50.4* / 42.9 | 910 (37.5%) / 849 (37.7%) / 881 (37.6%) / 844 (37.5%) / 994 (38.1%) | 22.2 / 23.9 / 23.2 / 22.4 / 19.4 | 45.3 / 48.9 / 47.6 / 47.1 / 45.9 | 0.5 / 1.8 / 0.5 / 0 (bc) / 0.1 | 2832 |
| KRW 12 h wext | 21.5 / 21.4 / 21.4 / 21.4 / 21.0 | 28.0 / 27.9 / 28.1 / 27.6 / 29.4 | 26.2 / 27.1 / 27.9 / 25.4 / 30.2 | 1686 (44.7%) / 1723 (45.5%) / 1685 (45.2%) / 1748 (45.3%) / 1518 (43.4%) | 8.7 / 8.2 / 8.3 / 8.0 / 10.5 | 30.0 / 25.1 / 26.3 / 25.3 / 28.2 | 0.8 / 0.8 / 0.6 / 0 (bc) / 0.9 | 2832 |
| KRW 24 h std | 20.1 / 20.1 / 20.0 / 20.1 / 19.9 | 48.9 / 48.2 / 47.4* / 48.8 / 48.2 | 89.7 / 89.8 / 88.9 / 91.5* / 89.5 | 85 (33.5%) / 106 (38.8%) / 96 (34.4%) / 73 (34.3%) / 108 (38.4%) | 25.9 / 25.7 / 24.5 / 26.8 / 25.9 | 60.1 / 55.8 / 52.2 / 57.0 / 57.1 | 1.2 / 3.1 / 2.3 / 0 (bc) / 2.0 | 1645 |
| KRW 24 h wext | 21.3 / 21.2 / 21.3 / 21.1* / 20.3 | 38.7 / 37.7* / 38.4 / 37.3* / 40.7 | 74.0 / 69.6* / 71.3* / 69.8* / 74.8 | 384 (47.3%) / 483 (49.1%) / 413 (46.7%) / 485 (49.4%) / 364 (46.8%) | 9.5 / 9.1 / 10.1 / 9.7 / 15.3 | 33.3 / 31.3 / 33.3 / 30.1 / 43.2 | 0.6 / 1.2 / 0.6 / 0 (bc) / 1.8 | 1645 |

## PM2.5: PGML-hard (XH) minus PGML-soft (XB), paired 168-h moving-block bootstrap (1000 reps, seed 42); negative = XH better

| case | overall MAE diff µg/m³ [95% CI] | surge MAE diff [95% CI] | surge miss diff, pct points [95% CI] |
|---|---|---|---|
| JKT 12 h std | +0.04 [-0.06, +0.13] | -0.07 [-0.71, +0.52] | -2.11 [-4.17, -0.51]* |
| JKT 12 h wext | +0.02 [-0.09, +0.14] | +0.07 [-0.34, +0.52] | -1.22 [-3.20, +0.44] |
| JKT 24 h std | -0.02 [-0.13, +0.08] | +0.03 [-0.48, +0.47] | -0.12 [-0.40, +0.00] |
| JKT 24 h wext | -0.33 [-0.52, -0.18]* | +0.57 [+0.14, +1.03]* | -0.50 [-1.41, +0.27] |
| KRW 12 h std | -0.02 [-0.16, +0.10] | -0.56 [-1.13, -0.03]* | +0.00 [-1.54, +1.66] |
| KRW 12 h wext | -0.02 [-0.15, +0.13] | -0.29 [-0.75, +0.20] | -1.69 [-3.06, -0.47]* |
| KRW 24 h std | -0.01 [-0.12, +0.11] | +0.55 [+0.02, +1.11]* | +1.64 [+0.00, +3.31] |
| KRW 24 h wext | -0.11 [-0.29, +0.06] | -0.35 [-1.03, +0.33] | +0.18 [-1.76, +2.01] |

Caveat (feature-set confound): XH lacks 24 wind_u/v columns and blh_tend3 that XB keeps, and carries 56 universal-sign monotone constraints on raw rain/wind/BLH/T925, so XH-XB mixes constraint and feature-set effects. `*` = CI excludes 0.

## Tw (wet-bulb) — each cell: CONV / PGML-hard
Bound violations are true law violations; identity mismatch is |Tw − Stull(T,Td)| > 0.5 K between separately forecast variables. PGML zeros are by construction (bc).

| case | overall MAE °C | surge MAE °C | surge miss % | surge FP (FAR %) | high-level miss % | hazard (≥26 °C) miss % | thermo bound viol % (Td>T, Tw>T, Tw<Td) | thermo identity mismatch % (>0.5 K) | n surge |
|---|---|---|---|---|---|---|---|---|---|
| JKT 12 h std | 0.46 / 0.49* | 0.73 / 0.72 | 75.9 / 75.4 | 103 (53.4%) / 158 (63.2%) | 81.1 / 74.8 | 88.4 / 79.0 | 0.1 / 0 (bc) | 1.5 / 0 (bc) | 374 |
| JKT 12 h wext | 0.47 / 0.49* | 0.64 / 0.69 | 68.4 / 70.6 | 160 (57.6%) / 193 (63.7%) | 58.6 / 60.2 | 68.1 / 65.2 | 0.5 / 0 (bc) | 3.3 / 0 (bc) | 374 |
| JKT 24 h std | 0.49 / 0.51* | 0.98 / 0.91* | 86.2 / 80.5* | 130 (54.6%) / 281 (64.7%) | 93.5 / 83.2 | 96.9 / 87.5 | 0.3 / 0 (bc) | 1.8 / 0 (bc) | 783 |
| JKT 24 h wext | 0.49 / 0.53* | 0.90 / 0.86 | 85.6 / 74.8* | 143 (55.9%) / 403 (67.2%) | 62.8 / 55.8 | 74.7 / 60.9 | 1.3 / 0 (bc) | 2.7 / 0 (bc) | 783 |
| KRW 12 h std | 0.47 / 0.51* | 0.71 / 0.76 | 74.0 / 73.1 | 144 (50.7%) / 270 (65.1%) | 82.9 / 71.7 | 93.3 / 82.6 | 0.5 / 0 (bc) | 4.5 / 0 (bc) | 539 |
| KRW 12 h wext | 0.47 / 0.53* | 0.58 / 0.66* | 59.9 / 59.6 | 276 (56.1%) / 433 (66.5%) | 55.6 / 54.2 | 72.8 / 64.5 | 0.8 / 0 (bc) | 4.5 / 0 (bc) | 539 |
| KRW 24 h std | 0.50 / 0.53* | 0.97 / 0.86* | 85.9 / 77.7* | 99 (50.3%) / 249 (61.6%) | 88.5 / 73.8 | 96.5 / 79.8 | 0.5 / 0 (bc) | 2.4 / 0 (bc) | 696 |
| KRW 24 h wext | 0.51 / 0.54* | 0.88 / 0.87 | 83.6 / 77.3 | 129 (53.1%) / 313 (66.5%) | 60.6 / 55.5 | 78.2 / 67.3 | 1.9 / 0 (bc) | 5.2 / 0 (bc) | 696 |

## Compound events (PM2.5 surge AND Tw surge at the same origin; detected only if both forecast) — CONV / PGML-hard

| case | n events | miss % | false alarms (FP) | FAR % |
|---|---|---|---|---|
| JKT 12 h std | 1 (n=1: uninformative) | 100.0 / 100.0 | 0 / 0 | – / – |
| JKT 12 h wext | 1 (n=1: uninformative) | 100.0 / 100.0 | 0 / 0 | – / – |
| JKT 24 h std | 90 | 100.0 / 100.0 | 0 / 0 | – / – |
| JKT 24 h wext | 90 | 100.0 / 100.0 | 1 / 0 | 100.0 / – |
| KRW 12 h std | 1 (n=1: uninformative) | 100.0 / 100.0 | 1 / 2 | 100.0 / 100.0 |
| KRW 12 h wext | 1 (n=1: uninformative) | 100.0 / 100.0 | 4 / 5 | 100.0 / 100.0 |
| KRW 24 h std | 111 | 99.1 / 100.0 | 4 / 2 | 80.0 / 100.0 |
| KRW 24 h wext | 111 | 94.6 / 95.5 | 18 / 7 | 75.0 / 58.3 |

Reading: at 12 h there is a single compound event per site, so 12-h rates carry no information. At 24 h both systems miss ≥ 94 %.
