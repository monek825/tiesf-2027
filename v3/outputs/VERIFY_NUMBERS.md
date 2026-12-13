# VERIFY_NUMBERS (independent recomputation from raw prediction files; EXPLORATORY test period)

Own code in `v3/src/verify_and_final.py` (no import of evaluate.py). Nothing in v1/v2/v3 sources/outputs was edited or rerun.

- **PASS** V2 target_time - origin_time == horizon (all rows) — 681840 rows
- **PASS** XH rows all match a V2 base row (so target_time = origin+h inherited) — 136368 XH rows
- **PASS** PM: identical origin rows across XA/XB/XC/XH/RF per site x h x fold x objective — 0 mismatches
- **PASS** Tw: identical origin rows across TW_CONV/TW_PGML (and P) per cell — 0 mismatches
- **PASS** PM: XA and XH share identical y_true
- **PASS** PM thresholds constant within each site x h x fold (all models/objectives)
- **PASS** PM thresholds differ across the 4 folds (training-derived) — min distinct per site/h: 4
- **PASS** PM thresholds in predictions == v2 thresholds.csv
- **PASS** Tw thresholds: one per fold; vary across folds (>=2 distinct surge or high values per site/h; data are 0.1 degC-quantised) — surge distinct per site/h: [3, 2, 2, 2]
- **PASS** Recomputed metrics == metrics_v3.csv / metrics_compound.csv (43 metric families, 48 + 16 rows) — max abs disc 0.00e+00; NaN-pattern mismatches 0; offenders: []
- **PASS** Recomputed == CONSOLIDATED_V3.csv displayed cells (384 cells; tolerance = half last printed digit) — max abs disc (rounding-level) 0.050; beyond-rounding: []
- **PASS** V2 XA 12-h surge MAE reproduces 37.9 | 34.9 — 37.911 | 34.944
- **PASS** Perturbation n, n_viol, viol_pct == perturbation_summary.csv (160 cells) — max abs viol_pct disc 0.00e+00
- **PASS** Perturbation: every flagged violation has excess>0; XH has zero violations — 436 violations; min excess 1
- **PASS** V2 consistency_summary == V3 re-run for XA/XB/XC (n_viol) — 120 cells; mismatches 0
- **PASS** Tw thermo: violation count from T/Td/Tw predictions == rows in inconsistency_log_thermo.csv — max abs count diff 0; PGML-hard violations (any): 0
- **PASS** Tw thermo split (pooled mean of cells): bound vs identity — CONV bound 0.74% identity 3.22% | PGML bound 0.00% identity 0.00%
- **PASS** Tw PGML-hard: zero bound AND zero identity violations
- **PASS** Bootstrap spot-check (3 rows; 168-h blocks, 1000 reps, seed 42; est exact, CI ends within 15% of CI width, same significance) — see below

## Max abs discrepancy per metric family (recomputed vs metrics_v3 / metrics_compound; 0 = exact)
PM2.5 surge n: 0.0e+00; PM2.5 surge mae: 0.0e+00; PM2.5 surge miss: 0.0e+00; PM2.5 surge fp: 0.0e+00; PM2.5 surge far: 0.0e+00; PM2.5 high n: 0.0e+00; PM2.5 high mae: 0.0e+00; PM2.5 high miss: 0.0e+00; PM2.5 high fp: 0.0e+00; PM2.5 high far: 0.0e+00; PM2.5 haz n: 0.0e+00; PM2.5 haz mae: 0.0e+00; PM2.5 haz miss: 0.0e+00; PM2.5 haz fp: 0.0e+00; PM2.5 haz far: 0.0e+00; PM2.5 overall MAE: 0.0e+00; Tw surge n: 0.0e+00; Tw surge mae: 0.0e+00; Tw surge miss: 0.0e+00; Tw surge fp: 0.0e+00; Tw surge far: 0.0e+00; Tw high n: 0.0e+00; Tw high mae: 0.0e+00; Tw high miss: 0.0e+00; Tw high fp: 0.0e+00; Tw high far: 0.0e+00; Tw haz n: 0.0e+00; Tw haz mae: 0.0e+00; Tw haz miss: 0.0e+00; Tw haz fp: 0.0e+00; Tw haz far: 0.0e+00; Tw overall MAE: 0.0e+00; Tw thermo supersat %: 0.0e+00; Tw thermo tw_gt_t %: 0.0e+00; Tw thermo tw_lt_td %: 0.0e+00; Tw thermo identity %: 0.0e+00; Tw thermo any %: 0.0e+00; compound n: 0.0e+00; compound miss: 0.0e+00; compound fp: 0.0e+00; compound far: 0.0e+00; compound pm_mae: 0.0e+00; compound tw_mae: 0.0e+00

## Max abs discrepancy per CONSOLIDATED_V3 column (vs printed value; rounding tolerance 0.05 or 0.005)
PM MAE all: 0.047; PM surge MAE: 0.048; PM surge missed %: 0.048; PM surge false alarms (n): 0.000; PM ≥125.5 MAE: 0.048; PM ≥125.5 missed %: 0.046; PM inconsistency %: 0.043; Tw MAE all: 0.005; Tw surge MAE: 0.004; Tw surge missed %: 0.049; Tw surge false alarms (n): 0.000; Tw ≥26 °C missed %: 0.048; Compound PM MAE: 0.050; Compound Tw MAE: 0.005; Compound missed %: 0.005; Compound false alarms (n): 0.000; Tw thermo inconsistency %: 0.005

## Bootstrap spot-check detail (diff [95% CI])
- PM2.5 surge_mae JKT h12 std: stored -0.587 [-1.289,+0.112] | moving -0.587 [-1.318,+0.166] | calendar -0.587 [-1.320,+0.163]
- PM2.5 surge_miss_pct KRW h12 std: stored +3.849 [+1.742,+5.923] | moving +3.849 [+1.497,+6.065] | calendar +3.849 [+1.600,+6.146]
- Tw surge_mae JKT h24 std: stored -0.075 [-0.117,-0.033] | moving -0.075 [-0.120,-0.029] | calendar -0.075 [-0.117,-0.033]

Notes: stored bootstrap used 2000 reps (calendar 7-day blocks); check used 1000 reps, so CI ends differ by MC noise only.
PM thresholds are taken as stored (training-derived); I verified constancy/variation and equality to v2 thresholds.csv, not re-derivation from training labels.
Surge/level event definitions follow RESULTS.md (surge: y-now > thr; high: y >= high_thr; hazard: PM>=125.5, Tw>=26).
