# V1 Audit (Agent C)

Read-only audit of frozen V1. Code: `v2/src/audit_v1.py` (stages `inv fit tune resid post`). Data: `v2/outputs/v1_audit/`. Seed 42, V1 config and fold logic imported unchanged. V1 test period is already known, so everything here is EXPLORATORY. Anything marked DIAGNOSTIC uses test-fold numbers and must not drive selection.

## 1. Exact V1 inputs (`feature_inventory.csv`, `redundancy.csv`)
- 111 COMMON + 14 PHYSICS features per site (CSV has one row per site x feature). All trailing, horizon 24 h, features at origin t only.
- COMMON: 12 met variables x lags {0,1,3,6,12,24} (72), 6 trailing-24 h stats (T, RH, wind, BLH mean; precip, SW sum), PM2.5 lags {0,1,2,3,6,12,24,48,72} + 24 h mean/max/std (12), PM10/CO/NO2 lag0 + mean24 (6), wet-bulb lags {0..48} (8), hour/doy sin-cos, dayofweek, weekend, holiday (7). Totals 78 + 12 + 6 + 8 + 7.
- PHYSICS (definitions in CSV): stull_tw (+max24, mean72), wb_depression, vpd_tetens (+mean24), vc, log10_vc, stagnant (+hours24, vc_mean24), scav_frac6/24, hours_since_rain.
- **Missingness.** BLH is NaN for 4,368 h (2024-01-01 to 2024-07-01). Share of TRAINING rows with BLH (and vc, log10_vc, vc_mean24, 6 BLH lags/mean) NaN: F1 47.5 %, F2 32.3 %, F3 24.3 %, F4 19.6 % (KRW; JKT same). Test rows have ~0 %. Train/test missingness mismatch: models learn on a half-missing feature that is always present at test. Other columns: <0.5 % (lag warm-up only).
- **Redundancy of PHYSICS given COMMON** (max |Spearman| with any common feature; R^2 of predicting it from COMMON, linear / tree, trained on first 75 % of F4 training rows, scored on the last 25 %):
  - Fully redundant (|rho| >= 0.99, R^2 >= 0.99): stull_tw (1.00, with wet_bulb lag0), wb_depression (1.00, RH lag0), vpd_tetens (1.00, RH lag0), vpd_tetens_mean24 (0.99). scav_frac24 is rho 1.00 with precipitation_sum24 (tree R^2 0.99, linear 0.56-0.59).
  - Re-derivable by trees (tree R^2 >= 0.90, rho 0.65-0.93): vc (1.00), log10_vc (1.00), vc_mean24 (0.95-0.97), stagnant (1.00), stagnant_hours24 (0.93-0.95), scav_frac6 (0.91). These are products/thresholds of BLH and wind, which is exactly what a tree ensemble recovers.
  - Only partly new: stull_tw_max24 (rho 0.52-0.54; R^2 0.59-0.77), stull_tw_mean72 (rho 0.56-0.59; R^2 0.54-0.85), hours_since_rain (rho 0.71-0.74; tree R^2 0.57-0.61, linear -0.03/0.22). 11 of 14 have tree R^2 >= 0.90. Only long-memory features (max24/mean72 of Tw, hours_since_rain) add information.
  - Implication: V1's M4 vs M3 result (no gain) is expected from construction. V1 did not test physics, it re-encoded inputs the model already had.
- **Calendar bug.** dayofweek/is_weekend/is_holiday are computed on the ORIGIN date, but the target is at t+24 h (the next day). Holiday and weekday of the target day are known in advance and were not given. Hour/doy are fine (24 h shift = same hour).

## 2. What V1 lacked (vs mechanisms)
- No information about the target hour: no forecast weather for t+24 (wind, BLH, rain), no 24 h-ahead NWP. All meteorology is at or before t. Largest gap for a 24 h horizon.
- Wind: only speed and sin/cos of direction as raw lags. No direction-dependent advection (upwind-sector PM, other-site PM such as Jakarta to Karawang, or wind-sector one-hot), no persistence of direction, no 24 h vector-mean wind.
- Stability/inversion: only BLH. No T gradient, 850 hPa T/wind, CAPE, lapse rate, night-time inversion strength; no BLH min/max/tendency (lags exist, tendency not explicit).
- Rain: lags 0-24, sum24, exponential scavenging fraction, hours-since-rain (>= 0.5 mm, cap 168 h). Missing: intensity (max hourly), duration, event total, 48/72 h accumulation, wet-day indicator, soil-moisture tendency.
- Humidity: RH and T only. No dew point or specific humidity/mixing ratio (hygroscopic growth, moisture advection).
- Chemistry/aerosol: no SO2, O3, AOD, dust; only PM10, CO, NO2 (lag0 + mean24, no lags). PM10 and NO2 shift at the CAMS upgrade (section 5).
- Diurnal-emission interactions: hour sin/cos only; no hour x weekday/holiday, hour x BLH regime, rush-hour flags, no day-of-year emission-season (biomass burning) proxy.
- PM2.5 history ignores the discontinuity at 2024-11-13 (a regime flag is useless at test time, since all test origins are post-upgrade; see recs).

## 3. Fit diagnostics (`fit_diagnostics.csv`, `learning_curve.csv`, `xgb_trees_curve.csv`, `tune_inner_validation.csv`; `learning_curves.png`, `xgb_trees_curve.png`)
Train MAE = in-sample, test = V1 fold F1 / F4 (PM2.5):

| site fold | M2 RF train / test | M3 train / test | M4 train / test |
|---|---|---|---|
| JKT F1 | 6.76 / 15.33 | 3.66 / 15.65 | 3.32 / 15.73 |
| JKT F4 | 7.13 / 12.20 | 6.61 / 13.83 | 6.22 / 13.82 |
| KRW F1 | 5.84 / 20.15 | 3.37 / 20.57 | 3.25 / 20.27 |
| KRW F4 | 7.83 / 22.34 | 7.54 / 22.98 | 7.08 / 22.81 |

- All models overfit heavily: test/train MAE ratio 1.7-6.2 (PM2.5), 1.8-3.2 (Tw). XGB on F1 (9.2k rows) memorises most (train 3.3-3.7, ratio 4.3-6.2). Gap is smaller on F4 (22k rows) but still 7-17 ug/m3.
- **Learning curves (25/50/75/100 % of most recent data):** test MAE is nearly flat. JKT F4 M2: 11.83 / 12.73 / 12.25 / 12.20 (the smallest, most recent 25 % is best); JKT F4 M3: 13.51 / 13.66 / 13.79 / 13.83 (gets slightly worse with more data); KRW F4 M2 23.30 / 22.84 / 22.33 / 22.34; F1 non-monotone. Train MAE keeps falling for XGB while test stays put. Verdict: more of the same rows will not help. Error is limited by missing information (section 2) and non-stationarity, not sample size. The only clear benefit of more data is Tw at F4 (0.69 to 0.59 for RF).
- **XGB test MAE vs trees (DIAGNOSTIC, not for selection).** 600 trees at lr 0.03 overfit on test: JKT F4 M3 best 12.18 at 81 trees vs 13.83 at 600 (-12 %); M4 12.18 at 71 vs 13.82. Other cells the optimum is 110-220 trees: KRW F1 M3 20.53 vs 20.57, KRW F4 M3 22.58 at 221 vs 22.98, M4 22.49 vs 22.81. Tw: best at 61-201 trees, 0.01-0.03 better than at 600. Overfit is gentle (flat optimum) except in JKT F4.
- **Inner-validation check** (last 90 days of training as validation, inner train ends 48 h earlier, PM2.5 M3 features, XGB n=800 and 4 configs; RF 3 configs). Validation MAE picks 68-334 trees (not 600) and mostly depth 3. Test MAE of the val-selected XGB (DIAGNOSTIC) vs V1 default M3: JKT F4 12.02 vs 13.83, KRW F4 22.43 vs 22.98, KRW F1 20.65 vs 20.57, JKT F1 15.71 vs 15.65. So protocol-chosen XGB closes the F4 gap without test data and is neutral on F1. RF msl=20 selected on val for JKT (F1 15.40, F4 11.95 test) and mf=0.1 on KRW F4 (22.42); all RF configs within +-0.3 of V1 default. The 90-day validation window is noisy: val MAE differs from test MAE by up to 5 (KRW F1 25 vs 20), so use several rolling windows or blocks.

## 4. Residuals on V1 predictions (`residual_summary.csv`, `residual_acf.csv`; `residual_by_decile.png`, `residual_by_hour.png`, `residual_acf.png`)
- **Regression to the mean.** Bias (pred minus true) by decile of y_true, PM2.5, M2 / M4: JKT bottom decile +14.5 / +15.6, top decile -33.9 / -31.0 (mean true 103 => -33 % / -30 %); KRW bottom +13.6 / +13.9, top -53.7 / -50.8 (mean 177 => -30 % / -29 %). Decile 9: -14 / -12 (JKT), -20 / -19 (KRW). Slope of y_pred on y_true: JKT 0.44 (M2) / 0.46 (M4), KRW 0.60 / 0.62. M4 slightly less biased at the top; neither fixes it. Peaks (the policy-relevant events) are underpredicted by about one third.
- **Hour of target.** JKT bias within +-4.5 (M4 +0.5 to +5 positive all day). KRW M2 is -6 to -12 at 02-06 h and -6 to -7 at 22-04 h (nocturnal/early-morning peaks underpredicted); about 0 to +1.3 at 10-16 h. KRW post-upgrade diurnal amplitude is 86 vs 26 pre-upgrade (`cams_upgrade_shift.csv`).
- **Month / fold.** KRW M2 bias worst in Oct (-11.1) and Sep (-8.2), Jun-Aug -2 to -4; fold F2 (H2 2025) -6.8, F4 -4.0. JKT +-3.8.
- **Rain in the previous 6 h** (raw precipitation rolling 6 h at origin >= 0.1 mm; ERA5 raw read via V1 loader): bias barely differs (JKT M2 +0.75 dry vs +0.07 rain; KRW -3.1 vs -2.4); MAE is lower after rain (JKT 13.7 vs 15.0, KRW 19.3 vs 21.3), mainly because PM2.5 is lower then (mean true 47 vs 53; 73 vs 88).
- **Pre vs post 2024-11-13 residuals: not computable.** Every test origin is >= 2025-01-01, i.e. post-upgrade. Shift evidence comes from the data instead (section 5).
- **Autocorrelation of residuals** (mean over folds, M2 / M4 similar): lag 1 0.91, lag 3 0.66-0.68, lag 6 0.35-0.43, lag 12 0.07-0.18, lag 24 about 0 (-0.03 to 0.05), lag 48 0.03-0.06. Errors persist for about half a day (regime errors) but are uncorrelated at the 24 h lag, so correcting with yesterday's known error (residual at t-24) will not help.

## 5. CAMS discontinuity sensitivity (`cams_upgrade_shift.csv`, `post_upgrade_sensitivity.csv`)
- Data shift at 2024-11-13 (pre = 8,088 h, post = 18,240 h). KRW PM2.5 mean 46.4 to 80.0, p90 72.6 to 147.1, std 18.7 to 47.5; 30 days before vs after 51.6 to 84.5 (seasonal confound is small vs the step). **PM2.5/PM10 mean ratio 0.69 to 0.97-0.99 at both sites** (PM10 at JKT falls 77.1 to 50.7). KRW NO2 24.7 to 40.8, CO 1011 to 813. So PM10, CO, NO2 features also change meaning at the upgrade.
- V1 training windows were mostly pre-upgrade: F1 trains on 8,088 pre + 1,105 post rows (88 % pre).
- Rerun, training restricted to origins >= 2024-11-13 (F2 5,449 / F3 9,865 / F4 14,209 rows vs 13,537 / 17,953 / 22,297 in V1), same eval rows (asserted identical), PM2.5 MAE pooled F2-F4:

| site | M2 V1 -> post | M3 V1 -> post | M4 V1 -> post |
|---|---|---|---|
| JKT | 13.97 -> 14.45 (+3.5 %) | 14.83 -> 15.93 (+7.4 %) | 14.87 -> 15.84 (+6.6 %) |
| KRW | 20.29 -> 20.46 (+0.8 %) | 20.85 -> 22.15 (+6.3 %) | 20.62 -> 22.33 (+8.3 %) |

  Worst: KRW F2 M4 21.76 -> 25.82 (+18.7 %, 7.5 months of training). Post-only training was worse in all 18 fold x model cells.
- **Conclusion.** Removing pre-upgrade data HURTS (all 18 cells worse), XGB more than RF, so the discontinuity does not invalidate V1's ranking: M2 still best in every cell. M4 vs M3 is within noise and flips sign at KRW (V1: M4 better by 0.23; post-only: M4 worse by 0.18), JKT likewise within 0.1. V1's only significant physics gain (KRW PM2.5, 1.2 %) does not survive. For C3, expect "no robust M4 vs M3 difference".

## 6. Why RF beat XGB in V1 (evidence only)
- XGB at the prescribed 600 trees is past its optimum on test (section 3): JKT F4 XGB 13.83 vs 12.18 at 81 trees, RF 12.20. That single fold-site (a 1.6 MAE gap) is explained entirely by too many trees at lr 0.03 plus unregularised depth 6 (min_child_weight 5). On inner-validation selection alone (no test data) XGB reaches 12.02.
- At KRW and JKT F1 the residual gap after optimal tree count is small but present: KRW F4 RF 22.34 vs XGB best 22.58 / 22.49 (DIAG); JKT F1 RF 15.33 vs 15.51 / 15.42; KRW F1 20.15 vs 20.53 / 20.14. RF is still ahead or tied by 0.0-0.4 MAE.
- Overfit pattern: XGB train MAE 3.3-3.7 on F1 (ratio 4.3-6.2) vs RF 5.8-6.8 (ratio 2.3-3.5). RF's averaged deep trees are more stable on noisy hourly CAMS targets. NOT shown: max_features. RF mf=0.1 vs 0.33 differs by <= 0.2 and XGB colsample 0.33 vs 0.8 by <= 0.3 with no consistent sign, so there is no evidence it matters. Small-data note: the gap is larger in F1 (9.2k rows).
- Evidence does not establish that RF is better in general, only that V1's fixed XGB config was over-trained and nothing was tuned.

## 7. Recommendations for V2 (priority order)
1. **Tune with an inner-validation protocol, never the test fold.** For each outer fold, take several (>= 3) rolling validation blocks of 30-90 days in the last year of training (each preceded by the 48 h embargo), average val MAE. XGB search: n_estimators up to 1500 with early stopping on val, lr 0.02-0.05, max_depth 3-5 (3 was picked most), min_child_weight 5-50, subsample 0.6-0.9, colsample 0.3-0.8, reg_lambda 1-20. RF: min_samples_leaf 5-30, max_features 0.1-0.5, max_samples 0.5-0.8. Freeze the chosen config per fold from validation only.
2. **Add target-hour information.** Archived NWP forecasts for t+24 (wind, BLH, rain, T) if issue time + latency <= origin (V2 rules), plus target-day calendar (weekday/holiday of t+24 d; fixes the V1 calendar bug). Label oracle-weather runs as DIAGNOSTIC.
3. **Peak bias: target transform and loss.** Try log (or sqrt) PM2.5 target with back-transform bias correction; quantile objectives (0.5 / 0.9) and weighted squared error with weights rising with PM2.5 level (e.g. y^0.5), and an isotonic / linear stretch calibrated on inner-validation residuals (slope was 0.44-0.62). Evaluate with decile-bias and exceedance recall, not only MAE.
4. **Feature changes.** Remove fully redundant physics features (stull_tw, wb_depression, vpd_tetens, vpd_tetens_mean24, scav_frac24, log10_vc) from model inputs and keep only long-memory ones (stull_tw_max24, stull_tw_mean72, hours_since_rain). Add: upwind/sector wind and cross-site PM (JKT and KRW as each other's upwind), BLH min/max/tendency, T/ dew point / specific humidity, rain intensity/duration/event total and 48/72 h sums, PM2.5 lags at 24/48/168 h aligned with target hour, hour x weekday interactions. Add SO2/O3/AOD only if Agent B can source them. Ablate groups, don't add all at once.
5. **BLH gap and PM10/CO/NO2 drift.** Either fill BLH 2024-01 to 07 from another archive (document provenance) or train a BLH-free variant and compare; do not let 47 % of F1 rows carry NaN structurally. Test dropping PM10/NO2/CO (their relation to PM2.5 changed at the upgrade) or using only rolling ratios.
6. **CAMS regime handling.** Keep pre-upgrade rows (removing them hurt in all 18 cells) but test sample-weights (0.3-1.0 for pre) and a 'post' flag only as a training-time weight, not a feature (constant at test). Report fold results with and without, as C3.
7. **Evaluation.** Use bootstrap blocks >= 24 h (residual ACF 0.35-0.43 at 6 h, ~0 at 24 h). Report decile bias, hour-of-day bias (KRW night underprediction) and per-fold results alongside MAE. Keep persistence as a reference; Tw F4 is worse than persistence so do not tune Tw first.
8. **Cheap wins to try first:** XGB depth 3-4 with early stopping on val; RF msl 10-20; 25-50 % most-recent-data window as a tunable (flat learning curves show recency can match full history).
