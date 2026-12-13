# Scientific Audit (lead reviewer, 2026-12-13)

**Verdict:** the experiment is valid for its stated scope: 24-h forecasting of *modelled* PM2.5 and reanalysis wet-bulb temperature at two grid points.
- I found no leakage, misalignment or unfair-comparison errors.
- One data-provenance problem (the CAMS upgrade discontinuity) was discovered during the audit. It changes how the Jakarta-vs-Karawang contrast must be interpreted. It does **not** invalidate the model comparison.

| # | Check | How verified | Result |
|---|---|---|---|
| 1 | Data provenance | The sub-agent re-downloaded 4 windows from Open-Meteo `archive-api` (elevation=10) and the AQ API (`docs/DATA_AUDIT.md`) | ✅ Weather matches exactly (max diff 0.0). JKT PM2.5 matches exactly. Only the JKT AQ file was re-fetched; the KRW AQ file is assumed to have the same source |
| 2 | Coverage | Timestamps parsed, diff = 1 h everywhere | ✅ 26,328 h per file, 2023-12-12 00:00 → 2026-12-12 23:00, no gaps or duplicates. Only BLH is missing (2024-01-01 07:00 → 2024-07-01 06:00, upstream gap, not imputed) |
| 3 | PM2.5 nature | Open-Meteo AQ documentation and the 3-hourly curvature test | ✅ CAMS global model, ~0.4°. Labelled "CAMS-modelled / reference" everywhere |
| 4 | Data stationarity | Lead inspected monthly and daily series | ⚠️ **Step change at Karawang on 12 Nov 2024** (PM2.5 21→234, NO₂ 5→95 µg/m³ within ~12 h). It coincides with the CAMS global upgrade of 12 Nov 2024 (ECMWF/Hygeos announcements); Jakarta shows no jump. KRW/JKT PM2.5 ratio: 0.99 (2024) → 1.60 (2025–26). Disclosed in RESULTS §8 and LIMITATIONS 2. Exact cause not confirmed |
| 5 | Wet-bulb anomalies | Raw T/RH inspected at the worst-error hours | ✅ Tw ≈ 18.5 °C on 26 Jul 2026 comes from T 25.6 °C with RH 50 % (a dry-air episode). This is physically consistent and not a data error |
| 6 | Hourly reindex before lags | Code review of `src/data.py` and `src/features.py` | ✅ |
| 7 | Horizon exactly t+24 | Test 1 (`tests/test_leakage.py`); lead check that `target_time − origin_time = 24 h` for all 272,640 rows; lead check that KRW y_true equals the raw CSV value at target_time | ✅ |
| 8 | No future inputs (incl. wet-bulb circularity) | Future-perturbation test (raw data altered after τ; all common and physics features ≤ τ unchanged); code review: only `shift(k ≥ 0)` and trailing `rolling(min_periods=window)`; targets excluded from the feature lists | ✅ |
| 9 | No target interpolation, no bfill, no centred windows | Code review and Test 5 | ✅ |
| 10 | Embargo | `validation.py` asserts that the last training label ≤ test start − 48 h; Test 3. The effective gap from the last training *origin* is 72 h | ✅ |
| 11 | Identical eval samples | Assertion in `run_pipeline.py`; n = 17,040 for every model per site × target | ✅ |
| 12 | Fair M3 vs M4 | Same `XGB_PARAMS`, seed and rows; M4 = M3 features plus 14 physics columns; no tuning anywhere | ✅ |
| 13 | Test set never used for tuning | Hyperparameters fixed in `config.py` before any run; no early stopping | ✅ |
| 14 | Physics equations and units | Stull coefficients checked against Brimicombe et al. 2023; Stull(20 °C, 50 %) = 13.7 °C. FAO-56 Tetens checked; VPD(30 °C, 50 %) = 2.12 kPa. Open-Meteo Tw and VPD reproduced to 0.05 °C and 0.01 kPa. Wind converted km/h → m/s before VC and the 3.2 m/s threshold. Scavenging A and B confirmed (NAME via MRI-JMA TR 76); the s⁻¹ × 3600 s conversion was checked. RH clipped to [5, 99] for Stull | ✅ Stagnation and scavenging are labelled empirical proxies |
| 15 | Metrics agree with predictions | Lead recomputed MAE/RMSE/R² from `predictions.csv` independently, and the values match `metrics.csv`; `tests/test_evaluate.py` recomputes all groups | ✅ |
| 16 | Figures agree with metrics | Lead inspected fig1, fig2 and the KRW event figure; bar heights match the tables. Figures are generated from the CSVs, with no hard-coded numbers | ✅ |
| 17 | Objective event selection | The event window is centred on the maximum reference value in the test set; the worst errors are the top-3 \|error\| at least 24 h apart | ✅ |
| 18 | Conclusions | RESULTS, LIMITATIONS and HANDOFF reviewed against the claims policy | ✅ No UHI claim, no SHAP causality, no "observed PM2.5". The negative and null physics results are reported. The F4 failure, where ML is worse than persistence for Tw, is reported |
| 19 | Reproducibility | `run.sh` (tests → pipeline → evaluate → figures); seed 42; raw sha256 logged | ✅ A full rerun determinism check is recorded in `outputs/rerun_check.txt` |

## Issues found and how they were handled
1. **RH = 100 % at 4 KRW hours** fell outside Stull's validity range. RH was clipped to [5, 99] and the pipeline rerun before final results.
2. **The CAMS upgrade discontinuity** was discovered after the main run.
   - We did not truncate the data, because the experiment design was fixed in advance and changing it after seeing results would be data dredging.
   - Instead it is disclosed and its consequences are listed (contrast between sites, train/test conditions at KRW, the KRW P95 threshold).
   - Recommended follow-up, labelled as a sensitivity analysis: rerun using only data after 2024-11-13.
3. **Near-duplicate physics features.** Open-Meteo's Tw and VPD columns are Stull and Tetens of the same T and RH.
   - This is why M4 gains nothing for Tw. It is disclosed rather than "fixed", because removing features after seeing results would bias the comparison.
4. **The stagnation flag is almost constant** (82 % of hours). The continuous forms (stagnant-hour count, ventilation coefficient) carry what information there is. This is disclosed.

## Claims that are supported
- ML (RF, XGB, physics-XGB) beats persistence for 24-h forecasting of CAMS PM2.5 and reanalysis Tw, both pooled and in most folds.
- RF is the most accurate of the models tested under fixed, untuned hyperparameters.
- Adding the four physics feature groups to XGBoost gives no general gain. The only statistically supported gain is small (+1.2 %, Karawang PM2.5, mainly in the rainy season).
- Regression models under-predict rare peaks and are not adequate as extreme-event detectors.

## Claims that are NOT supported
- An urban heat island between Jakarta and Karawang.
- That Karawang has 38 % more real PM2.5 than Jakarta.
- That physics-informed ML outperforms standard ML.
- Heatwave early-warning capability.
- Any causal claim based on SHAP.
- Any statement about measured, sensor-level air quality.
