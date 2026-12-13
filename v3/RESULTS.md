# V3: extreme events, compound hazards and hard physical constraints (EXPLORATORY)

The test period (2025–26) was already examined in V1 and V2, so every number here is exploratory. V1 and V2 are unchanged. V3 reuses V2's data, features, folds, embargo, hyperparameters, saved XA/XB/XC models and predictions, and perturbation protocol. The V2 baseline reproduces exactly: XA 12-h surge MAE is 37.9 | 34.9.

- Full table: `outputs/CONSOLIDATED_V3.md`.
- Significance tests: `outputs/bootstrap_v3.csv` (paired bootstrap with 7-day blocks).
- Rerun: `bash v3/run_v3.sh`.

## What is new
- **Wet-bulb temperature (Tw).** The reference value is the Open-Meteo `wet_bulb_temperature_2m`, which is Stull (2011) applied to T and RH. Two forecasting systems use the same features, rows and training budget:
  - **CONV:** three independent XGBoost models, one each for Tw, T and Td.
  - **PGML-hard:** XGBoost models for T and for the dew-point depression, followed by a physical component. The depression is forced to be ≥ 0, Tw is computed with Stull from T and Td, and Tw is then limited to the range [Td, T]. Thermodynamic consistency therefore holds **by construction**.
- **PM2.5 PGML-hard (XH).** Every input that a controlled change in rain, wind, boundary-layer height (BLH) or upper-air temperature can alter carries a hard monotone constraint with the textbook "all else equal" sign:
  - rain lowers PM2.5 (scavenging);
  - stronger wind or a higher ventilation coefficient lowers it (dispersion);
  - a higher BLH lowers it (more mixing volume);
  - warmer air at 925 hPa, or an inversion, raises it.

  Inputs whose direction is not physically fixed (u/v wind components, BLH tendency) were removed. `constraint_coverage.csv` confirms that every input changed by each test is covered.
- **Event definitions.** Thresholds come from training data only, per fold:
  - surge: a rise larger than the 90th percentile of positive training rises;
  - high level: above the 90th percentile of training levels;
  - fixed hazard: PM2.5 ≥ 125.5 µg/m³ (the EPA 2024 "very unhealthy" level, applied hourly), Tw ≥ 26 °C;
  - compound event: a PM2.5 surge and a Tw surge at the same forecast start time. A compound event counts as detected only if both surges are forecast.

## Findings (Jakarta | Karawang)
1. **Zero violations by construction, distinct from forecasting skill.**
   - PGML-hard had 0 % violations of the defined constraints for PM2.5 and for Tw. This is guaranteed by the model structure; it is not an empirical result.
   - The conventional models had 0.5–5.2 % perturbation violations for PM2.5 and 1.5–6.4 % thermodynamic violations for Tw. Most of the Tw violations broke the Tw = f(T, Td) relationship (more than 0.5 K off) or had Tw < Td.
2. **Cost in accuracy.**
   - **PM2.5:** no significant loss in overall MAE in any of the 8 site/horizon/loss cells. In 2 cells (24 h, extreme-weighted loss) PGML-hard was slightly better: −0.31 and −0.20 µg/m³.
   - **Tw:** a small but significant loss. Overall MAE was +0.02 to +0.05 °C worse, against a typical error of 0.46–0.51 °C.
3. **Extremes: mixed and site-dependent, with no consistent advantage.**
   - **PM2.5 surges, PGML-hard minus CONV:**

     | Case | Change in surge misses | Change in surge MAE |
     |---|---|---|
     | Jakarta, 12 h, standard loss | −2.3 points (significant) | not significant |
     | Karawang, 12 h, standard loss | +3.8 points (significant, worse) | +1.2 µg/m³ (worse) |
     | Karawang, 24 h, extreme-weighted loss | −4.2 points | −1.4 µg/m³ |

     This repeats V2's pattern of results that differ by site.
   - **Tw surges at 24 h:** PGML-hard missed 5.7–10.7 points fewer surges, which was significant in 3 of 4 cells. It also had lower surge MAE with the standard loss. However, it raised 1.2–2.8 times as many false alarms (for example 130 → 281 at Jakarta).
   - **Tw surges at 12 h:** no significant difference.
   - **Fixed-level PM2.5 hazard (≥ 125.5):** every model missed all 134 Jakarta cases. In Karawang, models missed 25–60 %.
   - **Fixed-level Tw hazard (≥ 26 °C):** PGML-hard missed fewer cases (for example 88 → 79 % at Jakarta, 12 h, standard loss). This is an exploratory result and was not bootstrapped.
4. **Compound hazards were not forecastable by any model (negative result).**
   - At 12 h there is only **1** compound event per site, so the 12-h rates are uninformative.
   - At 24 h there are 90 | 111 events. Both systems missed ≥ 94.6 % of them, and the PGML vs CONV difference was not significant.
5. **Extreme-weighted training mattered more than physics.** This was already found in V2 and holds again.
6. **Rain is not treated as a violation.**
   - In 17,164 test cases, PM2.5 rose even though ≥ 2 mm of rain fell before the target time. These are recorded in `observed_rain_rises_not_violations.csv` and are not counted as violations.
   - 91 % of them coincide with at least one mechanism that can raise PM2.5 despite rain. That attribution is weak, because stagnant wind alone covers 87 % of cases.
   - Violations are counted only in controlled what-if tests in which only rain is added.

## Answer to the research question
- **PGML can reach zero violations of explicitly defined constraints:**
  - For PM2.5, this comes without a measurable loss in accuracy.
  - For Tw, it costs about 0.03 °C of mean error.
- **It does not produce a consistent improvement on extreme events**, and neither approach can forecast compound PM2.5 and Tw surges.
- Zero violations is a property of how the model is built. It is not evidence of better forecasts.

## Outputs (`v3/outputs/`)
- **Tables:**
  - `CONSOLIDATED_V3.md` and `.csv`;
  - `metrics_v3.csv`, `metrics_compound.csv`, `bootstrap_v3.csv`;
  - `perturbation_summary.csv`, `constraint_coverage.csv`, `thresholds_tw.csv`.
- **Logs:**
  - `inconsistency_log.csv`: perturbation violations with full context;
  - `inconsistency_log_thermo.csv`: thermodynamic violations;
  - `observed_rain_rises_not_violations.csv`: informational only.
- **Figures:**
  - `fig_v3_extreme_mae.png`;
  - `fig_v3_miss_vs_false_alarm.png`;
  - `fig_v3_violations.png`;
  - `fig_v3_compound_episodes.png`.
