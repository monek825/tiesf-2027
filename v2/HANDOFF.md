# HANDOFF V2: extreme events and physical consistency

The V1 results (`outputs/HANDOFF.md`) are unchanged and still valid. This file adds the follow-up experiment.

All V2 numbers are **exploratory**, because the 2025–26 test period had already been examined in V1. Details: `v2/outputs/extreme/EXTREME_RESULTS.md`; all tables: `v2/outputs/extreme/CONSOLIDATED.md`.

## The question
Does adding physical knowledge to AI make PM2.5 forecasts more reliable and more physically sensible during extreme pollution events, even if average accuracy is similar?

## The answer, in one line
**No clear evidence.**
- Physics-guided XGBoost matched conventional XGBoost on average.
- Its extreme-event performance was slightly better in Jakarta and worse in Karawang.
- On the rain test it was *less* consistent with expected physics.
- Training the models to focus on extremes mattered far more than adding physics.

## Key numbers (12-hour forecasts; Jakarta | Karawang)
| | Conventional XGBoost | Physics-feature XGBoost | Physics-constrained XGBoost | Random Forest |
|---|---|---|---|---|
| Average error (MAE, µg/m³) | 13.84 \| 19.96 | 13.78 \| 19.83 | 13.69 \| 19.72 | 13.75 \| 19.82 |
| Error during surges (MAE) | 37.9 \| 34.9 | 37.4 \| 36.7 | 37.5 \| 36.1 | 37.0 \| 33.6 |
| Surges missed (%) | 98.9 \| 46.5 | 98.7 \| 50.4 | 99.2 \| 48.4 | 99.0 \| 42.9 |
| Surges missed, extreme-weighted training (%) | 82.1 \| 26.2 | 83.6 \| 27.1 | 84.0 \| 27.9 | 95.6 \| 30.2 |
| Rain test: forecasts that *rose* when 5 mm/h rain was added (both sites) | 1.6 % | 7.9 % | 4.8 % | 0.0 % |
| Wind test (wind ×1.5) violations | 0.9 % | 1.5 % | 0.9 % | 0.3 % |
| Boundary-layer test (BLH ×1.5) violations | 3.7 % | 4.3 % | 3.4 % | 0.9 % |
| Inversion test (+1 K) violations | 0.3 % | 1.0 % | 0.3 % | 0.1 % |

What the table shows:
- A "surge" is a 12-hour rise larger than 90 % of the rises in the training data.
- Each test set comes from an objective, evenly spaced sample of test times: 126 cases for rain, 339 for wind, 328 for the boundary layer and 700 for the inversion test. A fixed set of 33 cases per site and test gives the same picture.
- Statistical checks (block bootstrap):
  - In Jakarta, physics features reduced surge error by 0.51 µg/m³ (95 % CI 0.08–0.94).
  - In Karawang, they increased it by 1.75 µg/m³ (1.04–2.36) and missed 3.8 % more surges.
  - With extreme-weighted training, none of these physics effects were significant.

## Ready-to-use paper text
> **Methods (extreme-event experiment).**
> - We compared conventional XGBoost (177 meteorological, chemical, upwind and calendar inputs) with two physics-guided variants:
>   - physics-feature XGBoost, adding 24 mechanistic features for wet scavenging, dispersion/advection, atmospheric stability and aerosol humidity effects;
>   - physics-constrained XGBoost, which additionally enforces monotonic relationships for the scavenging, ventilation, advection, stability and persistence terms.
> - Random Forest, multiple linear regression and persistence served as benchmarks.
> - All XGBoost models shared hyperparameters. Tree counts were selected by early stopping on an inner validation window inside each training period.
> - Each model was trained with both a standard and an extreme-weighted loss.
> - Forecasts 12 h and 24 h ahead were evaluated with four rolling-origin folds (2025–2026) and a 48-h embargo.
> - Extreme surges and high-concentration events were defined as exceeding the 90th percentile of training-period 12-h increases and concentrations, respectively.
> - Physical consistency was assessed with controlled perturbation tests. We added rain, increased wind speed or boundary-layer height, or strengthened stability before the forecast origin, rebuilt all dependent inputs, and counted forecasts that moved opposite to the physically expected direction.
>
> **Results.**
> - Mean accuracy was nearly identical across models: 12-h MAE 13.7–13.8 µg/m³ in Jakarta and 19.7–20.0 µg/m³ in Karawang.
> - Physics-guided models did not consistently improve extreme-event forecasting.
>   - In Jakarta, physics features reduced surge MAE by 0.5 µg/m³ (95 % CI 0.1–0.9).
>   - In Karawang, they increased it by 1.7 µg/m³ (1.0–2.4).
>   - All standard models missed most Jakarta surges (≈99 %).
> - Extreme-weighted training had a much larger effect than physics: missed Jakarta surges fell to 82–84 % and surge MAE dropped by ≈10 µg/m³.
> - In perturbation tests, adding 5 mm/h of rain raised the forecast in 7.9 % of cases for physics-feature XGBoost and 4.8 % for the constrained model, versus 1.6 % for conventional XGBoost.
> - Wind, boundary-layer and stability tests showed low violation rates (≤4.3 %) for all models.
> - In the training data, CAMS-modelled PM2.5 did not decrease after heavy ERA5 rainfall. This suggests that the models reproduced the data rather than textbook scavenging.
>
> **Conclusion.**
> - Physical knowledge did not, in this dataset, make AI forecasts of modelled PM2.5 more reliable during extremes.
> - How the model is trained, especially weighting rare events, mattered more.
> - Testing physical consistency revealed a mismatch between the reference data and expected physics. That mismatch is itself an important caution for physics-guided AI built on reanalysis and model products.

## Things NOT to claim
- That physics-guided AI is better at extremes.
- That the models are "physically correct" because violation rates are low. The tests are what-if checks, not real-world proof.
- That rain cleans the air in this dataset. The CAMS reference does not show that after ERA5 rain.
- That these are final, independent results. They are exploratory.

## Figures
- `v2/outputs/extreme/fig_surge_episodes_JKT_h12.png` and `..._KRW_h12.png`: the 3 biggest surges, objectively chosen.
- `fig_miss_falsealarm.png`
- `fig_response_wet.png`, `fig_response_dispersion.png`, `fig_response_stability.png`

## How to rerun
1. Models: `bash v2/run_extreme.sh` (~17 min).
2. Consistency tests: `.venv/bin/python -m v2.src.consistency` (~1 min).
3. Combined table: `.venv/bin/python -m v2.src.consolidate`.
