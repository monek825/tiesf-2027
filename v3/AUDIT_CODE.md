# V3 code audit (read-only; no model retrained)

Checks run on saved outputs only (row-set equality across all pred files, truth-triple consistency, RH/Stull reproduction, perturbation summary).

## 1. Future leakage: PASS
- PM features come from V2 `xfeatures.build` (`v2/src/xfeatures.py:46-117`): only `shift(k>=0)` and trailing rolling; `y = pm.shift(-h)` is the sole negative shift. Calendar features describe the target time, which is known in advance.
- Tw features (`v3/src/train.py:49-59`) are the V2 CONV list minus PM/ring/spot variables, plus `tw_lag{0..48}` (`shift(k>=0)`) and trailing `tw_mean24` / `tw_max24`. Targets `y_tw`, `y_t`, `y_td` are `shift(-h)` on a complete hourly index, so they are exactly t+h. No target-time weather is used as input.
- T and Td at the origin are legitimate inputs; this is persistence-style nowcasting, not NWP-driven.

## 2. Embargo and folds: PASS
- PM: `xtrain.fold_masks` is reused (train label time <= test_start - 48 h). Tw (`train.py:70-74`) uses the identical rule.
- Inner validation: `M.inner_split` is reused in both (`train.py:35, 71`): the last 90 days, with inner train ending 48 h before it.
- Thresholds use only training rows. Tw thresholds in `evaluate.py:46-51` use the same mask as `train.py`.

## 3. Identical evaluation rows: PASS
- `evaluate.py:33-36` asserts the origin sets of P, XA, XB, XC and XH are equal per site x horizon x fold x objective. Note it covers `P/XA/XB/XC/XH` only; RF and MLR rows are not in `load_pm`.
- I verified directly: for every site x horizon x fold, the origin sets of XA, XB, XC, RF and XH are equal (e.g. JKT 12 F1 = 4344).
- Tw: CONV and PGML sets are equal, and equal to the PM sets (overlap = full), so the compound merge drops nothing. No NaN predictions in any pred file.

## 4. Extreme thresholds and compound events: PASS
- PM surge thr = P90 of positive training deltas, high thr = P90 of training levels (`xtrain.thresholds`, via V2 predictions.csv). Tw uses `common.thresholds` (`common.py:88-93`) on training rows only. Fixed hazards are 125.5 and 26.0 (`common.py:21`).
- Compound (`evaluate.py:105-106`): obs = PM surge AND Tw surge at the same origin. Pred = both forecast surges (`&`). Detected only if both are forecast: confirmed.
- Pairing is same-system: XA with TW_CONV, XH with TW_PGML.
- CONCERN (minor): the 12-h rate rests on 1 event per site (stated in RESULTS). No multiplicity correction across about 100 bootstrap cells; treat "significant" as exploratory.

## 5. Training-budget parity: CONCERN (documentation, not a bug)
- XH and PGML-Tw both use `xgb_fit` (`train.py:17-25`): `XGB_FIXED`, early stopping 50 (max 1500) on the inner val, refit at best_iter+1, and std/wext weights (1 + 4 x 1[y > P90]). This matches V2 `M.fit`.
- Tw-CONV vs PGML: identical features, rows and budget.
- Asymmetries to state:
  - CONV trains 3 models (Tw, T, Td); PGML trains 2 (T, dep). Each model gets its own early stopping.
  - For the T, Td and dep targets, wext weights are keyed to the Tw P90 (`train.py:75`). This is the same for both systems, so it is fair, but it is not "extreme-weighted for T".
  - PGML-Tw never trains on the Tw target.

## 6. XH constraints (PM2.5): CONCERN (FAIL for the universal-sign claims)
56 of 176 columns are constrained (`common.py:MONO_RULES`, `JKT_h12_XH_features.json`). All lags are constrained, not only the tested ones.

| Group | Sign | Literature verdict (`LITERATURE_REVIEW.md` L110-134) |
|---|---|---|
| `precipitation_lag0..24`, `precipitation_sum24`, `rain_now/max3/max6/acc3-24/spell` | -1 | UNJUSTIFIED as universal. Light rain raises PM (Liu 2020, Chen 2025); fine-PM Λ is tiny; the lit says 2 mm/h is the weakest or reversed regime. |
| `washout6/24` | +1 | Weakly justified (the lit's own verdict) |
| `hours_since_rain` | +1 | Same rain-sign problem (rebound and air-mass change) |
| `wind_speed_10m/100m_lag*`, `wind_speed_10m_mean24`, `wind_gusts_10m_lag*` | -1 | UNJUSTIFIED as universal. Upwind transport, sea-breeze recirculation, and dust or resuspension (CAMS gusts raise coarse PM) all contradict it. |
| `vc`, `vc_mean6` | -1 | Justified only as a conditional (the lit: weaker where upwind PM > local) |
| `boundary_layer_height_lag0..24`, `_mean24` (raw BLH) | -1 | UNJUSTIFIED. Residual-layer entrainment, fumigation of Karawang stacks, and BLH responding to PM. |
| `temperature_925hPa_lag0..24` (raw upper-air T) | +1 | UNJUSTIFIED. Raw T925 is also an air-mass or seasonal proxy, and the lit rates the inversion mechanism as night-time only. |
| `lapse_dt`, `inversion` | +1 | Weakly justified (night-time only) |
| `stagnant_h24` | +1 | Acceptable (conditional) |
| `adv` | +1 | Justified (continuity-equation sign) |

- Lags 6, 12 and 24 of rain, wind, BLH and T925 are constrained but never perturbed. They are imposed on text-book grounds only.
- A monotone constraint in XGBoost is global. It applies in sea-breeze, upwind > local and dust regimes, exactly where V2 flagged exceptions.
- REMOVED from XH: all `wind_u10/v10/u100/v100_lag*` (24 columns) and `blh_tend3` (`DROP_RULES`, `common.py:68`).
  - Wind direction sin/cos stay, unconstrained.
  - This is a confound. XH is NOT "XB features + constraints": it is XB minus 25 columns plus constraints (also, XC's `pm2_5_lag0 +1` is not carried over).
  - The bootstrap compares only XH vs XA (`evaluate.py:141`), and XA lacks all PHYS features. So "XH minus XA" mixes PHYS features, dropped u/v and constraints.
  - Dropping u/v also makes the wind test trivially clean, since XH cannot see them.
- Recommend a paired bootstrap XH vs XB, and an ablation (XB minus u/v, minus blh_tend3, unconstrained) to isolate the constraint cost.
- Rain signs: RESULTS finding 6 rightly says observed rain rises are not violations, but the constraint itself forbids them.

## 7. Tw physics: PASS (formula), CONCERN (wording)
- Stull coefficients (`common.py:29-31`) match `src/physics.py:9-16`: 0.151977, 8.313659, 1.676331, 0.00391838, 0.023101, 4.686035.
- Magnus (`common.py:21`: 6.1094, 17.625, 243.04) reproduces Open-Meteo RH from T and Td to a max of 0.8 % RH (mean 0.01). Stull on Open-Meteo T and RH reproduces `wet_bulb_temperature_2m` to a max of 0.19 K. Mean difference is negligible.
- The clamp Td <= Tw <= T is a true thermodynamic law (equality only at saturation). The Stull fit error near saturation is the only reason to clamp.
- Applying the same flags to the reference triple gives 0.0 % violations at both sites, so the flags are not an artefact of rounding.
- The identity flag `|Tw - Stull(T, Td)| > 0.5 K` (`common.py:57-59`) is partly an artefact. It compares three independently trained models, and it is the dominant CONV failure: 1.5-5.2 % identity vs 0.09-1.95 % bound (Tw<Td). Supersaturation and Tw>T are 0 %.
  - Its 0.5 K tolerance is about the size of the MAE (0.46-0.51 K), so it counts model noise rather than a physical error in any one forecast.
  - It is circular for PGML: the model uses the same `stull_tw` and `rh_from_t_td`, so 0 % is a tautology up to the clamp.
- Suggested wording: "Bound violations (Td>T, Tw>T, Tw<Td) break thermodynamic law. The identity mismatch measures disagreement between separately forecast variables, not a wrong forecast." Report the two separately.

## 8. Zero by construction labelling: PASS (minor)
- RESULTS.md finding 1 and the closing section say "by construction, not an empirical result". `CONSOLIDATED_V3.md` appends "(by construction)" to the XH PM and PGML Tw cells, and `fig_v3_violations.png` is titled "XH = 0 by construction".
- Risks: (a) the XH 0 % only holds for the five tests and eligible origins, so say "of the defined perturbations". (b) `perturbation_summary.csv` and the bootstrap tables carry no such tag. (c) The PGML Tw "identity 0.00" is tautological (item 7).

## 9. Perturbation protocol: PASS
- V3 reuses `K.SiteH`, `eligible_all`, `variant`, `flags_by_fold` and `add_violation` unchanged: the same caps, 49 h grid, eligibility rules and eps = max(1, 2 % of base). The test window is 3 h for rain and 6 h for the others.
- Coverage: `constraint_coverage.csv` has `by_construction = True` for all 20 XH rows. Every changed feature is constrained with a sign matching the change, checked by `K.by_construction` against the observed direction of change.
- B1 eligibility excludes upwind > local, so `adv <= 0` and x1.5 wind makes it more negative, consistent with +1.
- Empirical result: XH 0 violations of 6476 cases, max excess 0.0. For comparison XA 92, XB 198, XC 146.
- Because u/v are dropped, no unconstrained column moves in any XH test.

## 10. Other
- `thermo_flags` uses `np.minimum(td, t)` for the identity test. Fine.
- `observed_rain_rises` uses actual future rain, but only as an informational table, never as a model input.
- Persistence "P" rows are duplicated per objective for Tw (harmless).
- No leakage, timezone or NaN bug found. Nothing requires a rerun.
- Optional additions: XH vs XB bootstrap, and an ablation (item 6).
