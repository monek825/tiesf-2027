# V2 Plan: deep atmospheric research and expanded ML (lead-approved 2026-12-13)

V1 (root `src/`, `outputs/`, docs) is FROZEN. Never edit it. V2 lives only in `v2/`. Shared env: `../.venv`.

## Scientific stance
- V1 test period results (Jan 2025–Dec 2026, JKT/KRW) are known. All V2 work on that period is **EXPLORATORY**.
- Confirmatory evidence is limited to the pre-registered tests below. Config is frozen before they run, and they run exactly once.
- Fundamental caveat for any rain↔PM2.5 analysis: CAMS PM2.5 is produced with CAMS/IFS's own forecast meteorology and wet-deposition scheme, while rain comes from ERA5. Relationships therefore describe **model-vs-reanalysis behaviour**, not the real atmosphere, unless confirmed with ground observations.

## Pre-registered confirmatory tests (written before any V2 result exists)
| ID | Test | Data | Frozen config | Primary metric |
|---|---|---|---|---|
| C1 | Spatial hold-out sites: never used for feature design, tuning or model selection | Cilegon industrial coast (−6.02, 106.05) and Bogor (−6.60, 106.80); same Open-Meteo sources and period | Final V2 feature set and hyperparameters chosen on JKT/KRW | 24 h PM2.5 MAE: final physics-informed model vs same model without physics groups, and vs V1-style M2 |
| C2 | Ground truth (if obtainable) | Independent PM2.5 monitor(s), e.g. US Embassy Jakarta (AirNow/DOS), KLHK ISPU | Same frozen config, retrained with the observed series as target where coverage allows | MAE vs persistence; correlation of CAMS with observations |
| C3 | Post-upgrade sensitivity | All data with origin ≥ 2024-11-13 00:00 only (removes the CAMS discontinuity) | Same | Does the M4-vs-M3 conclusion change? |

## Workstreams
| Agent | Model | Owns | Output |
|---|---|---|---|
| A: atmospheric physics research | sonnet | `v2/docs/LITERATURE_REVIEW.md`, `v2/docs/RESEARCH_MATRIX.md` (csv twin), `v2/docs/CAMS_UPGRADE.md` | verified citations, mechanisms, equations, thresholds, standards |
| B: data acquisition and provenance | sonnet | `v2/data/raw/`, `v2/data/PROVENANCE.md`, `v2/src/fetch_data.py` | additional hourly variables, archived forecasts, confirmatory sites, ground observations |
| C: V1 audit | sonnet | `v2/docs/V1_AUDIT.md`, `v2/src/audit_v1.py`, `v2/outputs/v1_audit/` | exact V1 inputs, learning curves, train-vs-test error, residual diagnostics |
| D: V2 pipeline (after A/B/C) | sonnet | `v2/src/` (pipeline modules), `v2/tests/` | expanded models, ablation, horizons, tuning, forecast inputs |
| E: rain-event analysis | sonnet | `v2/src/rain_events.py`, `v2/outputs/rain/` | event table, response heatmap, recovery curves, probabilities |
| F: warning, extremes, hybrid | sonnet | `v2/src/warning.py`, `v2/src/hybrid.py`, `v2/outputs/warning/` | quantile and weighted models, probabilistic warning, mass-balance hybrid |

## Non-negotiable safeguards (V1 rules carry over)
- Hourly reindex before lags. Trailing-only features. No bfill, interpolation of targets, or centred windows.
- Forecast-origin information only. Actual future meteorology is allowed only in an explicitly labelled DIAGNOSTIC ("oracle") run, never in operational models.
- Archived NWP forecasts are allowed only if issue time + publication latency (≥ 6 h assumed unless documented) ≤ origin.
- Rolling-origin folds identical to V1 (F1–F4), 48 h label embargo, identical eval rows across compared models.
- Hyperparameter tuning only on an inner validation window inside each training set (the last 90 days before the embargo), never on the test fold.
- WHO 2021 PM2.5 guideline = 15 µg/m³ as a 24-h mean (5 µg/m³ annual). Indonesian standard (PP 22/2021): 55 µg/m³ as a 24-h mean (verify). Any hourly comparison must say so, or use a 24-h rolling mean.
- Warning outputs are probabilities of meeting a benchmark, never safety or medical advice.
