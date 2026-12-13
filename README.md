# Forecasting Humid Heat and PM2.5 in Jakarta and Karawang 24 Hours Ahead: Do Physics-Informed Features Help?

TIESF 2027 science-fair project. Hourly data, December 2023 to December 2026, two sites in Indonesia.

## Summary
We forecast two things 24 hours ahead at two sites: PM2.5 (fine air pollution) and wet-bulb temperature (humid heat). We compared four models: persistence (copy yesterday), Random Forest, XGBoost, and XGBoost with four physics-based features (Stull wet-bulb, vapour pressure deficit, wind stagnation, rain scavenging). We tested with rolling-origin validation and a 48-hour embargo, and a test that checks no future data leaks in.

Honest headline:
- **Random Forest was the most accurate model** in all four site-and-target combinations.
- **Physics-informed XGBoost gave no meaningful general gain.** The only statistically supported gain was +1.2 % for Karawang PM2.5, mostly in the rainy season (preliminary).
- **ML beats persistence on average** (PM2.5 MAE 8-14 % lower, wet-bulb 5-9 % lower) **but misses extremes**: it almost never predicts rare high-pollution or high-wet-bulb hours.
- **PM2.5 here is CAMS-modelled, not sensor-measured.** The study forecasts a model's output, not street-level air.

## Data
Open-Meteo exports (weather = ERA5-based reanalysis; PM2.5 and gases = CAMS model). Each site has one weather CSV and one air-quality CSV in the project root.

| Site | Weather CSV | Air-quality CSV |
|---|---|---|
| Jakarta | `open-meteo-6.15S106.84E10m.csv` | `open-meteo-6.20S106.80E10m.csv` |
| Karawang | `open-meteo-6.29S107.25E15m.csv` | `open-meteo-6.30S107.30E15m.csv` |

26,328 hourly rows per site (local time WIB, UTC+7). The raw CSVs are never modified.

## Setup
```bash
python3.13 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn xgboost shap matplotlib pytest holidays
brew install libomp     # macOS only; XGBoost needs it
```

## Run everything
```bash
bash run.sh
```
Steps: (1) run the automated tests (`pytest tests`), (2) run the pipeline (`src.run_pipeline`: features, 4 folds, 4 models, predictions), (3) evaluate (`src.evaluate`: metrics, bootstrap, extreme events), (4) make figures and SHAP plots (`src.figures`).
Runtime: about 5 minutes on a laptop CPU (measured: 302 s).

## Directory map
`src/`
- `config.py`: paths, constants, folds, fixed hyperparameters
- `data.py`: loads and merges weather + air-quality CSVs on a complete hourly index
- `physics.py`: the physics formulas (Stull wet-bulb, VPD, ventilation, scavenging)
- `features.py`: targets and trailing-only features
- `validation.py`: expanding-window folds with 48 h embargo
- `models.py`: M1 persistence, M2 Random Forest, M3 XGBoost, M4 physics-XGBoost
- `run_pipeline.py`: trains all folds x sites x targets, writes predictions
- `evaluate.py`: MAE/RMSE/R2, block bootstrap, worst errors, extreme-event scores
- `figures.py`: figures and SHAP plots

`tests/`
- `test_leakage.py`: target alignment, future-perturbation, embargo, no interpolation, physics units
- `test_evaluate.py`: metrics recomputed from predictions match the tables

`outputs/`
- `METHODOLOGY.md`, `RESULTS.md`, `LIMITATIONS.md`: the write-up
- `metrics.csv`, `fold_metrics.csv`, `seasonal_metrics.csv`: accuracy tables
- `improvement_m4_vs_m3.csv`: physics vs standard XGBoost, with bootstrap CI
- `extreme_detection.csv`, `thresholds.csv`: extreme-event scores and their thresholds
- `worst_errors.csv`: largest forecast errors
- `predictions.csv`: every forecast from every model
- `shap_importance.csv`, `shap_physics_share.csv`: SHAP summaries
- `figures/`: all plots
- `run_log.txt`: run log with SHA-256 of the raw CSVs
- `rerun_check.txt`: reproducibility check result

`docs/`: `DATA_AUDIT.md` (data checks), `PHYSICS_LITERATURE.md` (sources for each formula).
Also in root: `EXPERIMENT_PLAN.md`, `PROGRESS.md`, `DEFENSE_GUIDE.md` (presentation guide).

## Where to read more
- Methods: `outputs/METHODOLOGY.md`
- Results: `outputs/RESULTS.md`
- Limitations: `outputs/LIMITATIONS.md`
- Scientific audit: `SCIENTIFIC_AUDIT.md`
- Handoff notes: `outputs/HANDOFF.md`
- Presenting to judges: `DEFENSE_GUIDE.md`

## Reproducibility
Random seed 42 everywhere. Hyperparameters were fixed before the experiment and never tuned on test data. The pipeline is deterministic: `rerun_check.txt` records a full re-run compared with the earlier results. The SHA-256 hash of each raw CSV is written to `outputs/run_log.txt` on every run.

## AI-use disclosure
The code and analysis were produced with AI assistance (Claude) under student direction. All results are computed from real data and checked by automated tests.

## V2 / Phase 3 (extreme events + physical consistency) — exploratory
- Plans: `v2/V2_PLAN.md`, `v2/EXTREME_PLAN.md` (with amendments). Results: `v2/outputs/extreme/EXTREME_RESULTS.md`, `CONSOLIDATED.md`. Team summary: `v2/HANDOFF.md`.
- Re-run: `bash v2/run_extreme.sh` (~17 min; retrains all V2 models incl. RF joblibs that are not committed) → `.venv/bin/python -m v2.src.consistency` (~1 min) → `.venv/bin/python -m v2.src.consolidate`.
- Committed V2 predictions are gzipped: `gunzip -k v2/outputs/extreme/predictions.csv.gz` (only needed to re-evaluate without retraining).
- Re-download V2 raw data (already committed): `.venv/bin/python v2/src/fetch_data.py` (idempotent; see `v2/data/PROVENANCE.md`).

## Install (exact versions)
`python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt` (exact lock: `requirements-lock.txt`). macOS: `brew install libomp` for XGBoost.

## Data licences / redistribution
- Open-Meteo API data (root CSVs, `v2/data/raw/*`): CC BY 4.0 — redistributable with attribution "Weather/air-quality data by Open-Meteo.com".
- Underlying sources: ERA5 / ECMWF IFS and CAMS global (Copernicus licence — free use and redistribution with attribution: "Contains modified Copernicus Atmosphere Monitoring Service / Climate Change Service information 2023–2026").
- US Embassy Jakarta PM2.5 (`v2/data/raw/groundobs/`): US Department of State AirNow historical files, public; provisional, unvalidated data.
- Research PDFs, guidebooks and regulations are NOT committed (copyright). Citations/DOIs: `docs/PHYSICS_LITERATURE.md`, `v2/docs/LITERATURE_REVIEW.md`.
- Private group chat export is excluded (personal data).
