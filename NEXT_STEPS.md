# NEXT_STEPS — instructions for the next Claude Code session

Read in this order: `PROGRESS.md` (state), `README.md` (setup/run), `SCIENTIFIC_AUDIT.md` (V1 verdict), `v2/EXTREME_PLAN.md` (V2 design + amendments), `v2/outputs/extreme/EXTREME_RESULTS.md` (V2 results).

## 0. Setup (≈5 min)
```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt   # macOS: brew install libomp
.venv/bin/python -m pytest -q tests v2/tests                            # expect all pass
```

## 1. Reproduce existing results (do before changing anything)
```bash
bash run.sh                                  # V1, ~5 min → outputs/ (must match committed metrics.csv; see outputs/rerun_check.txt)
bash v2/run_extreme.sh                       # V2 models, ~17 min → v2/outputs/extreme/ (recreates RF .joblib models, predictions.csv)
.venv/bin/python -m v2.src.consistency       # ~1 min, needs models from previous step
.venv/bin/python -m v2.src.consolidate       # rebuilds CONSOLIDATED.md
```
Compare regenerated `v2/outputs/extreme/metrics_overall.csv` and `consistency_summary.csv` against git (`git diff --stat`); differences beyond float noise = investigate before proceeding.

## 2. Rules that must not be broken
- V1 (root `src/`, `tests/`, `outputs/`) is FROZEN — never edit; new work goes in `v2/` (or a new `v3/`).
- No future leakage: trailing-only features, 48 h label embargo, identical eval rows, thresholds from training data only, no tuning on test folds.
- PM2.5 is CAMS-modelled ("reference"), never "observed". No UHI claim. SHAP ≠ causality. Report negative results.
- The 2025–26 test period has been inspected → any new result on it is EXPLORATORY.

## 3. Remaining tasks (priority order)
1. **Confirmatory test C1 (pre-registered, `v2/V2_PLAN.md`)**: run the frozen V2 extreme pipeline (same features/hyperparameters/objectives, no changes) on hold-out sites Cilegon (`CLG_*`) and Bogor (`BGR_*`) in `v2/data/raw/` — note: AQ files for CLG/BGR may be missing; fetch with `v2/src/fetch_data.py --sites ...` first (check `--help`). Run ONCE; report XB/XC vs XA.
2. **C2 ground truth**: `v2/data/raw/groundobs/` (US Embassy Jakarta Central to 2025-04, South to 2025-11). Compare CAMS vs observed PM2.5 (bias, correlation, hourly-label convention undocumented — test ±1 h), then evaluate whether model forecasts track observations.
3. **Shallow-inversion feature**: `v2/data/raw/{JKT,KRW}_hf_t2m.csv` (same product as plevels) → add `T1000hPa − T2m` to PHYS (T925−T1000 is never >0, so current inversion flag is constant). Treat as exploratory.
4. **Rain-event analysis + warning model** (V2_PLAN agents E/F, not started): event table, intensity-duration response heatmap, matched dry controls, probabilistic warning for 24-h-mean PM2.5 > 55 µg/m³ (PP 22/2021; WHO 15 is 24-h mean). Key caveat already found: CAMS PM after ERA5 rain is +4.4 (JKT) / +0.6 (KRW) µg/m³ vs matched dry hours.
5. Fairer 12 h baseline: "same hour yesterday" persistence (12 h persistence MAE 27/68 is unfair).
6. Update `DEFENSE_GUIDE.md` with V2 findings (V2 summary text is in `v2/HANDOFF.md`).

## 4. Known data issues
- CAMS IFS 49R1 upgrade 12 Nov 2024: regional PM2.5/NO2 step (×~2 at Karawang and neighbouring cells); 50R1 on 12 May 2026. `cams_cycle` flag exists in V2.
- BLH NaN 2024-01-01 07:00 → 2024-07-01 06:00 (upstream).
- NH3 100 % NaN (Europe-only); NO NaN before 2024-09-26.
- Previous-runs archived forecasts (`*_prev_*.csv`): day1 usable for valid ≤ origin+18 h (6 h latency rule) — not yet used in models.

## 5. Not in the repo (by design)
Research PDFs/guidebooks (copyright; re-download via DOIs in literature docs), private chat export, `.venv`, regenerable pickles and RF joblibs.
