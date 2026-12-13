# PROGRESS (compact, survives context loss)

Deadline: paper due 13 Dec 2026 23:59 (TIESF 2027). Spec: `EXPERIMENT_PLAN.md`. Env: `.venv` (python3.13; pandas 3.1, sklearn 1.10, xgboost 3.4, shap 0.54; needs `brew libomp`, installed).

## Done
- [lead] Chat export copied to `docs/whatsapp_export/_chat.txt`. Latest decisions: 4 models (persistence, RF, XGB, XGB+physics), targets PM2.5 + wet-bulb 24 h ahead, physics = wet-bulb, VPD, wind stagnation, rain scavenging; JKT vs KRW; 2023-12-12→2026-12-12; rolling-origin + 48 h gap; MAE/RMSE/R², rainy vs dry; 3 worst errors; figures + SHAP.
- [lead] Data check: 4 CSVs complete hourly, 26,328 rows, no gaps/dups; only BLH NaN (4,368 h). PM2.5 = CAMS modelled.
- [lead] Experiment plan written.

- [A, done] `docs/DATA_AUDIT.md`, `docs/PHYSICS_LITERATURE.md`, guidebooks in `docs/`. Weather = Open-Meteo ERA5 archive (exact match, elevation=10). PM2.5 = CAMS global 0.4°, likely 3-hourly interpolated. BLH NaN = 2024-01-01 07:00→2024-07-01 06:00 (upstream). OM wet-bulb = Stull (MAE 0.05 °C); OM VPD = Tetens (MAE 0.01 kPa) → lag-0 physics Tw/VPD redundant with common inputs (disclose). Stagnation U<3.2 in ~82% of hours → flag near-constant. PM>55.5 in 36% JKT / 50% KRW hours → P95 is real extreme. Tw max 27.9 °C → "upper-tail", not extreme heat. Scavenging A=8.4e-5, B=0.79 confirmed (NAME, via MRI-JMA TR76). No AI-use rule found in guidebook; disclose AI use. Paper: ≤12 pages, Arial 12, judged originality 30 / method 25 / impact 20.
- Amendment sent to B: clip RH to [5,99] in Stull.

- [B, done] `src/`, `tests/test_leakage.py` (8 pass), `run.sh`; pipeline 396 s; predictions.csv 272,640 rows; per fold n = 4344/4416/4344/3936.
- [lead] Code reviewed (features trailing-only, embargo correct). Metrics recomputed independently: match. Pooled MAE: JKT pm25 M1 16.32 / M2 14.31 / M3 15.04 / M4 15.09; KRW pm25 23.60/20.26/20.78/20.53; JKT wb 0.550/0.502/0.520/0.523; KRW wb 0.559/0.514/0.529/0.530. RF best everywhere; physics adds ~nothing (honest negative result).
- [lead] outputs/METHODOLOGY.md written.

- [C, done] evaluate.py, figures.py, test_evaluate.py (4 pass); all metric CSVs; 21 figures; SHAP.
- [lead] FOUND: CAMS upgrade 12 Nov 2024 → KRW PM2.5/NO2 step (ratio KRW/JKT 0.99 in 2024 → 1.60 after). Disclosed. Wet-bulb 18.5 °C drops = real dry-air episodes.
- [lead] Wrote outputs/RESULTS.md, LIMITATIONS.md, HANDOFF.md, SCIENTIFIC_AUDIT.md.

## Status: COMPLETE (2026-12-13)
- [D, done] DEFENSE_GUIDE.md, README.md; full rerun identical (max diff 3.6e-15), 12 tests pass, 302 s.

## Optional follow-up
- Sensitivity run on post-2024-11-13 data only.

# PHASE 2 (V2) — started 2026-12-13 evening, ~9 h budget
Plan + pre-registration: `v2/V2_PLAN.md` (confirmatory: C1 hold-out sites Cilegon/Bogor, C2 ground obs, C3 post-upgrade). V1 frozen.
- Wave 1 running: A literature/research matrix/CAMS upgrade (v2/docs), B data fetch (v2/data, v2/src/fetch_data.py), C V1 audit (v2/docs/V1_AUDIT.md, v2/outputs/v1_audit).
- Next: E rain-event analysis (can start on V1 data), D V2 pipeline after B, F warning/extremes/hybrid.

## Phase 2 status checkpoint (direction update received; no new optional experiments launched)
### Completed
- `v2/V2_PLAN.md`: V2 plan + pre-registered confirmatory tests (C1 hold-out Cilegon/Bogor, C2 ground obs, C3 post-upgrade).
- V1 fully preserved (root src/, tests/, outputs/, docs untouched in Phase 2).
### Active subagents (wave 1, allowed to finish; outputs only in their owned files)
- A (sonnet) atmospheric literature: written so far `v2/docs/LITERATURE_REVIEW.md`, `RESEARCH_MATRIX.md`, `research_matrix.csv`, `v2/docs/refs/*.pdf` (11 PDFs: WHO 2021 AQG, PP 22/2021, Permen LHK 14/2020, Remy 2024 IFS-COMPO 49R1, CAMS-GLOB-ANT v6.2 report, scavenging papers, Jakarta studies). Pending: `v2/docs/CAMS_UPGRADE.md`.
- B (sonnet) data acquisition: owns `v2/src/fetch_data.py`, `v2/data/raw/`, `v2/data/PROVENANCE.md`, `variable_inventory.csv`. No files landed yet.
- C (sonnet) V1 audit: written `v2/src/audit_v1.py`, `v2/outputs/v1_audit/` (feature_inventory, redundancy, fit_diagnostics, learning_curve, xgb_trees_curve, residual_*, cams_upgrade_shift, post_upgrade_sensitivity CSV/PNG). Pending: `v2/docs/V1_AUDIT.md`.
### Modified files (Phase 2)
- PROGRESS.md (this), v2/** (new). Nothing in V1.
### Remaining (on hold pending new instructions)
- D V2 pipeline (expanded features, ablation, horizons, inner-val tuning, archived-forecast inputs) — not started.
- E Karawang rain-event analysis — not started.
- F warning/quantile/extreme-weighted/hybrid — not started.
- Confirmatory runs C1–C3, V2 HANDOFF/DEFENSE_GUIDE updates — not started.

# PHASE 3 — Extreme events + physical consistency (direction update 2026-12-13)
Spec: `v2/EXTREME_PLAN.md` (h=12 primary, h=24 secondary; P/MLR/RF/XA conv/XB physics-aug/XC monotone-constrained; std + extreme-weighted objectives applied equally; surge = P90 positive Δ12 train; high = P90 y train; perturbation tests A wet / B dispersion / C stability on 49-h grid; inconsistency log; case33). EXPLORATORY (test period already seen).
- A and B messaged with new priorities (A: exceptions + constraint justification + 2 new refs; B: stability/pressure-level T, 100 m wind, soil T, SO2/O3/NH3, upwind ring first).
- Max 3 parallel sonnet agents. Next: D implementation (xfeatures/xtrain/xevaluate) when B lands; E consistency tests after D.
- [A wave-1 done] LIT_REVIEW/RESEARCH_MATRIX/CAMS_UPGRADE written. Key: CAMS 12 Nov 2024 = IFS 49R1 (VERIFIED): CAMS-GLOB-ANT v5.3→v6.1 emissions, EQSAM4Clim, revised PM2.5 formulae; 50R1 on 12 May 2026. KRW step is night-time doubling (57→117) — inferred emissions artefact via shallow nocturnal BL. Standards verified: WHO 15 (24h)/5 annual; PP22/2021 55 (24h)/15 annual; ISPU breakpoints 15.5/55.4/150.4/250.4 on 24-h basis. Rain classes BMKG: light 1–<5, moderate 5–<10, heavy ≥10 mm/h (+trace 0.1–<1). Λ=8.4e-5·P^0.79 = bulk/effective (≈200× size-resolved washout at 0.4 µm, Wang 2014) → label as lumped empirical removal, not washout; NAME attribution conflicting (phase-1 agent cited MRI-JMA TR76; phase-2 agent could not verify) — treat as "reported in MRI-JMA TR76 Table F-2-1, original NAME doc not read". U6 URL fixed (/view/61553, doi 10.14710/presipitasi.v21i2.586-597; uses US Embassy data → C2 source). A resumed for exceptions/constraint-justification addendum.
- [C done] v2/docs/V1_AUDIT.md + v2/outputs/v1_audit/. 11/14 V1 physics features redundant (tree R²≥0.9); XGB 600 trees overfits (inner-val picks 68–334, depth 3); top-decile PM underpredicted ~30%; V1 calendar bug (origin-date weekday/holiday); post-upgrade-only training worse everywhere and KRW M4 gain flips sign (V1 physics gain not robust).
- [lead] EXTREME_PLAN amendments: inner-val early stopping (equal for XA/XB/XC), target-time calendar, blh_missing flag, no Stull/VPD duplicates, Λ relabelled lumped, cams_cycle regime flag for all models.
- D (sonnet) launched: extreme pipeline v2/src/x*.py → v2/outputs/extreme/. Running now: A (addendum), B (data), D. Next: E consistency tests once a slot frees.
- [A done] Constraint verdicts in LITERATURE_REVIEW.md: PM lag0 justified, VC justified (conditional), ADV sign-justified/weak, washout fraction weakly justified (light rain may raise PM), inversion weakly justified (night). New refs: Talukdar & Venkat Ratnam 2025 APR doi 10.1016/j.apr.2025.102816 (title-only), XGBoost monotone doc (guarantee = all-else-fixed only). NOTE: Firecrawl credits exhausted (agent report).
- [lead] Plan amendment 7: A2 (5 mm/h) primary wet test; sea_breeze + high_gust exception flags; XB = XC-without-constraints ablation.
- E (sonnet) launched: consistency tests v2/src/consistency*.py. Running: B (data), D (models), E (consistency).
- [E paused] consistency code + 6 tests done (v2/src/consistency.py; run `.venv/bin/python -m v2.src.consistency`). Waiting for D's models. Smoke test: A eligibility too strict (1–3 rows) → amendment 8 relaxes (dry t−5..t, RH≥70, cloud≥50, wet-hour P99 cap). C2 blocked: no pressure-level T yet → B told to fetch {JKT,KRW}_plevels.csv urgently. Ring N/E/S/W present for both sites.
- To resume E after D: tell it amendment 8 + rerun.
- [user 2026-12-13] Priority: h=12 extreme experiment; 3 metrics (extreme MAE; miss %/false alarms; inconsistency % rain/wind/stability). After B+D finish → resume E immediately → one consolidated table incl. case33 + all eligible. Amendment 8 justification documented; strict rule kept as sensitivity rows.
- [B done] 47 CSVs in v2/data/raw + PROVENANCE.md; plevels (historical-forecast best_match, 0% NaN), ring N/E/S/W both sites, prev-runs archived forecasts (day1 from 2024-01-19; usage rule day1 → V ≤ t+18h), US Embassy ground obs 2022–2025 (Central to 2025-04, South to 2025-11), NH3 100% NaN, NO NaN until 2024-09-26. CAMS step is REGIONAL (KRW ring N/E/S ×1.75–2.0; JKT ring E/S ×1.7; JKT point and JKT ring N/W no step).
- [lead] T925−T1000 never >0 (no resolved inversion; continuous lapse only). Shallow inversion proxy T1000−T2m (same product, fetched {JKT,KRW}_hf_t2m.csv) >0 in ~46–48% of hours, mostly night — NOT in D's run (deferred; would require retrain).
- [D done] v2/outputs/extreme/: 15 tests pass, 16.9 min. CONV 177, PHYS 24. Trees 27–259. Overall MAE tied XA/XB/XC; unweighted models miss 82–100% of surges (except KRW h12); wext moves detection far more than physics; KRW h12 physics worse on surge MAE (+1.75 [1.04,2.36]). Full table in SUMMARY.md.
- E resumed: amendment 8 + strict sensitivity rows + case33 all tests.
- [E done] consistency_summary/inconsistency_log/case33/response curves. No zero-by-construction results.
- [lead] v2/src/consolidate.py → v2/outputs/extreme/CONSOLIDATED.md + consolidated_*.csv. Verified D metrics independently (match; eval rows identical). Data check: CAMS PM2.5 after ≥5 mm/3h ERA5 rain is +4.4 (JKT) / +0.6 (KRW) µg/m³ vs hour-matched dry → explains rain "violations".
- [lead] Wrote v2/outputs/extreme/EXTREME_RESULTS.md and v2/HANDOFF.md (paper text). V1 outputs untouched.
## Phase 3 STATUS: COMPLETE (exploratory). Headline: physics ≈ tie on average; extreme-event effect site-dependent (JKT slightly better, KRW worse), vanishes under wext; physics models less rain-consistent (XB 7.9 % vs XA 1.6 %, RF 0 %); extreme weighting >> physics.
## Not done (deferred): shallow-inversion T1000−T2m feature retrain; confirmatory C1 hold-out sites (Cilegon/Bogor data fetched), C2 US Embassy ground validation (data fetched), rain-event analysis/warning model from V2 plan, V2 DEFENSE_GUIDE update.

# HANDOFF PREP (2026-12-13)
- No active agents or processes. Git repo initialised; .gitignore excludes .venv, caches, private chat export, all PDFs (copyright), regenerable pickles/RF joblibs, uncompressed v2 predictions (committed as .gz).
- Added NEXT_STEPS.md, requirements.txt (+ requirements-lock.txt), README V2/install/licence sections. Removed teammate first names from 2 docs.
- Remaining tasks: see NEXT_STEPS.md §3 (C1 hold-out sites, C2 ground truth, shallow-inversion feature, rain-event/warning analysis, fair 12 h baseline, DEFENSE_GUIDE V2 update).

# FINAL INTEGRATION (2026-12-13 night)
- Teammate pushed nothing to GitHub; their work arrived as ~/Downloads/v3.zip → copied to `v3/` (unmodified). V3 = Tw forecasting (CONV vs PGML-hard Stull(T,Td) clamp), compound PM+Tw surges, XH hard-monotone PM model, perturbation + thermodynamic violation tests.
- Lead concern: XH imposes universal signs on raw rain/wind/BLH (literature says conditional) and drops u/v + BLH tendency (feature-set confound).
- Running: code audit (→ v3/AUDIT_CODE.md), numeric verification + final table/figures (→ v3/outputs/VERIFY_NUMBERS.md, FINAL_TABLE.md, fig_final_*).
- Next: FINAL_HANDOFF.md, DEFENSE_GUIDE.md update, commit.
- [done] Code audit v3/AUDIT_CODE.md (no bugs; XH 56 universal-sign constraints + dropped u/v/blh_tend3 = confound). Numeric verification 19/19 PASS (v3/outputs/VERIFY_NUMBERS.md); FINAL_TABLE.md + fig_final_*.png; XH−XB bootstrap added; Tw violations split (bound vs identity).
- [done] FINAL_HANDOFF.md (lead), DEFENSE_GUIDE.md Part 2 appended. V1/V2/V3 results preserved.
## FINAL STATUS: all 3 objectives covered (exploratory). Optional remaining: C1 hold-out sites, C2 ground sensors, XH constraint-vs-feature ablation.
