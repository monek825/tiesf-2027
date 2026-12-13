# DATA AUDIT (provenance) — 2026-12-13
Checks run with `.venv` + curl against the live Open-Meteo APIs (network worked). Original CSVs untouched.

## 1. Files
| ID | File | Lat, Lon (as returned) | Elev | TZ |
|---|---|---|---|---|
| JKT weather | open-meteo-6.15S106.84E10m.csv | -6.151142, 106.8421 | 10 m | Asia/Bangkok, UTC+7 (25200 s) |
| JKT AQ | open-meteo-6.20S106.80E10m.csv | -6.199997, 106.80002 | 10 m | same |
| KRW weather | open-meteo-6.29S107.25E15m.csv | -6.2917395, 107.24686 | 15 m | same |
| KRW AQ | open-meteo-6.30S107.30E15m.csv | -6.2999954, 107.30002 | 15 m | same |

All four: 26,328 hourly rows, 2023-12-12T00:00 → 2026-12-12T23:00 (naive local WIB), 0 duplicate timestamps, 0 gaps (every step = 1 h).
Weather columns (21): temperature_2m °C, relative_humidity_2m %, apparent_temperature °C, precipitation mm, surface_pressure hPa, cloud_cover %, et0_fao_evapotranspiration mm, vapour_pressure_deficit kPa, wind_speed_10m km/h, wind_direction_10m °, wind_gusts_10m km/h, soil_temperature_0_to_7cm °C, soil_moisture_0_to_7cm and 7_to_28cm m³/m³, boundary_layer_height m, wet_bulb_temperature_2m °C, shortwave/direct/diffuse_radiation W/m², sunshine_duration s.
AQ columns (7): pm10, pm2_5, carbon_monoxide, nitrogen_dioxide, sulphur_dioxide, ozone (all µg/m³), uv_index.
Note: "elevation" in the CSV header is the value requested (see 3b), not the model grid elevation.

## 2. Missing values, duplicates, plausibility
- **Only NaNs: `boundary_layer_height` = 4,368 rows in BOTH weather files, one contiguous block 2024-01-01 07:00 → 2024-07-01 06:00 (exactly 182 d).** Per month: Jan 737, Feb 696, Mar 744, Apr 720, May 744, Jun 720, Jul 7. The same NaNs are returned live by both Open-Meteo endpoints for June 2024, so the gap is upstream, not a download fault. It is ~16.6 % of rows and falls entirely inside the training period of fold F1 (test starts 2025-01-01). Every row with BLH-derived features (BLH lags, 24 h BLH mean, ventilation coefficient) is NaN for 2024-01-01 → 2024-07-02 (+24 h for trailing windows).
- AQ files: 0 NaN, 0 negative values.
- RH: 24–99 % (JKT), 20–100 % (KRW); none >100 or <5. KRW has 4 h at RH=100 (> Stull's 99 % limit). Precip ≥ 0 everywhere (max 26.1 / 20.0 mm/h). BLH min 10 m in both (looks like a model floor, UNVERIFIED). Wind max 25.9 / 31.3 km/h.
- Suspicious zeros (modelled output, not errors per se): JKT CO and ozone have min 0.0; KRW NO2 and ozone min 0.0.
- `time` is strictly increasing in all four files.

## 3. Summary statistics (full 3-year period; extreme-event thresholds in the plan must use 2023-12-12→2024-12-31 only)
| | n | mean | sd | min | P5 | P50 | P95 | P99 | max |
|---|---|---|---|---|---|---|---|---|---|
| JKT pm2_5 µg/m³ | 26,328 | 50.4 | 26.4 | 5.0 | 16.6 | 44.9 | 101.0 | 125.3 | 172.3 |
| KRW pm2_5 µg/m³ | 26,328 | 69.7 | 43.7 | 5.4 | 22.5 | 55.8 | 157.9 | 205.8 | 326.9 |
| JKT Tw °C | 26,328 | 24.45 | 1.02 | 18.5 | 22.8 | 24.5 | 26.1 | 26.6 | 27.9 |
| KRW Tw °C | 26,328 | 24.37 | 1.09 | 18.4 | 22.6 | 24.4 | 26.0 | 26.6 | 27.8 |

Consequences for the plan: (i) PM2.5 > 55.5 µg/m³ occurs in **35.9 % of JKT hours and 50.2 % of KRW hours**, so it is not a rare "extreme"; the location-P95 threshold is the real extreme definition. (ii) Tw never exceeds 27.9 °C, so "extreme heat" in the physiological sense (Tw approaching ~31–35 °C) never occurs here; call high-Tw events "location-relative upper-tail" events.

## 3b. Distances (haversine, R = 6371.0088 km)
| Pair | km |
|---|---|
| JKT weather ↔ JKT AQ | 7.15 |
| KRW weather ↔ KRW AQ | 5.95 |
| JKT weather ↔ KRW weather | 47.39 |
| JKT AQ ↔ KRW AQ | 56.37 |
| JKT weather ↔ KRW AQ / JKT AQ ↔ KRW weather | 53.26 / 50.43 |
The ≥25 km separation requested in the chat is met. Weather and AQ points are 6–7 km apart in each city, i.e. paired in space only approximately (and CAMS cells are ~45 km, see §5).

## 4. Which Open-Meteo product are the weather CSVs? (live API comparison)
Requests: lat -6.15, lon 106.84, hourly T, RH, Tw, BLH (+ precip, wind, pressure, cloud, SW, soil moisture, VPD, gusts), tz Asia/Bangkok, windows 2023-12-12..14, 2024-06-01..03, 2025-06-01..03, 2026-10-01..03.
- **Historical Weather API (archive-api.open-meteo.com/v1/archive): exact match (max |diff| = 0.0, 100 % identical) on every variable in all windows — BUT only with `elevation=10`.** With the default elevation (5 m) `surface_pressure` differs by up to 0.6 hPa; with `elevation=10` it matches exactly. So the CSVs were downloaded with elevation forced to the 10 m in the file name.
- Historical Forecast API (historical-forecast-api…/v1/forecast): identical for T, RH, Tw, etc. in 2025–2026 windows, but **BLH is entirely NaN for 2023-12-12..14 whereas the CSV has values** → the CSVs are not from this product (not tested with elevation=10; the BLH evidence is enough).
- Which underlying model(s) the archive "best match" blends (ERA5 / ERA5-Land / IFS) per time: UNVERIFIED; cite as "Open-Meteo Historical Weather API (archive), reanalysis-based gridded data".
- AQ: Air Quality API, lat -6.20 lon 106.80, pm2_5, 2024-06-01..03: **exact match (max diff 0.0)** with the JKT AQ CSV. Other AQ files not re-fetched (same file family, same header).

## 5. PM2.5 is MODELLED (not a sensor)
Open-Meteo Air Quality docs (open-meteo.com/en/docs/air-quality-api, fetched 2026-12-13) list for global coverage "CAMS Global Atmospheric Composition Forecasts, Global, 0.4° (~45 km), **3-hourly**, 5 days, August 2022 onwards, every 12 hours" (CAMS Europe 0.1° applies to Europe only; not Indonesia). Hence:
- PM2.5/PM10/CO/NO2/SO2/O3 are CAMS-model output for a ~45 km cell (satellite+model data assimilation), not measurements at the station/point. Say "CAMS-modelled reference PM2.5".
- The hourly series is derived from 3-hourly native output; Data before Aug 2022 not relevant. Evidence of interpolation (suggestive, NOT confirmed by docs): mean |second difference| of pm2_5 is ~20 % lower at the in-between hours (UTC hour%3 = 1) than at anchor hours (JKT 5.10 vs 6.54/6.37; KRW 6.42 vs 8.17/8.01). Do not describe hourly PM2.5 variability as physically resolved; the 3-hourly native step limits what "hourly" lags can carry.
- Model changes over 2023–2026 (CAMS cycle upgrades) can shift levels (non-stationarity; UNVERIFIED which dates). Open-Meteo requires attribution to CAMS ENSEMBLE/Copernicus.

## 6. Do the derived columns equal the plan's physics formulas?
- **wet_bulb_temperature_2m vs Stull (2011) from T, RH:** MAE **0.049 °C (JKT) / 0.050 °C (KRW)**, max |diff| 0.186 / 0.194 °C, bias +0.023 / +0.024 °C (Stull − OM), over all 26,328 h. So Open-Meteo's Tw is essentially Stull's formula (residual ≈ rounding of T/RH inputs to 0.1 °C / 1 % and output). It is NOT independent of T and RH. (Cross-check: an exact psychrometric solution using surface_pressure differs from OM Tw by MAE 0.08 / 0.10 °C.)
- **vapour_pressure_deficit vs FAO-56 Tetens es·(1−RH/100) (es = 0.6108·exp(17.27T/(T+237.3)) kPa):** MAE **0.0098 kPa (JKT) / 0.0100 kPa (KRW)**, max 0.041 / 0.054, bias +0.002. Magnus (17.62, 243.12) fits equally (0.0096). Differences are at the 2-decimal rounding level: OM VPD is the same physics.
**Implication:** the M4 features Tw(t), wet-bulb depression and VPD(t) are deterministic functions of T(t), RH(t) already present, and Tw(t), Tw lags already enter M2–M4 as the Open-Meteo column; the Stull recomputation adds ≈0 new information at lag 0 (it only enables rolling max/mean forms). The target y_wb = Tw(t+24) is itself a near-deterministic function of T,RH at t+24. Report this honestly; do not claim the Tw feature "adds physics" beyond rolling summaries.

## 7. TIESF rules (guidebooks downloaded to docs/guidebook_1GF1.pdf [26 p, main guidebook] and docs/guidebook_1dPA.pdf [9 p, full-paper template]; website https://iesfofficial.or.id/events/tiesf-2027 scraped)
- **AI-use rules: NONE found** in either PDF or the event page (searched "AI", "generative", "ChatGPT", "plagiarism", "ethic", "integrity"; only hits are the "Informatics & Artificial Intelligence" category). Stated honestly: UNVERIFIED whether a separate T&C (page says judges/teams "agree to the Terms & Conditions") restricts AI assistance; ask organiser (iesfofficial.icgi@gmail.com). Disclose AI/LLM tool use in the methods/acknowledgements anyway.
- Paper: Chapters 1 Introduction, 2 Literature Review, 3 Research Method(s), 4 Results and Discussion, 5 Conclusion, References. **Max 12 pages excluding references.** English; Arial 12 pt, line spacing 1, margins 4-3-3-3 cm (left, right, top, bottom), justified, A4; PDF **and** MS Word. Cover page (title, institution logo, compiled by authors, institution, year), table of contents, **abstract ≤ 350 words**, 4–6 keywords, numeric references [1], [1–3] in the form `[n] Author, Title, Journal, Vol (Year) Pages`. Template link: https://bit.ly/FORMAT-FULL-PAPER (not downloaded).
- **Deadlines (guidebook): registration 6 Dec 2026, payment 13 Dec 2026, full-paper submission 13 Dec 2026.** Competition 4–6 Jan 2027 (online via Zoom, or offline at Diamond Hall, Zeer Rangsit, Pathum Thani). Presentation English, 7 min + 8 min Q&A; offline needs an A0 poster; online teams must show their product; each team has 1 supervisor, max 6 members.
- Judging (draft, "subject to final committee confirmation"): Originality & Innovation 30 %, Methodology 25 %, Impact 20 %, Presentation 15 %, Booth & Poster 10 %. Website awards: 1st 86–100, 2nd 71–85, 3rd 0–70 (passing-grade appreciation system). The website page shows scrambled/obfuscated percentages; guidebook numbers used.
- Category to register: "Environmental" or "Physics, Energy & Engineering" or "Informatics & AI" — chat decides.
