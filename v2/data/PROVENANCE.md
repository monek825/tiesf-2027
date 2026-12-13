# V2 data provenance (Agent B). Retrieved 2026-12-13 (UTC 11:0x-11:4x). Reproduce: `.venv/bin/python v2/src/fetch_data.py`

Every file in `v2/data/raw/` has `<name>.meta.json` with: endpoint, params, per-year-chunk request URL, retrieval UTC,
returned lat/lon/elevation, units and **sha256**. CSV header = `time,<open-meteo name> (<unit>),...`; `time` is naive local
Asia/Bangkok (UTC+7, WIB), hourly, 2023-12-12 00:00 .. 2026-12-12 23:00 (26,328 rows) unless `_early`.
Open-Meteo is CC-BY 4.0, non-commercial free tier, no key. Network was flaky (read timeouts, retried); no 429s.

## 1. Products (never mixed inside a series)
| Name pattern | Endpoint / product | Resolution | Notes |
|---|---|---|---|
| `<S>_weather` | archive-api.open-meteo.com/v1/archive (best-match reanalysis blend, ERA5/ERA5-Land/IFS; per-variable model not reported) | ~0.1-0.25 deg | JKT elevation=10, KRW elevation=15 (exactly as V1, else surface_pressure differs); CLG, BGR omit param (API elevation in meta) |
| `<S>_aq` | air-quality-api.open-meteo.com (domains=auto = CAMS global) | CAMS ~0.4 deg native | JKT/KRW use elevation=10/15 as V1; others omit. CAMS = analysis/forecast chain, NOT a reanalysis |
| `<S>ring{N,E,S,W}_aq` | same AQ product | same | PM2.5, CO, NO2, SO2, AOD, dust only |
| `<S>_stab`, `<S>_plevels` | historical-forecast-api (archived NWP analysis/first hours, default best-match) | ~0.1-0.25 deg | `_plevels` = column subset of `_stab` (T/Z/wind/RH at 1000/925/850/700 hPa), same bytes values, own meta |
| `<S>_prev_<model>` | previous-runs-api, models best_match / ecmwf_ifs025 / gfs_seamless | model grid | JKT/KRW only |
| `groundobs/` | AirNow-Tech public S3 bucket `files.airnowtech.org/airnow/EmbassyHistorical/<Site>/<yr>/..._PM2.5_<yr>_YTD.csv` (US Dept of State monitors) | hourly | see section 6 |

Sites (requested -> grid point returned by API): JKT weather (-6.15,106.84)->(-6.151142,106.8421); KRW weather (-6.29,107.25)->(-6.2917395,107.24686);
JKT AQ (-6.20,106.80)->(-6.199997,106.80002); KRW AQ (-6.30,107.30)->(-6.2999954,107.30002); CLG (-6.02,106.05), BGR (-6.60,106.80) single-point weather+AQ (hold-out, reserved).
`_stab` grids: same lat/lon as weather. Prev-runs snapped grids (JKT): best_match -6.151142/106.8421, ecmwf_ifs025 -6.25/106.75, gfs_seamless -6.150337/106.875.

## 2. Coverage and unavailable variables (JKT/KRW weather, identical pattern at CLG/BGR; full table: `variable_inventory.csv`)
- Available, 0% missing: temperature_2m, dew_point_2m, relative_humidity_2m, precipitation, rain, surface_pressure, pressure_msl, cloud_cover, cloud_cover_low, shortwave_radiation, wind_speed/direction_10m, wind_speed/direction_100m, wind_gusts_10m, soil_temperature_0_to_7cm / 7_to_28cm, soil_moisture_0_to_7cm / 7_to_28cm, et0_fao_evapotranspiration, vapour_pressure_deficit, wet_bulb_temperature_2m.
- boundary_layer_height: 16.59% NaN = 2024-01-01 07:00 .. 2024-07-01 06:00 (upstream, same as V1). **total_column_integrated_water_vapour (archive): same 16.59% NaN block** (usable elsewhere).
- sensible_heat_flux, latent_heat_flux: **100% NaN in archive** (unit "undefined"). The historical-forecast product (`_stab`) has them, but see the caveat below.
- Pressure-level variables are **not served by the archive** (all NaN); only the historical-forecast API has them (start >= 2022-01-01; 2021-01-01 empty).
- `_stab`/`_plevels` (JKT, KRW; 0% missing for T/Z/wind/RH at 1000/925/850/700 hPa, CAPE, LI, freezing level, heat fluxes; CIN 0.35%): boundary_layer_height and TCWV in `_stab` are 24.10% NaN (2023-12-12..2024-08-31), heat fluxes complete. T1000 23-35 C, T850 15-22 C. **Caveat:** HF API stitches successive model runs; the model behind best-match may change over time (not reported) -> check stability proxy for a level shift before use. Also pressure-level values at 1000 hPa are model-extrapolated below ground only if surface p < 1000 hPa (not an issue here; sfc p ~1008).
- AQ (JKT/KRW): pm2_5, pm10, CO, NO2, SO2, ozone, AOD, dust, uv_index 0% missing; **nitrogen_monoxide NaN until 2024-09-26 19:00 (26.42%)**; **ammonia 100% NaN (Europe-only)**. dust is ~0 almost always (max 7 ug/m3, 527 nonzero hours in JKT): near-useless. Ring: PM2.5/CO/NO2/SO2/AOD/dust 0% missing.
- Early (`_early`, 2022-08-01..2023-12-11, 11,952 rows): weather and stab same product. AQ: first valid 2022-08-04 (0.66% NaN before; nitrogen_monoxide and ammonia 100% NaN); same CAMS product but the CAMS-IFS version pre-dates the 2024 changes, so treat as a different regime.

## 3. Upwind ring (requested -> snapped, all 0.5 deg offsets; CAMS native ~0.4 deg; API returned grid coords equal to the request within 1e-4 deg, so the API does not expose the native cell centre)
JKT ring (centre -6.20,106.80): N (-5.70,106.80) | E (-6.20,107.30) | S (-6.70,106.80) | W (-6.20,106.30).
KRW ring (centre -6.30,107.30): N (-5.80,107.30) | E (-6.30,107.80) | S (-6.80,107.30) | W (-6.30,106.80).
Distance from centre to each ring point: 55.6 km (lat offset 0.5 deg) or 55.2 km (lon offset 0.5 deg at 6.2 S). API elevations: JKTringN 0 m, E 10, S 493 (Bogor/Salak foothills), W 10; KRWringN 0, E 7, S 259, W 43. NB KRWringW (-6.30,106.80) is approx the JKT AQ point, and JKTringE (-6.20,107.30) approx the KRW point (same cells; do not treat as independent).
Ring points 0.5 deg away fall in neighbouring ~0.4 deg CAMS cells.

## 4. V1 overlap check (re-fetched vs root CSVs, all 26,328 rows, all V1 columns that exist in our request)
JKT/KRW weather and AQ: **max |diff| = 0.0 for every overlapping variable, 0 NaN-pattern mismatches** (`v1_overlap_check.csv`). V1-only columns we did not re-request: apparent_temperature, direct/diffuse_radiation, sunshine_duration.

## 5. CAMS step at 12 Nov 2024 (daily means; pre = 29 Oct-11 Nov, post = 13-27 Nov; ratio post/pre; full table `cams_step_table.csv`, daily `cams_step_daily_JKT_KRW.csv`)
| Site | PM2.5 | PM10 | NO2 | SO2 | CO | O3 | AOD | dust |
|---|---|---|---|---|---|---|---|---|
| KRW (Karawang) | **2.03** (49->99) | 1.41 | **1.92** | 1.53 | 1.06 | 0.89 | 1.22 | 0 (always ~0) |
| JKT | 0.92 | 0.64 | 1.17 | 1.28 | 0.74 | 0.48 | 0.83 | 0 |
| KRW ring N / E / S / W | 1.75 / 2.04 / 2.03 / 1.13 | - | 2.34 / 2.02 / 2.31 / 1.31 | 1.85 / 1.07 / 1.27 / 1.12 | 1.16 / 0.90 / 1.02 / 0.92 | - | 1.26 / 1.31 / 1.16 / 0.81 | 0 |
| JKT ring N / E / S / W | 0.67 / 1.75 / 1.70 / 1.13 | - | 2.51 / 2.34 / 2.07 / 2.00 | 1.84 / 1.85 / 0.96 / 1.51 | 0.76 / 1.07 / 0.93 / 0.91 | - | 1.02 / 1.26 / .99 / .79 | 0 |
Findings: in KRW the jump is abrupt (hourly KRW: PM2.5 19 -> 98 ug/m3 and NO2 5 -> 73 between 12 Nov 14:00 and 20:00 WIB; daily PM2.5 57 -> 113 on 13 Nov). PM2.5 and NO2 step (both ~x2), SO2 rises x1.5, CO and ozone do **not** step in KRW, dust is zero both sides (no information). The step is **regional east/south of Jakarta, not only the Karawang cell**: KRW ring E/S/N and JKT ring E/S also double in PM2.5 (x1.7-2.0), whereas JKT itself (0.92) and JKT-ring N (0.67), W (1.13) do not; ring NO2 rises x2-2.5 almost everywhere, including at JKT ring points while JKT centre only x1.17. NO2 therefore steps regionally; PM2.5 steps in the Karawang/Bekasi side only. Caveats: Oct->Nov monsoon transition (rain) is a confounder for any pre/post ratio (JKT daily PM2.5 sd 16 pre); nitrogen_monoxide appears 2024-09-26 19:00 (a second CAMS product change). Evidence suggests an emissions/assimilation change in CAMS rather than weather, but this is not proven here; see Agent A's `CAMS_UPGRADE.md`.

## 6. Previous Runs API (P1) semantics
`<var>_previous_dayN` = value for valid time V from the forecast made ~N x 24 h before V (N=1..7; day0 = latest run). Runs are issued every 6 h (00/06/12/18 UTC for global models); the API aligns "dayN" to the run nearest to but not after V - 24N h (exact init time per row is not returned; Single Runs API would give it). Rule used by V2: a forecast valid at V with nominal lead L was issued no later than V-L; with 6 h publication latency it may be used at forecast origin t only if V - L + 6 h <= t. So `_previous_day1` is usable for V <= t+18 h, `_day2` for V <= t+42 h, `_day3` for V <= t+66 h. Do not use `_previous_day0` (that is the latest run, hindcast-leaky).
Fetched: JKT, KRW x {best_match, ecmwf_ifs025, gfs_seamless}, 2024-01-01..2026-12-12, vars precipitation, temperature_2m, relative_humidity_2m, wind_speed/direction_10m, cloud_cover, surface_pressure, pressure_msl, boundary_layer_height, each base + day1..3 (25,848 rows; before 2024 empty).
Earliest valid (JKT): best_match day0 2024-01-01, day1 **2024-01-19**, day2 01-20, day3 01-21 (~1.7-1.9% NaN after); gfs_seamless the same; ecmwf_ifs025 day0 **2024-02-03**, day1 02-04 (3.2% NaN). `boundary_layer_height_previous_dayN` is 100% NaN in all models (not archived); day0 BLH only from 2024-09-01. relative_humidity/wind_direction columns behave like temperature.  best_match is not guaranteed to be one fixed model over time (composition not reported); ecmwf_ifs (HRES 9 km) has no previous-day values at all (probed).

## 7. Ground observations (US Embassy Jakarta, PM2.5, hourly)
Source: AirNow DOS historical archive. The URL in the brief (dosairnowdata.org) no longer resolves (DNS lame delegation, checked via dns.google); the same files are in the public bucket `files.airnowtech.org/airnow/EmbassyHistorical/JakartaCentral|JakartaSouth/<yr>/..._PM2.5_<yr>_YTD.csv` (fetched 2022-2025; **2026 files do not exist**; in the 2023 folder some MTD files are mislabelled 2024_12, ignored). Columns: Site, Parameter, Date (LT), Year..Hour, NowCast Conc., AQI, AQI Category, Raw Conc., Conc. Unit (ug/m3), Duration, QC Name (Valid / Missing, raw = -999 when missing). Coordinates (AirNow site table): Jakarta South (-6.2367, 106.7932, 15 m), Jakarta Central (-6.1825, 106.8342, 10 m). Hour label = hour of observation, begin/end convention not documented (assume hour-ending; unverified).
Coverage (valid raw >= 0, 2023-12-12 onward): **Central 2023-12..2025-04-09 (89% valid within span; Dec 2023 51%, Jun 2024 81%, Nov 2024 75%, Apr 2025 30%, then nothing)**; **South 2023-12..2025-11-04 (90%; monthly 64-100%, Nov 2025 14%)**; monthly table `raw/groundobs_coverage_monthly.csv`. Nothing after 2025-11 for either site, so ground truth covers ~70% of the forecast period at best (South), ~40% (Central). Distance JKT AQ point to embassies ~5-12 km.
Not accessible: OpenAQ v3 (HTTP 401, needs key; v2 retired). KLHK ISPU: not attempted programmatically (no confirmed public historical download; Firecrawl credits exhausted during the session). Raw files: `raw/groundobs/*.csv` + `fetch_log.json` (URLs, status, sha256).

## 8. P2 (not ingested)
EDGAR v8/v9 emission grids (JRC, ~0.1 deg, annual/monthly NetCDF), CAMS-GLOB-ANT (ECCAD/Copernicus ADS, needs free ADS account), ESA WorldCover 10 m (AWS open bucket `esa-worldcover`, tile-based) are available, not downloaded.

## 9. Known limitations
Hold-out CLG/BGR files are fetched but unused by design. Weather and AQ points are 6-7 km apart (V1 convention). `_stab` composition may drift over time (section 2). CAMS data are model output, not observations.

## Added by lead: `{JKT,KRW}_hf_t2m.csv`
- Source: historical-forecast-api best_match, the same product as `*_plevels`. Variables: temperature_2m and relative_humidity_2m.
- Purpose: a single-product shallow-inversion proxy T1000 − T2m. Mixing in ERA5 T2m would add inter-product bias.
- T925 − T1000 is never positive in this product (no resolved 925–1000 hPa inversions), so it is kept only as a continuous lapse proxy.
