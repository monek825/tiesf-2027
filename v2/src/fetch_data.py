#!/usr/bin/env python3
"""V2 data acquisition (Agent B). Idempotent: existing CSV+meta files are skipped.

  .venv/bin/python v2/src/fetch_data.py [--only P0weather,P0aq,P0stab,P1prev,P1obs,report]

Outputs v2/data/raw/<SITE>_<product>[_early].csv + <same>.meta.json (URL/params/time/sha256),
then `report` writes v2/data/variable_inventory.csv and the generated tables in
v2/data/PROVENANCE_generated.md (merged by hand into PROVENANCE.md).
Free public endpoints only, no keys. Polite: sleep between calls, yearly chunks, 429 back-off.
"""
import argparse, datetime as dt, hashlib, json, re, sys, time
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "v2" / "data" / "raw"
DATA = ROOT / "v2" / "data"
TZ = "Asia/Bangkok"
MAIN = ("2023-12-12", "2026-12-12")
EARLY = ("2022-08-01", "2023-12-11")
SLEEP = 3.0

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
HISTFC = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AQAPI = "https://air-quality-api.open-meteo.com/v1/air-quality"
PREV = "https://previous-runs-api.open-meteo.com/v1/forecast"
S3 = "https://s3-us-west-1.amazonaws.com/files.airnowtech.org"

# site -> (lat, lon, elevation param or None)
WSITES = {"JKT": (-6.15, 106.84, 10), "KRW": (-6.29, 107.25, 15),
          "CLG": (-6.02, 106.05, None), "BGR": (-6.60, 106.80, None)}
ASITES = {"JKT": (-6.20, 106.80, 10), "KRW": (-6.30, 107.30, 15),
          "CLG": (-6.02, 106.05, None), "BGR": (-6.60, 106.80, None)}
RING = {}
for c, (la, lo) in {"JKT": (-6.20, 106.80), "KRW": (-6.30, 107.30)}.items():
    for d, (dla, dlo) in {"N": (.5, 0), "E": (0, .5), "S": (-.5, 0), "W": (0, -.5)}.items():
        RING[f"{c}ring{d}"] = (round(la + dla, 2), round(lo + dlo, 2), None)

W_VARS = ("temperature_2m,dew_point_2m,relative_humidity_2m,precipitation,rain,surface_pressure,pressure_msl,"
          "cloud_cover,cloud_cover_low,shortwave_radiation,wind_speed_10m,wind_direction_10m,wind_speed_100m,"
          "wind_direction_100m,wind_gusts_10m,boundary_layer_height,soil_temperature_0_to_7cm,"
          "soil_temperature_7_to_28cm,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,et0_fao_evapotranspiration,"
          "vapour_pressure_deficit,wet_bulb_temperature_2m,sensible_heat_flux,latent_heat_flux,"
          "total_column_integrated_water_vapour")
AQ_VARS = ("pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,nitrogen_monoxide,sulphur_dioxide,ozone,ammonia,"
           "aerosol_optical_depth,dust,uv_index")
RING_VARS = "pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,aerosol_optical_depth,dust"
STAB_VARS = ("temperature_1000hPa,temperature_925hPa,temperature_850hPa,temperature_700hPa,"
             "geopotential_height_1000hPa,geopotential_height_925hPa,geopotential_height_850hPa,"
             "wind_speed_850hPa,wind_direction_850hPa,relative_humidity_850hPa,boundary_layer_height,cape,"
             "lifted_index,convective_inhibition,freezing_level_height,sensible_heat_flux,latent_heat_flux,"
             "total_column_integrated_water_vapour")
_PV = "precipitation,temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,cloud_cover," \
      "surface_pressure,pressure_msl,boundary_layer_height".split(",")
PREV_VARS = ",".join(v + s for v in _PV for s in ["", "_previous_day1", "_previous_day2", "_previous_day3"])
PREV_MODELS = ["best_match", "ecmwf_ifs025", "gfs_seamless"]

PRODUCT_NOTE = {
    "weather": ("Open-Meteo Historical Weather API (archive-api, default best-match reanalysis blend: "
                "ERA5 0.25deg / ERA5-Land 0.1deg / IFS; per-variable model not reported by API)", "~0.1-0.25 deg, hourly"),
    "aq": ("Open-Meteo Air Quality API, domains=auto -> CAMS global (ECMWF atmospheric composition forecasts, "
           "chained analyses/short forecasts; NOT a reanalysis)", "~0.4 deg (~45 km), hourly"),
    "stab": ("Open-Meteo Historical Forecast API (archived NWP analyses/first forecast hours stitched; "
             "default best-match model, composition changes over time)", "~0.1-0.25 deg, hourly"),
    "prev": ("Open-Meteo Previous Runs API (archived NWP forecasts at fixed lead offsets)", "model grid, hourly"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_json(url, params, tries=8):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90)
        except requests.RequestException as e:
            log("  net error", type(e).__name__, "retry", i); time.sleep(10 * (i + 1)); continue
        if r.status_code == 200:
            return r.json(), r.url
        msg = r.text[:200]
        if r.status_code == 429:
            wait = 3700 if "ourly" in msg else 65
            if "aily" in msg: raise RuntimeError("daily API limit: " + msg)
            log("  429", msg, "sleep", wait); time.sleep(wait); continue
        if r.status_code >= 500:
            time.sleep(15 * (i + 1)); continue
        raise RuntimeError(f"HTTP {r.status_code} {r.url} {msg}")
    raise RuntimeError("giving up " + url)


def year_chunks(a, b):
    s, e = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    out = []
    while s <= e:
        ye = min(dt.date(s.year, 12, 31), e)
        out.append((s.isoformat(), ye.isoformat())); s = ye + dt.timedelta(days=1)
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def fetch_series(name, product, url, base, period, extra_meta=None):
    """Fetch yearly chunks, concat, write CSV (+ meta). Skip if exists."""
    csv = RAW / f"{name}.csv"
    if csv.exists() and (RAW / f"{name}.meta.json").exists():
        log("skip", name); return
    frames, chunks, units = [], [], {}
    for a, b in year_chunks(*period):
        j, full = get_json(url, {**base, "start_date": a, "end_date": b, "timezone": TZ})
        h = j["hourly"]
        units.update(j["hourly_units"])
        frames.append(pd.DataFrame(h))
        chunks.append(dict(url=full, start=a, end=b, retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                           lat=j.get("latitude"), lon=j.get("longitude"), elevation=j.get("elevation")))
        time.sleep(SLEEP)
    df = pd.concat(frames, ignore_index=True)
    ren = {c: (c if c == "time" else f"{c} ({'' if units.get(c) in (None, 'undefined') else units[c]})") for c in df.columns}
    df.rename(columns=ren).to_csv(csv, index=False)
    meta = dict(file=csv.name, product=product, endpoint=url, params={k: v for k, v in base.items()},
                period_requested=period, rows=len(df), sha256=sha(csv), chunks=chunks,
                units=units, **(extra_meta or {}))
    (RAW / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
    log("wrote", name, len(df), "rows")


SITES = None      # set by --sites (comma list); None = all
EARLY_ON = True   # --no-early turns off


def both_periods(fn):
    fn(MAIN, "")
    if EARLY_ON: fn(EARLY, "_early")


def ok(s): return SITES is None or s in SITES


def p0_weather():
    for s, (la, lo, el) in WSITES.items():
        if not ok(s): continue
        def f(p, suf):
            base = dict(latitude=la, longitude=lo, hourly=W_VARS)
            if el: base["elevation"] = el
            fetch_series(f"{s}_weather{suf}", "weather", ARCHIVE, base, p)
        both_periods(f)


def p0_aq():
    for s, (la, lo, el) in {**ASITES, **RING}.items():
        if not ok(s) and not (SITES and s.startswith(tuple(SITES)) and s in RING): continue
        def f(p, suf):
            base = dict(latitude=la, longitude=lo, hourly=RING_VARS if s in RING else AQ_VARS)
            if el: base["elevation"] = el
            fetch_series(f"{s}_aq{suf}", "aq", AQAPI, base, p)
        both_periods(f)


def p0_stab():
    for s, (la, lo, el) in WSITES.items():
        if not ok(s): continue
        def f(p, suf):
            base = dict(latitude=la, longitude=lo, hourly=STAB_VARS)
            if el: base["elevation"] = el
            fetch_series(f"{s}_stab{suf}", "stab", HISTFC, base, p)
        both_periods(f)


def p1_prev():
    for s in ("JKT", "KRW"):
        la, lo, el = WSITES[s]
        for m in PREV_MODELS:
            fetch_series(f"{s}_prev_{m}", "prev", PREV,
                         dict(latitude=la, longitude=lo, elevation=el, models=m, hourly=PREV_VARS),
                         ("2024-01-01", MAIN[1]))


def p1_obs():
    """AirNow / US Dept of State embassy monitors (public S3 bucket behind AirNow-Tech)."""
    d = RAW / "groundobs"; d.mkdir(exist_ok=True)
    log_rows = []
    for site in ("JakartaCentral", "JakartaSouth"):
        for y in range(2022, 2027):
            key = f"airnow/EmbassyHistorical/{site}/{y}/{site}_PM2.5_{y}_YTD.csv"
            out = d / f"{site}_PM2.5_{y}_YTD.csv"
            if out.exists(): continue
            r = requests.get(f"{S3}/{key}", timeout=90)
            log_rows.append(dict(url=r.url, status=r.status_code, bytes=len(r.content)))
            if r.status_code == 200:
                out.write_bytes(r.content)
                log_rows[-1].update(file=out.name, sha256=sha(out), retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
            time.sleep(1)
    # access checks
    for nm, u in {"openaq_v3": "https://api.openaq.org/v3/locations?limit=1",
                  "dosairnowdata_org": "https://dosairnowdata.org/dos/historical/Jakarta/"}.items():
        try: st = requests.get(u, timeout=30).status_code
        except requests.RequestException as e: st = type(e).__name__
        log_rows.append(dict(check=nm, url=u, status=str(st)))
    if log_rows:
        (d / "fetch_log.json").write_text(json.dumps(log_rows, indent=1))


# ------------------------------------------------------------------ report
def load(name):
    df = pd.read_csv(RAW / f"{name}.csv", parse_dates=["time"])
    return df


def strip_unit(c): return re.sub(r" \(.*\)$", "", c)


def inventory():
    rows = []
    for csv in sorted(RAW.glob("*.csv")):
        name = csv.stem
        if not (RAW / f"{name}.meta.json").exists(): continue
        meta = json.loads((RAW / f"{name}.meta.json").read_text())
        df = pd.read_csv(csv, parse_dates=["time"])
        prod = meta["product"]; src, res = PRODUCT_NOTE[prod]
        c0 = meta["chunks"][0]
        for c in df.columns[1:]:
            s = df[c]; v = s.dropna()
            note = f"grid lat/lon returned {c0['lat']},{c0['lon']}; elev {c0['elevation']} m"
            if not len(v): note += "; ENTIRELY NaN (unavailable in this product)"
            rows.append(dict(file=csv.name, site=name.split("_")[0], product=prod, variable=strip_unit(c),
                             units=re.search(r"\((.*)\)$", c).group(1), source=src, native_resolution=res,
                             period=f"{df.time.iloc[0]:%Y-%m-%d %H:%M}..{df.time.iloc[-1]:%Y-%m-%d %H:%M}",
                             first_valid=f"{df.time[s.notna()].iloc[0]:%Y-%m-%d}" if len(v) else "",
                             last_valid=f"{df.time[s.notna()].iloc[-1]:%Y-%m-%d}" if len(v) else "",
                             pct_missing=round(100 * s.isna().mean(), 2), notes=note))
    pd.DataFrame(rows).to_csv(DATA / "variable_inventory.csv", index=False)
    log("inventory rows", len(rows))
    return pd.DataFrame(rows)


def v1_check():
    out = []
    for s, (wf, af) in {"JKT": ("open-meteo-6.15S106.84E10m.csv", "open-meteo-6.20S106.80E10m.csv"),
                        "KRW": ("open-meteo-6.29S107.25E15m.csv", "open-meteo-6.30S107.30E15m.csv")}.items():
        for kind, f in (("weather", wf), ("aq", af)):
            v1 = pd.read_csv(ROOT / f, skiprows=3, parse_dates=["time"]); v1.columns = [strip_unit(c) for c in v1.columns]
            v2 = load(f"{s}_{kind}"); v2.columns = [strip_unit(c) for c in v2.columns]
            m = v1.merge(v2, on="time", suffixes=("_v1", "_v2"))
            for c in v1.columns[1:]:
                if c + "_v2" not in m: out.append(dict(site=s, kind=kind, variable=c, n=0, max_abs_diff=None, n_nan_mismatch=None)); continue
                a, b = m[c + "_v1"], m[c + "_v2"]
                out.append(dict(site=s, kind=kind, variable=c, n=len(m), max_abs_diff=float((a - b).abs().max()),
                                n_nan_mismatch=int((a.isna() != b.isna()).sum())))
    r = pd.DataFrame(out); r.to_csv(DATA / "v1_overlap_check.csv", index=False); return r


def cams_step():
    sp = {"pm2_5": "PM2.5", "nitrogen_dioxide": "NO2", "carbon_monoxide": "CO", "sulphur_dioxide": "SO2",
          "dust": "dust", "aerosol_optical_depth": "AOD", "pm10": "PM10", "ozone": "O3"}
    rows = []
    for s in [x for x in ["JKT", "KRW", "JKTringN", "JKTringE", "JKTringS", "JKTringW", "KRWringN", "KRWringE", "KRWringS", "KRWringW", "CLG", "BGR"] if (RAW / f"{x}_aq.csv").exists()]:
        df = load(f"{s}_aq"); df.columns = [strip_unit(c) for c in df.columns]
        d = df.set_index("time").resample("D").mean()
        pre = d.loc["2024-10-29":"2024-11-11"]; post = d.loc["2024-11-13":"2024-11-27"]
        for c, lab in sp.items():
            if c in d and d[c].notna().any():
                rows.append(dict(site=s, species=lab, pre_mean=pre[c].mean(), post_mean=post[c].mean(),
                                 ratio=post[c].mean() / pre[c].mean(), pre_sd_daily=pre[c].std()))
    t = pd.DataFrame(rows)
    t.to_csv(DATA / "cams_step_table.csv", index=False)
    day = []
    for s in ("JKT", "KRW"):
        df = load(f"{s}_aq"); df.columns = [strip_unit(c) for c in df.columns]
        d = df.set_index("time").resample("D").mean().loc["2024-10-29":"2024-11-27", list(sp)]
        d.insert(0, "site", s); day.append(d)
    pd.concat(day).round(2).to_csv(DATA / "cams_step_daily_JKT_KRW.csv")
    # hourly step detection: largest hourly jump in PM2.5 around 12 Nov
    return t


def groundobs_cov():
    """Monthly coverage of valid hourly raw PM2.5 (QC Name == Valid and Raw Conc >= 0) per embassy monitor."""
    fr = []
    for f in sorted((RAW / "groundobs").glob("*_PM2.5_*_YTD.csv")):
        df = pd.read_csv(f)
        df["t"] = pd.to_datetime(df["Date (LT)"], format="%Y-%m-%d %I:%M %p")
        df["valid"] = (df["QC Name"] == "Valid") & (df["Raw Conc."] >= 0)
        fr.append(df)
    d = pd.concat(fr)
    d = d[(d.t >= "2023-12-12") & (d.t < "2026-12-13")]
    d["month"] = d.t.dt.strftime("%Y-%m")
    g = d.groupby(["Site", "month"]).agg(valid_hours=("valid", "sum"), rows=("valid", "size"))
    g["hours_in_month"] = [pd.Period(m).days_in_month * 24 for _, m in g.index]
    g["pct_valid"] = (100 * g.valid_hours / g.hours_in_month).round(1)
    g.to_csv(RAW / "groundobs_coverage_monthly.csv")
    return g.reset_index()


def report():
    inv = inventory(); v1 = v1_check(); st = cams_step(); gc = groundobs_cov()
    with open(DATA / "PROVENANCE_generated.md", "w") as o:
        o.write("## V1 overlap (max abs diff)\n" + v1.to_markdown(index=False) + "\n\n")
        o.write("## CAMS step table (pre = 29 Oct-11 Nov mean of daily means, post = 13-27 Nov)\n"
                + st.round(3).to_markdown(index=False) + "\n\n")
        o.write("## Missingness (files, vars with >0% missing)\n"
                + inv[inv.pct_missing > 0][["file", "variable", "pct_missing", "first_valid"]].to_markdown(index=False) + "\n\n")
        o.write("## Ground obs files\n" + gc.to_markdown(index=False) + "\n")
    log("report done")


STEPS = dict(P0weather=p0_weather, P0aq=p0_aq, P0stab=p0_stab, P1prev=p1_prev, P1obs=p1_obs, report=report)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=",".join(STEPS))
    ap.add_argument("--sites"); ap.add_argument("--no-early", action="store_true")
    a = ap.parse_args()
    SITES = a.sites.split(",") if a.sites else None; EARLY_ON = not a.no_early
    RAW.mkdir(parents=True, exist_ok=True)
    for k in a.only.split(","):
        log("==", k); STEPS[k]()
