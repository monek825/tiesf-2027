"""Pure feature builder: build(raw, horizon) -> (frame, CONV, PHYS). Only raw values at <= origin feed
features (shift(k>=0), trailing rolling). Calendar features describe the TARGET time t+h (known in advance)."""
import numpy as np
import pandas as pd
import holidays
from . import xconfig as X


def _roll(s, w, how):
    return getattr(s.rolling(w, min_periods=w), how)()


def _hours_since(p, thr=0.5, cap=168):
    n = np.arange(len(p))
    last = pd.Series(np.where(p.to_numpy() >= thr, n, np.nan), index=p.index).ffill().to_numpy()
    out = np.where(np.isnan(last), np.where(n >= cap, cap, np.nan), np.minimum(n - last, cap))
    return pd.Series(out, index=p.index).where(p.notna())


def _spell(p, thr=0.1):
    wet = (p >= thr)
    run = wet.groupby((~wet).cumsum()).cumsum().astype(float)
    return run.where(p.notna())


def _adv(raw):
    """-(U . grad C) ~ (C_upwind - C_local) * U / dx, ug m-3 h-1. C_upwind: ring PM2.5 interpolated (circularly)
    toward the direction the wind comes from; U = 10 m speed (flow runs from that point to the site)."""
    if not all(f"ring_{r}_pm2_5" in raw for r in X.RINGS):
        return None
    theta = raw["wind_direction_10m"].to_numpy(float) % 360.0
    k = np.floor(theta / 90.0)
    frac = theta / 90.0 - k
    ring = np.column_stack([raw[f"ring_{r}_pm2_5"].to_numpy(float) for r in X.RINGS])   # N,E,S,W = 0,90,180,270
    dist = np.array([X.RING_DIST_KM[r] for r in X.RINGS]) * 1000.0
    with np.errstate(invalid="ignore"):
        ki = np.nan_to_num(k).astype(int) % 4
        kj = (ki + 1) % 4
        rows = np.arange(len(raw))
        c_up = (1 - frac) * ring[rows, ki] + frac * ring[rows, kj]
        dx = (1 - frac) * dist[ki] + frac * dist[kj]
        adv = (c_up - raw["pm2_5"].to_numpy(float)) * raw["wind_speed_10m"].to_numpy(float) / dx * 3600.0
    return pd.Series(adv, index=raw.index)


def build(raw, horizon):
    idx = raw.index
    has = lambda c: c in raw.columns  # noqa: E731
    pm = raw["pm2_5"]
    f = {"y": pm.shift(-horizon), "pm_now": pm}
    conv = {}
    for v in X.MET_LAG_VARS:
        if has(v):
            for k in X.LAGS:
                conv[f"{v}_lag{k}"] = raw[v].shift(k)
    for v, how in [("temperature_2m", "mean"), ("relative_humidity_2m", "mean"), ("wind_speed_10m", "mean"),
                   ("boundary_layer_height", "mean"), ("precipitation", "sum"), ("shortwave_radiation", "sum")]:
        conv[f"{v}_{how}24"] = _roll(raw[v], 24, how)
    for k in X.PM25_LAGS:
        conv[f"pm2_5_lag{k}"] = pm.shift(k)
    for how in ("mean", "max", "std"):
        conv[f"pm2_5_{how}24"] = _roll(pm, 24, how)
    for v in X.SPOT_VARS:
        if has(v):
            conv[f"{v}_lag0"] = raw[v]
            conv[f"{v}_mean24"] = _roll(raw[v], 24, "mean")
    for r in X.RINGS:
        if has(f"ring_{r}_pm2_5"):
            conv[f"ring_{r}_pm2_5_lag0"] = raw[f"ring_{r}_pm2_5"]
    tt = idx + pd.Timedelta(hours=horizon)                      # target time
    hod, doy = tt.hour.to_numpy(), tt.day_of_year.to_numpy()
    conv["hour_sin"], conv["hour_cos"] = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)
    conv["doy_sin"], conv["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    conv["dayofweek"] = tt.day_of_week.to_numpy()
    conv["is_weekend"] = (tt.day_of_week >= 5).astype(int)
    hol = holidays.Indonesia(years=sorted(set(tt.year)))
    conv["is_holiday"] = np.array([d in hol for d in tt.date]).astype(int)
    conv["blh_missing"] = raw["boundary_layer_height"].isna().astype(int).to_numpy()
    conv["cams_cycle"] = np.where(idx < X.CAMS_CYCLE_1, 0, np.where(idx < X.CAMS_CYCLE_2, 1, 2))

    P, T, RH, U = raw["precipitation"], raw["temperature_2m"], raw["relative_humidity_2m"], raw["wind_speed_10m"]
    blh = raw["boundary_layer_height"]
    lam = X.SCAV_A * np.power(P.clip(lower=0), X.SCAV_B)
    vc = blh * U
    stag = (U < X.STAGNANT_U).astype(float).where(U.notna())
    ph = {
        "rain_now": P, "rain_max3": _roll(P, 3, "max"), "rain_max6": _roll(P, 6, "max"),
        "rain_acc3": _roll(P, 3, "sum"), "rain_acc6": _roll(P, 6, "sum"),
        "rain_acc12": _roll(P, 12, "sum"), "rain_acc24": _roll(P, 24, "sum"),
        "rain_spell": _spell(P), "hours_since_rain": _hours_since(P),
        "washout6": np.exp(-_roll(lam, 6, "sum") * 3600.0), "washout24": np.exp(-_roll(lam, 24, "sum") * 3600.0),
        "vc": vc, "vc_mean6": _roll(vc, 6, "mean"), "stagnant_h24": _roll(stag, 24, "sum"),
    }
    adv = _adv(raw)
    if adv is not None:
        ph["adv"] = adv
    src = None
    if has("temperature_925hPa") and has("temperature_1000hPa"):
        d, src = raw["temperature_925hPa"] - raw["temperature_1000hPa"], "T925-T1000"
    elif has("temperature_850hPa"):
        d, src = raw["temperature_850hPa"] - T, "T850-T2m"
    if src:
        ph["lapse_dt"] = d
        ph["inversion"] = (d > 0).astype(float).where(d.notna())
    if has("soil_temperature_0_to_7cm"):
        ph["soil_minus_t2m"] = raw["soil_temperature_0_to_7cm"] - T
    ph["blh_tend3"] = blh - blh.shift(3)
    ph["sw_sum3"] = _roll(raw["shortwave_radiation"], 3, "sum")
    ph["growth_factor"] = (1 + X.KAPPA * RH.clip(upper=98) / (100 - RH.clip(upper=98))) ** (1 / 3)
    if has("dew_point_2m"):
        ph["dewpt_depr"] = T - raw["dew_point_2m"]
    ph["pm_co_ratio"] = pm / raw["carbon_monoxide"].where(raw["carbon_monoxide"] > 0)
    if has("ozone"):
        ph["ox"] = raw["nitrogen_dioxide"] + raw["ozone"]
    frame = pd.concat([pd.DataFrame(f), pd.DataFrame(conv, index=idx), pd.DataFrame(ph)], axis=1)
    frame.attrs["lapse_source"] = src
    return frame, list(conv), list(ph)
