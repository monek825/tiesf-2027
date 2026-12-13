"""Targets and features. Everything trailing: shift(k>=0), rolling(w, min_periods=w), no centre/fill."""
import numpy as np
import pandas as pd
import holidays
from . import config as C, physics as P


def _roll(s, w, how):
    return getattr(s.rolling(w, min_periods=w), how)()


def build(raw):
    """raw: merged hourly frame from data.load_location. Returns (frame, COMMON, PHYSICS).
    Frame index = forecast origin t; y_* = value at t+24h."""
    f = {}
    f["y_pm25"] = raw["pm2_5"].shift(-C.HORIZON)
    f["y_wb"] = raw["wet_bulb_temperature_2m"].shift(-C.HORIZON)
    common = {}
    for v in C.MET_LAG_VARS:
        for k in C.MET_LAGS:
            common[f"{v}_lag{k}"] = raw[v].shift(k)
    for v, how in [("temperature_2m", "mean"), ("relative_humidity_2m", "mean"),
                   ("wind_speed_10m", "mean"), ("boundary_layer_height", "mean"),
                   ("precipitation", "sum"), ("shortwave_radiation", "sum")]:
        common[f"{v}_{how}24"] = _roll(raw[v], 24, how)
    for k in C.PM25_LAGS:
        common[f"pm2_5_lag{k}"] = raw["pm2_5"].shift(k)
    for how in ("mean", "max", "std"):
        common[f"pm2_5_{how}24"] = _roll(raw["pm2_5"], 24, how)
    for v in ("pm10", "carbon_monoxide", "nitrogen_dioxide"):
        common[f"{v}_lag0"] = raw[v]
        common[f"{v}_mean24"] = _roll(raw[v], 24, "mean")
    for k in C.WB_LAGS:
        common[f"wet_bulb_temperature_2m_lag{k}"] = raw["wet_bulb_temperature_2m"].shift(k)
    idx = raw.index
    hod, doy = idx.hour.to_numpy(), idx.day_of_year.to_numpy()
    common["hour_sin"], common["hour_cos"] = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)
    common["doy_sin"], common["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    common["dayofweek"] = idx.day_of_week.to_numpy()
    common["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    hol = holidays.Indonesia(years=sorted(set(idx.year)))
    common["is_holiday"] = np.array([d in hol for d in idx.date]).astype(int)

    T, RH, U = raw["temperature_2m"], raw["relative_humidity_2m"], raw["wind_speed_10m"]
    tw = pd.Series(P.stull_wet_bulb(T, RH), index=idx)
    vpd = pd.Series(P.vpd_tetens(T, RH), index=idx)
    vc = pd.Series(P.ventilation_coefficient(raw["boundary_layer_height"], U), index=idx)
    stag = (U < C.STAGNANT_U).astype(float).where(U.notna())
    phys = {
        "stull_tw": tw, "stull_tw_max24": _roll(tw, 24, "max"), "stull_tw_mean72": _roll(tw, 72, "mean"),
        "wb_depression": T - tw,
        "vpd_tetens": vpd, "vpd_tetens_mean24": _roll(vpd, 24, "mean"),
        "vc": vc, "log10_vc": np.log10(vc.where(vc > 0)), "stagnant": stag,
        "stagnant_hours24": _roll(stag, 24, "sum"), "vc_mean24": _roll(vc, 24, "mean"),
        "scav_frac6": pd.Series(P.scavenging_fraction(raw["precipitation"], 6), index=idx),
        "scav_frac24": pd.Series(P.scavenging_fraction(raw["precipitation"], 24), index=idx),
        "hours_since_rain": pd.Series(P.hours_since_precip(raw["precipitation"]), index=idx),
    }
    frame = pd.concat([pd.DataFrame(f), pd.DataFrame(common), pd.DataFrame(phys)], axis=1)
    return frame, list(common), list(phys)
