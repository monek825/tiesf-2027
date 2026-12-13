"""Load raw hourly frame per site. Every new variable is optional."""
import re
import numpy as np
import pandas as pd
from . import xconfig as X


def _read_v1(fname):
    df = pd.read_csv(X.ROOT / fname, skiprows=3, parse_dates=["time"], index_col="time")
    df.columns = [re.sub(r"\s*\(.*\)\s*$", "", c) for c in df.columns]
    return df


def _read_new(path):
    df = pd.read_csv(path, parse_dates=[0], index_col=0)
    df.index.name = "time"
    df.columns = [re.sub(r"\s*\(.*\)\s*$", "", c) for c in df.columns]
    df.columns = [re.sub(r"^temperature_(\d+)hPa$", r"temperature_\1hPa", c) for c in df.columns]
    return df


def _extras(site):
    """Optional new files (everything but the main weather file / pre-AQ early file)."""
    out = []
    for p in sorted(list(X.RAW.glob(f"{site}_*.csv")) + list(X.RAW.glob(f"{site}ring?_*.csv"))):
        if p.name.endswith(("_weather.csv", "_weather_early.csv")):
            continue
        d = _read_new(p)
        m = re.search(r"ring[_-]?([NESW])", p.name, re.I)
        if m and "pm2_5" in d.columns:                       # one file per ring point
            d = d[["pm2_5"]].rename(columns={"pm2_5": f"ring_{m.group(1).upper()}_pm2_5"})
        out.append(d)
    return out


def load_raw(site):
    """Merged hourly raw frame (complete DatetimeIndex, local time, wind m/s, no fill)."""
    wx, aq = (_read_v1(f) for f in X.V1.LOCATIONS[site])
    df = wx.join(aq, how="outer")
    new = [X.RAW / f"{site}_weather.csv"]
    new = [_read_new(p) for p in new if p.exists()] + _extras(site)
    for d in new:
        add = d[[c for c in d.columns if c not in df.columns]]
        df = df.join(add, how="left")
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df.index.name = "time"
    for c in ("wind_speed_10m", "wind_gusts_10m", "wind_speed_100m"):
        if c in df:
            df[c] = df[c] / 3.6
    for tag, sp, di in (("10", "wind_speed_10m", "wind_direction_10m"), ("100", "wind_speed_100m", "wind_direction_100m")):
        if sp in df and di in df:
            rad = np.deg2rad(df[di])
            df[f"wind_u{tag}"], df[f"wind_v{tag}"] = -df[sp] * np.sin(rad), -df[sp] * np.cos(rad)
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    return df
