"""Load + merge weather and air-quality CSVs per location on a complete hourly index."""
import re
import numpy as np
import pandas as pd
from .config import ROOT, LOCATIONS


def _read(fname):
    df = pd.read_csv(ROOT / fname, skiprows=3, parse_dates=["time"], index_col="time")
    df.columns = [re.sub(r"\s*\(.*\)\s*$", "", c) for c in df.columns]  # strip units
    return df


def load_location(loc):
    """Merged raw frame, reindexed to the full hourly range (no fill). Wind in m/s."""
    wx, aq = (_read(f) for f in LOCATIONS[loc])
    df = wx.join(aq, how="outer")
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df.index.name = "time"
    for c in ("wind_speed_10m", "wind_gusts_10m"):
        df[c] = df[c] / 3.6                      # km/h -> m/s
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    return df
