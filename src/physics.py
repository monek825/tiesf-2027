"""Pure numpy physics functions. All take/return arrays; none look at future values
(windowed functions use trailing windows only)."""
import numpy as np
from . import config as C


def stull_wet_bulb(T, RH):
    """Wet-bulb temperature (deg C), Stull (2011) empirical fit, J. Appl. Meteor. Climatol. 50, 2267.
    Tw = T*atan(0.151977*(RH+8.313659)^0.5) + atan(T+RH) - atan(RH-1.676331)
         + 0.00391838*RH^1.5*atan(0.023101*RH) - 4.686035.
    RH is clipped to [5, 99] % before use (Stull validity; e.g. KRW has 4 h at RH=100 %). Valid RH 5-99 %, T -20..50 C, sea-level pressure; error roughly -1..+0.65 C. Not valid at
    RH near 100 % or low pressure; surface-pressure effect ignored."""
    s = C.STULL
    T, RH = np.asarray(T, float), np.clip(np.asarray(RH, float), 5.0, 99.0)  # RH clipped to Stull validity range
    return (T * np.arctan(s["a"] * np.sqrt(RH + s["b"])) + np.arctan(T + RH)
            - np.arctan(RH - s["c"]) + s["d"] * RH**1.5 * np.arctan(s["e"] * RH) - s["f"])


def vpd_tetens(T, RH):
    """Vapour pressure deficit (kPa), FAO-56 Tetens: es=0.6108*exp(17.27T/(T+237.3)); VPD=es*(1-RH/100).
    Valid for liquid water, roughly 0-50 C."""
    T, RH = np.asarray(T, float), np.asarray(RH, float)
    es = C.TETENS_A * np.exp(C.TETENS_B * T / (T + C.TETENS_C))
    return es * (1.0 - RH / 100.0)


def ventilation_coefficient(blh, u):
    """Ventilation coefficient VC = BLH (m) * wind speed (m/s), m^2/s. EMPIRICAL PROXY of
    dispersion capacity (commonly defined with mean mixed-layer wind; here 10 m wind, hourly)."""
    return np.asarray(blh, float) * np.asarray(u, float)


def scavenging_rate(P):
    """Washout rate Lambda = A*P^B (s^-1), P in mm/h; A=8.4e-5, B=0.79 (UK Met Office NAME,
    large-scale rain). EMPIRICAL PARAMETRISATION, aerosol-size dependent; to be literature-checked."""
    return C.SCAV_A * np.power(np.clip(np.asarray(P, float), 0, None), C.SCAV_B)


def scavenging_fraction(precip, window):
    """Fraction of aerosol remaining after first-order removal dC/dt=-Lambda*C integrated over the
    trailing `window` hours (inclusive of current hour), exp(-sum(Lambda_i*3600)). 1 with no rain.
    NaN until `window` hours of history exist. Ignores emission/transport/regeneration."""
    import pandas as pd
    lam = pd.Series(scavenging_rate(precip))
    return np.exp(-lam.rolling(window, min_periods=window).sum().to_numpy() * 3600.0)


def hours_since_precip(precip, threshold=C.RAIN_EVENT_MM, cap=C.HOURS_SINCE_CAP):
    """Hours since the last hour with precip >= threshold (0 if now), capped. NaN before the first
    event within the first `cap` hours (history unknown), trailing only."""
    p = np.asarray(precip, float)
    out = np.full(len(p), np.nan)
    last = None
    for i, v in enumerate(p):
        if v >= threshold:
            last = i
        if last is not None:
            out[i] = min(i - last, cap)
        elif i >= cap:
            out[i] = cap
    return out
