"""V3 shared pieces: thermodynamics, hard-constraint spec, thresholds. Reuses V2 (frozen) modules read-only."""
import re
import sys
from pathlib import Path
import numpy as np

V3 = Path(__file__).resolve().parents[1]
ROOT = V3.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from v2.src import xconfig as X  # noqa: E402

OUT = V3 / "outputs"
MODELS = OUT / "models"
SITES, HORIZONS, FOLDS, SEED = X.SITES, X.HORIZONS, X.FOLDS, X.SEED

# Fixed absolute hazard thresholds (independent of data). PM2.5: US EPA 2024 AQI "Very Unhealthy" lower breakpoint
# (24-h basis, applied hourly here -> exploratory). Tw: 26 C, lower end of the 25-28 C critical-Tw range reported for
# humid heat in young adults (Vecellio et al. 2022); 28/31/35 C never occur in these data (max 27.9 C).
PM_HAZ, TW_HAZ = 125.5, 26.0
TW_LAGS = [0, 1, 2, 3, 6, 12, 24, 48]


# ------------------------------------------------------------ thermodynamics
def es_hpa(t):
    """Saturation vapour pressure over water, Magnus (Alduchov & Eskridge 1996), hPa."""
    return 6.1094 * np.exp(17.625 * t / (t + 243.04))


def rh_from_t_td(t, td):
    return np.clip(100.0 * es_hpa(td) / es_hpa(t), 0.0, 100.0)


def stull_tw(t, rh):
    """Stull (2011) wet-bulb; this is the formula behind the Open-Meteo reference (max |diff| 0.19 K = input rounding)."""
    rh = np.clip(rh, 0.0, 100.0)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def tw_component(t_hat, dep_hat):
    """Constrained physical component: (T, dew-point depression) -> (T, Td, Tw) with Td <= Tw <= T by construction.
    dep is projected to >= 0 (no supersaturation); Stull Tw is projected onto [Td, T] (its fit error near saturation)."""
    dep = np.maximum(np.asarray(dep_hat, float), 0.0)
    t = np.asarray(t_hat, float)
    td = t - dep
    tw = np.clip(stull_tw(t, rh_from_t_td(t, td)), td, t)
    return t, td, tw


TW_TOL_BOUND, TW_TOL_ID = 0.05, 0.5   # K. bound tolerance; identity tolerance (>> 0.19 K reference rounding)


def thermo_flags(t, td, tw):
    """Thermodynamic inconsistencies of a (T, Td, Tw) forecast triple."""
    ident = stull_tw(t, rh_from_t_td(t, np.minimum(td, t)))
    return dict(supersat=td > t + TW_TOL_BOUND, tw_gt_t=tw > t + TW_TOL_BOUND, tw_lt_td=tw < td - TW_TOL_BOUND,
                identity=np.abs(tw - ident) > TW_TOL_ID)


# ------------------------------------------------------------ PM2.5 hard constraints (XH)
# Every feature that a controlled perturbation of rain / wind / BLH / upper-air temperature can change is either
# monotone-constrained with its textbook ceteris-paribus sign or removed. Signs: +1 = PM rises with the feature.
MONO_RULES = [
    (r"^precipitation_(lag\d+|sum24)$|^rain_(now|max\d+|acc\d+|spell)$", -1),   # below-cloud scavenging
    (r"^washout(6|24)$", +1),                                                  # fraction remaining after scavenging
    (r"^hours_since_rain$", +1),
    (r"^wind_speed_(10m|100m)_(lag\d+|mean24)$|^wind_gusts_10m_lag\d+$", -1),  # dilution / dispersion
    (r"^vc$|^vc_mean6$", -1),                                                  # ventilation coefficient BLH*U
    (r"^stagnant_h24$", +1),
    (r"^adv$", +1),                                                            # upwind advection term
    (r"^boundary_layer_height_(lag\d+|mean24)$", -1),                          # mixing volume
    (r"^temperature_925hPa_lag\d+$|^lapse_dt$|^inversion$", +1),               # static stability
]
DROP_RULES = r"^wind_[uv](10|100)_lag\d+$|^blh_tend3$"   # sign not physically fixed under the perturbation -> removed


def xh_columns(cols):
    keep = [c for c in cols if not re.search(DROP_RULES, c)]
    mono = {}
    for c in keep:
        for pat, s in MONO_RULES:
            if re.search(pat, c):
                mono[c] = s
                break
    return keep, mono


def thresholds(y_tr, now_tr):
    """Training-only: surge = P90 of positive training changes; high = P90 of training levels."""
    d = np.asarray(y_tr, float) - np.asarray(now_tr, float)
    d = d[np.isfinite(d)]
    return float(np.percentile(d[d > 0], 90)), float(np.nanpercentile(y_tr, 90))
