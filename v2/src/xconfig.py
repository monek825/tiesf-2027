"""Config for the extreme-event experiment (v2/EXTREME_PLAN.md + Amendments). V1 config is imported read-only."""
import sys
from pathlib import Path
import pandas as pd

V2 = Path(__file__).resolve().parents[1]
ROOT = V2.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import config as V1  # noqa: E402  (frozen V1 config, read-only)

RAW = V2 / "data" / "raw"
PROC = V2 / "data" / "processed"
OUT = V2 / "outputs" / "extreme"
MODELS = OUT / "models"

SITES = ["JKT", "KRW"]
HORIZONS = [12, 24]
FOLDS = V1.FOLDS
EMBARGO = V1.EMBARGO            # 48 h
SEED = 42
INNER_VAL_DAYS = 90
MIN_NONNAN = 0.70               # drop a variable if > 30 % NaN in training data

# Upwind ring PM2.5 points: bearing (deg, from site) and distance (km); verify vs v2/data/raw/*ring*.meta.json.
RING_BEARING = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}
RING_DIST_KM = {r: 55.6 for r in "NESW"}   # rings are 0.5 deg from the AQ point (JKTringN lat -5.7 vs -6.2)
RINGS = list(RING_BEARING)

# optional raw variables (absent file/column -> dropped + logged)
OPTIONAL_RAW = ["temperature_925hPa", "temperature_850hPa", "temperature_1000hPa", "ammonia",
                "aerosol_optical_depth", "dust"] + [f"ring_{r}_pm2_5" for r in RINGS]

CAMS_CYCLE_1 = pd.Timestamp("2024-11-12 12:00")
CAMS_CYCLE_2 = pd.Timestamp("2026-05-12 12:00")

STAGNANT_U = V1.STAGNANT_U
SCAV_A, SCAV_B = V1.SCAV_A, V1.SCAV_B
KAPPA = 0.3

MET_LAG_VARS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
                "cloud_cover", "wind_speed_10m", "wind_u10", "wind_v10", "wind_speed_100m", "wind_u100",
                "wind_v100", "wind_gusts_10m", "wind_dir_sin", "wind_dir_cos", "shortwave_radiation",
                "boundary_layer_height", "soil_moisture_0_to_7cm", "soil_temperature_0_to_7cm",
                "temperature_925hPa", "temperature_850hPa", "temperature_1000hPa"]
LAGS = [0, 1, 3, 6, 12, 24]
PM25_LAGS = V1.PM25_LAGS
SPOT_VARS = ["pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone", "ammonia",
             "aerosol_optical_depth", "dust"]       # lag0 + 24 h mean

RF_PARAMS = dict(V1.RF_PARAMS)
XGB_FIXED = dict(max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=5, reg_lambda=1.0, tree_method="hist", random_state=SEED, n_jobs=-1)
XGB_MAX_TREES, XGB_PATIENCE = 1500, 50
WEXT_FACTOR = 4.0

# Amendment 3: BLH has a 6-month gap in 2024; keep BLH-derived features (indicator blh_missing, no imputation)
SPARSE_EXEMPT = ("boundary_layer_height", "blh_", "vc")
