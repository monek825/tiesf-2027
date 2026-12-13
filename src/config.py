"""Paths, constants, folds, hyperparameters (fixed a priori, see EXPERIMENT_PLAN.md)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODELS_DIR = OUT / "models"
PROC = ROOT / "data" / "processed"

LOCATIONS = {
    "JKT": ("open-meteo-6.15S106.84E10m.csv", "open-meteo-6.20S106.80E10m.csv"),
    "KRW": ("open-meteo-6.29S107.25E15m.csv", "open-meteo-6.30S107.30E15m.csv"),
}
RAW_CSVS = [f for pair in LOCATIONS.values() for f in pair]

HORIZON = 24            # hours ahead
EMBARGO = 48            # hours, timestamp-based
SEED = 42
TARGETS = {"pm25": ("y_pm25", "pm2_5_lag0"), "wb": ("y_wb", "wet_bulb_temperature_2m_lag0")}

# (name, test_start, test_end_inclusive); F4 ends at last origin with valid target
FOLDS = [
    ("F1", pd.Timestamp("2025-01-01 00:00"), pd.Timestamp("2025-06-30 23:00")),
    ("F2", pd.Timestamp("2025-07-01 00:00"), pd.Timestamp("2025-12-31 23:00")),
    ("F3", pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-06-30 23:00")),
    ("F4", pd.Timestamp("2026-07-01 00:00"), pd.Timestamp("2026-12-31 23:00")),
]

# physics constants
STULL = dict(a=0.151977, b=8.313659, c=1.676331, d=0.00391838, e=0.023101, f=4.686035)
TETENS_A, TETENS_B, TETENS_C = 0.6108, 17.27, 237.3
STAGNANT_U = 3.2              # m/s
SCAV_A, SCAV_B = 8.4e-5, 0.79  # s^-1, P in mm/h
RAIN_EVENT_MM = 0.5
HOURS_SINCE_CAP = 168

MET_LAG_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
                "cloud_cover", "wind_speed_10m", "wind_dir_sin", "wind_dir_cos",
                "wind_gusts_10m", "shortwave_radiation", "boundary_layer_height",
                "soil_moisture_0_to_7cm"]
MET_LAGS = [0, 1, 3, 6, 12, 24]
PM25_LAGS = [0, 1, 2, 3, 6, 12, 24, 48, 72]
WB_LAGS = [0, 1, 2, 3, 6, 12, 24, 48]

RF_PARAMS = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33, max_samples=0.7,
                 n_jobs=-1, random_state=SEED)
XGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", random_state=SEED, n_jobs=-1)
MODEL_NAMES = ["M1_persistence", "M2_random_forest", "M3_xgboost", "M4_physics_xgboost"]
