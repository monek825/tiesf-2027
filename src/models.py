"""M1 persistence, M2 random forest, M3 XGB (common), M4 XGB (common + physics)."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from . import config as C


def m1_persistence(X, persist_col):
    return X[persist_col].to_numpy()


def make_rf():
    return RandomForestRegressor(**C.RF_PARAMS)


def make_xgb():
    return XGBRegressor(**C.XGB_PARAMS)
