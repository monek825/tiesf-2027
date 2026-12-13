"""P, MLR, RF, XA, XB, XC. XC = XB + monotone constraints on mechanism terms only."""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from . import xconfig as X

MONOTONE = {"washout6": 1, "washout24": 1, "vc": -1, "vc_mean6": -1, "adv": 1,
            "lapse_dt": 1, "inversion": 1, "pm2_5_lag0": 1}
XGB_MODELS = ("XA", "XB", "XC")


def monotone_vector(cols):
    return tuple(int(MONOTONE.get(c, 0)) for c in cols)


def inner_split(label_time):
    """Inner val = last 90 days of training label times; inner train ends 48 h (label time) before it."""
    lt = pd.DatetimeIndex(label_time)
    start = lt.max() - pd.Timedelta(days=X.INNER_VAL_DAYS)
    return (lt <= start - pd.Timedelta(hours=X.EMBARGO)), (lt > start)


def sample_weights(y, objective, ref_y=None):
    """wext: w = 1 + 4*1[y > P90(ref_y)], ref_y = training labels."""
    y = np.asarray(y, float)
    if objective != "wext":
        return np.ones(len(y))
    return 1.0 + X.WEXT_FACTOR * (y > np.nanpercentile(ref_y if ref_y is not None else y, 90))


def _xgb(model_id, cols, **kw):
    p = dict(X.XGB_FIXED, **kw)
    if model_id == "XC":
        p["monotone_constraints"] = monotone_vector(cols)
    return XGBRegressor(**p)


def fit(model_id, Xdf, y, w, inner_val_mask, inner_train_mask=None):
    """Returns dict(model, n_trees, cols). inner_* only used by XGB (early stopping, patience 50, max 1500)."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    cols = list(Xdf.columns)
    if model_id == "MLR":
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LinearRegression())
        m.fit(Xdf, y)
        return dict(model=m, n_trees=None, cols=cols)
    if model_id == "RF":
        m = RandomForestRegressor(**X.RF_PARAMS)
        m.fit(Xdf, y, sample_weight=w)
        return dict(model=m, n_trees=m.n_estimators, cols=cols)
    val = np.asarray(inner_val_mask, bool)
    tr = ~val if inner_train_mask is None else np.asarray(inner_train_mask, bool)
    es = _xgb(model_id, cols, n_estimators=X.XGB_MAX_TREES, early_stopping_rounds=X.XGB_PATIENCE)
    es.fit(Xdf[tr], y[tr], sample_weight=w[tr], eval_set=[(Xdf[val], y[val])],
           sample_weight_eval_set=[w[val]], verbose=False)
    n = int(es.best_iteration) + 1
    m = _xgb(model_id, cols, n_estimators=n)
    m.fit(Xdf, y, sample_weight=w, verbose=False)
    return dict(model=m, n_trees=n, cols=cols)


def predict(fitted, Xdf):
    return fitted["model"].predict(Xdf[fitted["cols"]])


def save(fitted, stem):
    """stem = path without suffix. XGB -> .json, RF/MLR -> .joblib."""
    if isinstance(fitted["model"], XGBRegressor):
        fitted["model"].save_model(str(stem) + ".json")
    else:
        joblib.dump(fitted["model"], str(stem) + ".joblib", compress=3)
