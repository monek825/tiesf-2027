"""Train (1) XH: hard-constrained PGML for PM2.5, same rows/folds/hyperparameters/objectives as V2 XA/XB;
(2) wet-bulb systems: CONV = independent direct XGB for Tw, T, Td; PGML = XGB for T and dew-point depression + the
thermodynamic component (common.tw_component). Usage: python -m v3.src.train [pm|tw] [site] [h]"""
import json
import sys
import time
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from v3.src import common as C
from v2.src import xconfig as X, xdata, xfeatures, xmodels as M, xtrain

NONMET = ("pm2_5_", "ring_") + tuple(f"{v}_" for v in X.SPOT_VARS)


def xgb_fit(Xdf, y, w, val, tr, mono=None):
    kw = {} if mono is None else dict(monotone_constraints=tuple(int(mono.get(c, 0)) for c in Xdf.columns))
    es = XGBRegressor(**X.XGB_FIXED, n_estimators=X.XGB_MAX_TREES, early_stopping_rounds=X.XGB_PATIENCE, **kw)
    es.fit(Xdf[tr], y[tr], sample_weight=w[tr], eval_set=[(Xdf[val], y[val])], sample_weight_eval_set=[w[val]], verbose=False)
    n = int(es.best_iteration) + 1
    m = XGBRegressor(**X.XGB_FIXED, n_estimators=n, **kw)
    m.fit(Xdf, y, sample_weight=w, verbose=False)
    return m, n


def train_pm(site, h, log):
    raw = xdata.load_raw(site)
    frame, CONV, PHYS = xfeatures.build(raw, h)
    feats = json.loads((X.MODELS / f"{site}_h{h}_features.json").read_text())      # V2 post-drop feature lists
    cols, mono = C.xh_columns(feats["CONV"] + feats["PHYS"])
    (C.MODELS / f"{site}_h{h}_XH_features.json").write_text(json.dumps(dict(cols=cols, monotone=mono)))
    label = frame.index + pd.Timedelta(hours=h)
    rows = []
    for fold, s, e in X.FOLDS:
        trm, tem = xtrain.fold_masks(frame.index, h, s, e, frame["y"], frame["pm_now"])
        ytr = frame.loc[trm, "y"].to_numpy()
        tr_in, val_in = M.inner_split(label[trm])
        for obj in ("std", "wext"):
            t1 = time.time()
            m, n = xgb_fit(frame.loc[trm, cols], ytr, M.sample_weights(ytr, obj), val_in, tr_in, mono)
            m.save_model(str(C.MODELS / f"{site}_h{h}_{fold}_XH_{obj}.json"))
            te = frame[tem]
            rows.append(pd.DataFrame(dict(site=site, horizon=h, fold=fold, origin_time=te.index, model="XH", objective=obj,
                                          y_pred=m.predict(te[cols]))))
            log(f"PM {site} h{h} {fold} XH {obj} n={n} {time.time()-t1:.0f}s")
    return pd.concat(rows)


def tw_frame(site, h):
    raw = xdata.load_raw(site)
    frame, CONV, _ = xfeatures.build(raw, h)
    tw, t, td = raw["wet_bulb_temperature_2m"], raw["temperature_2m"], raw["dew_point_2m"]
    extra = {f"tw_lag{k}": tw.shift(k) for k in C.TW_LAGS}
    extra.update(tw_mean24=tw.rolling(24, min_periods=24).mean(), tw_max24=tw.rolling(24, min_periods=24).max())
    cols = [c for c in CONV if not c.startswith(NONMET)] + list(extra)
    f = pd.concat([frame[[c for c in cols if c in frame]], pd.DataFrame(extra)], axis=1)
    f["y_tw"], f["y_t"], f["y_td"] = tw.shift(-h), t.shift(-h), td.shift(-h)
    f["tw_now"], f["p_now"] = tw, raw["surface_pressure"]
    return f, cols


def train_tw(site, h, log):
    f, cols = tw_frame(site, h)
    (C.MODELS / f"{site}_h{h}_TW_features.json").write_text(json.dumps(cols))
    label = f.index + pd.Timedelta(hours=h)
    ok = f[["y_tw", "y_t", "y_td", "tw_now"]].notna().all(axis=1)
    rows = []
    for fold, s, e in X.FOLDS:
        trm = np.asarray(ok & (label <= s - pd.Timedelta(hours=X.EMBARGO)))
        tem = np.asarray(ok & (f.index >= s) & (f.index <= e))
        tr = f[trm]
        tr_in, val_in = M.inner_split(label[trm])
        thr = np.percentile(tr["y_tw"], 90)
        te = f[tem]
        for obj in ("std", "wext"):
            w = np.where(obj == "wext", 1.0 + X.WEXT_FACTOR * (tr["y_tw"].to_numpy() > thr), 1.0)
            pred = {}
            targets = {"tw": tr["y_tw"], "t": tr["y_t"], "td": tr["y_td"], "dep": tr["y_t"] - tr["y_td"]}
            for k, y in targets.items():
                t1 = time.time()
                m, n = xgb_fit(tr[cols], y.to_numpy(float), w, val_in, tr_in)
                m.save_model(str(C.MODELS / f"{site}_h{h}_{fold}_TW_{k}_{obj}.json"))
                pred[k] = m.predict(te[cols])
                log(f"TW {site} h{h} {fold} {k} {obj} n={n} {time.time()-t1:.0f}s")
            base = dict(site=site, horizon=h, fold=fold, origin_time=te.index, objective=obj, y_true=te["y_tw"].to_numpy(),
                        t_true=te["y_t"].to_numpy(), td_true=te["y_td"].to_numpy(), tw_now=te["tw_now"].to_numpy())
            rows.append(pd.DataFrame(dict(base, model="TW_CONV", tw_pred=pred["tw"], t_pred=pred["t"], td_pred=pred["td"])))
            t_, td_, tw_ = C.tw_component(pred["t"], pred["dep"])
            rows.append(pd.DataFrame(dict(base, model="TW_PGML", tw_pred=tw_, t_pred=t_, td_pred=td_)))
            rows.append(pd.DataFrame(dict(base, model="P", objective=obj, tw_pred=te["tw_now"].to_numpy(),
                                          t_pred=np.nan, td_pred=np.nan)))
    return pd.concat(rows)


def main(what=("pm", "tw"), sites=None, hs=None):
    C.MODELS.mkdir(parents=True, exist_ok=True)
    lf = open(C.OUT / "train.log", "a")
    log = lambda s: (print(s, flush=True), lf.write(s + "\n"), lf.flush())  # noqa: E731
    for what_ in what:
        for site in sites or C.SITES:
            for h in hs or C.HORIZONS:
                p = (train_pm if what_ == "pm" else train_tw)(site, h, log)
                p.to_csv(C.OUT / f"pred_{what_}_{site}_h{h}.csv.gz", index=False)


if __name__ == "__main__":
    a = sys.argv[1:]
    main((a[0],) if a else ("pm", "tw"), [a[1]] if len(a) > 1 else None, [int(a[2])] if len(a) > 2 else None)
