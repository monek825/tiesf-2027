"""V1 audit (read-only on V1). Usage: .venv/bin/python v2/src/audit_v1.py <stage>...
stages: inv fit tune resid post. Outputs -> v2/outputs/v1_audit/. Seed 42 (V1 config)."""
import re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import config as C, data, features, models, validation  # V1, read-only

OUT = ROOT / "v2" / "outputs" / "v1_audit"; OUT.mkdir(parents=True, exist_ok=True)
POST = pd.Timestamp("2024-11-13 00:00")
_cache = {}


def load(loc):
    if loc not in _cache:
        raw = data.load_location(loc)
        fr, com, ph = features.build(raw)
        _cache[loc] = (raw, fr, com, ph)
    return _cache[loc]


def folds(loc, tkey, only=None):
    _, fr, _, _ = load(loc)
    ycol, pcol = C.TARGETS[tkey]
    ok = fr[ycol].notna().to_numpy()
    for name, tr, te in validation.fold_masks(fr.index, ok):
        if only and name not in only: continue
        yield name, tr, te & fr[pcol].notna().to_numpy()


def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))

# ---------------------------------------------------------------- 1 inventory
PHYS_DEF = {
    "stull_tw": "Stull (2011) wet-bulb from T,RH (RH clipped 5-99), at t",
    "stull_tw_max24": "trailing 24 h max of stull_tw", "stull_tw_mean72": "trailing 72 h mean of stull_tw",
    "wb_depression": "T2m - stull_tw", "vpd_tetens": "vapour pressure deficit (FAO-56 Tetens) from T,RH at t",
    "vpd_tetens_mean24": "trailing 24 h mean VPD", "vc": "ventilation coeff BLH*U10 at t",
    "log10_vc": "log10(vc)", "stagnant": "1 if U10 < 3.2 m/s at t",
    "stagnant_hours24": "trailing 24 h count of stagnant hours", "vc_mean24": "trailing 24 h mean vc",
    "scav_frac6": "exp(-sum 6 h of 8.4e-5*P^0.79*3600) rain-scavenging remaining fraction",
    "scav_frac24": "same over trailing 24 h", "hours_since_rain": "hours since last hour with P>=0.5 mm (cap 168)"}
GROUP = {"temperature_2m": "met", "relative_humidity_2m": "met", "precipitation": "met", "surface_pressure": "met",
         "cloud_cover": "met", "wind_speed_10m": "met", "wind_dir_sin": "met", "wind_dir_cos": "met",
         "wind_gusts_10m": "met", "shortwave_radiation": "met", "boundary_layer_height": "met",
         "soil_moisture_0_to_7cm": "met", "pm2_5": "pm25_history", "wet_bulb_temperature_2m": "wb_history",
         "pm10": "other_aq", "carbon_monoxide": "other_aq", "nitrogen_dioxide": "other_aq"}


def describe(name, phys):
    if name in PHYS_DEF: return "physics", PHYS_DEF[name], np.nan, np.nan
    m = re.fullmatch(r"(.+)_lag(\d+)", name)
    if m: return GROUP[m[1]], f"{m[1]} at t-{m[2]}h", int(m[2]), 1
    m = re.fullmatch(r"(.+)_(mean|sum|max|std)(24)", name)
    if m: return GROUP[m[1]], f"trailing {m[3]}h {m[2]} of {m[1]}", 0, 24
    cal = {"hour_sin": "sin(2pi*hour/24)", "hour_cos": "cos(2pi*hour/24)", "doy_sin": "sin(2pi*doy/365.25)",
           "doy_cos": "cos(2pi*doy/365.25)", "dayofweek": "day of week 0-6", "is_weekend": "Sat/Sun flag",
           "is_holiday": "Indonesian public holiday flag"}
    return "calendar", cal[name], np.nan, np.nan


def stage_inv():
    rows, red = [], []
    for loc in C.LOCATIONS:
        raw, fr, com, ph = load(loc)
        masks = {n: tr for n, tr, _ in folds(loc, "pm25")}
        for c in com + ph:
            g, d, lag, win = describe(c, c in ph)
            r = dict(location=loc, feature=c, set="PHYSICS" if c in ph else "COMMON", group=g, definition=d,
                     lag_h=lag, window_h=win, nan_overall=fr[c].isna().mean())
            for n, tr in masks.items(): r[f"nan_train_{n}"] = fr.loc[tr, c].isna().mean()
            rows.append(r)
        tr = masks["F4"]; X = fr.loc[tr]
        ranks = X[com + ph].rank()
        cm = ranks.corr()
        idx = np.where(tr)[0]; cut = idx[int(len(idx) * 0.75)]
        a, b = np.zeros(len(fr), bool), np.zeros(len(fr), bool); a[idx[idx < cut]] = True; b[idx[idx >= cut]] = True
        for p in ph:
            s = cm.loc[p, com].abs().sort_values(ascending=False)
            ok = fr[p].notna().to_numpy()
            r2 = {}
            for nm, mk in [("linear", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(1.0))),
                           ("tree", lambda: HistGradientBoostingRegressor(max_iter=150, random_state=C.SEED))]:
                m = mk().fit(fr.loc[a & ok, com], fr.loc[a & ok, p])
                pr = m.predict(fr.loc[b & ok, com]); y = fr.loc[b & ok, p].to_numpy()
                r2[nm] = 1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2)
            red.append(dict(location=loc, physics_feature=p, max_abs_spearman=s.iloc[0], most_correlated_common=s.index[0],
                            top3=";".join(f"{k}:{v:.2f}" for k, v in s.iloc[:3].items()),
                            r2_linear_from_common=r2["linear"], r2_tree_from_common=r2["tree"]))
        log(f"inv {loc} done")
    pd.DataFrame(rows).to_csv(OUT / "feature_inventory.csv", index=False)
    pd.DataFrame(red).to_csv(OUT / "redundancy.csv", index=False)

# ---------------------------------------------------------------- 3 fit diagnostics
def mk_models():
    return {"M2_random_forest": (models.make_rf, "com"), "M3_xgboost": (models.make_xgb, "com"),
            "M4_physics_xgboost": (models.make_xgb, "all")}


def stage_fit():
    diag, lc, trees = [], [], []
    for loc in C.LOCATIONS:
        _, fr, com, ph = load(loc)
        for tkey, (ycol, _) in C.TARGETS.items():
            for fold, tr, te in folds(loc, tkey, only=("F1", "F4")):
                idx = np.where(tr)[0]; yte = fr.loc[te, ycol]
                for mname, (mk, cs) in mk_models().items():
                    cols = com if cs == "com" else com + ph
                    for frac in (0.25, 0.5, 0.75, 1.0):
                        sel = idx[len(idx) - int(len(idx) * frac):]
                        Xs, ys = fr.iloc[sel][cols], fr.iloc[sel][ycol]
                        m = mk()
                        xg = mname != "M2_random_forest"
                        if xg:
                            m.set_params(eval_metric="mae")
                            m.fit(Xs, ys, eval_set=[(Xs, ys), (fr[te][cols], yte)], verbose=False) if frac == 1.0 else m.fit(Xs, ys)
                        else:
                            m.fit(Xs, ys)
                        trm, tem = mae(ys, m.predict(Xs)), mae(yte, m.predict(fr[te][cols]))
                        lc.append(dict(location=loc, target=tkey, fold=fold, model=mname, frac=frac, n_train=len(sel),
                                       train_mae=trm, test_mae=tem))
                        if frac == 1.0:
                            diag.append(dict(location=loc, target=tkey, fold=fold, model=mname, n_train=len(sel),
                                             n_test=int(te.sum()), train_mae=trm, test_mae=tem, gap=tem - trm, ratio=tem / trm))
                            if xg:
                                ev = m.evals_result()
                                a, b = ev["validation_0"]["mae"], ev["validation_1"]["mae"]
                                for k in list(range(0, len(a), 10)) + [len(a) - 1]:
                                    trees.append(dict(location=loc, target=tkey, fold=fold, model=mname, n_trees=k + 1,
                                                      train_mae=a[k], test_mae_DIAGNOSTIC=b[k]))
                    log(f"fit {loc} {tkey} {fold} {mname}")
        pd.DataFrame(diag).to_csv(OUT / "fit_diagnostics.csv", index=False)
        pd.DataFrame(lc).to_csv(OUT / "learning_curve.csv", index=False)
        pd.DataFrame(trees).to_csv(OUT / "xgb_trees_curve.csv", index=False)
    plot_fit()


def plot_fit():
    lc = pd.read_csv(OUT / "learning_curve.csv"); col = {"M2_random_forest": "C0", "M3_xgboost": "C1", "M4_physics_xgboost": "C2"}
    fig, ax = plt.subplots(4, 2, figsize=(10, 12), sharex=True)
    for i, (loc, t) in enumerate([(l, t) for l in C.LOCATIONS for t in C.TARGETS]):
        for j, f in enumerate(("F1", "F4")):
            a = ax[i, j]
            for m, g in lc[(lc.location == loc) & (lc.target == t) & (lc.fold == f)].groupby("model"):
                a.plot(g.frac * 100, g.test_mae, "-o", c=col[m], label=m[:2] + " test")
                a.plot(g.frac * 100, g.train_mae, "--", c=col[m], alpha=.6)
            a.set_title(f"{loc} {t} {f}", fontsize=9); a.set_ylabel("MAE")
    ax[0, 0].legend(fontsize=7); ax[-1, 0].set_xlabel("% of most-recent training data (dashed = train MAE)")
    ax[-1, 1].set_xlabel("% of most-recent training data"); fig.tight_layout(); fig.savefig(OUT / "learning_curves.png", dpi=110); plt.close(fig)
    tr = pd.read_csv(OUT / "xgb_trees_curve.csv"); d = pd.read_csv(OUT / "fit_diagnostics.csv")
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for i, loc in enumerate(C.LOCATIONS):
        for j, f in enumerate(("F1", "F4")):
            a = ax[i, j]
            for m, g in tr[(tr.location == loc) & (tr.target == "pm25") & (tr.fold == f)].groupby("model"):
                a.plot(g.n_trees, g.test_mae_DIAGNOSTIC, c=col[m], label=m[:2] + " test"); a.plot(g.n_trees, g.train_mae, "--", c=col[m], alpha=.6)
            rf = d[(d.location == loc) & (d.target == "pm25") & (d.fold == f) & (d.model == "M2_random_forest")].test_mae.iloc[0]
            a.axhline(rf, c="C0", ls=":", label="M2 RF test"); a.set_title(f"{loc} pm25 {f}  (test curve = DIAGNOSTIC only)", fontsize=8)
    ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "xgb_trees_curve.png", dpi=110); plt.close(fig)


def stage_tune():
    XG = {"base_d6_cs0.8_mcw5": {}, "d3": dict(max_depth=3), "cs0.33": dict(colsample_bytree=0.33),
          "d3_cs0.33_mcw20": dict(max_depth=3, colsample_bytree=0.33, min_child_weight=20)}
    RF = {"base_msl5_mf0.33": {}, "msl20": dict(min_samples_leaf=20), "mf0.1": dict(max_features=0.1)}
    rows = []
    for loc in C.LOCATIONS:
        _, fr, com, _ = load(loc); lab = fr.index + pd.Timedelta(hours=C.HORIZON)
        for fold, tr, te in folds(loc, "pm25", only=("F1", "F4")):
            vstart = fr.index[tr].max() - pd.Timedelta(days=90) + pd.Timedelta(hours=1)
            inner = tr & (lab <= vstart - pd.Timedelta(hours=C.EMBARGO)); val = tr & (fr.index >= vstart)
            Xi, yi, Xv, yv = fr[inner][com], fr.loc[inner, "y_pm25"], fr[val][com], fr.loc[val, "y_pm25"]
            Xf, yf, Xt, yt = fr[tr][com], fr.loc[tr, "y_pm25"], fr[te][com], fr.loc[te, "y_pm25"]
            for nm, p in XG.items():
                mk = lambda: models.make_xgb().set_params(n_estimators=800, eval_metric="mae", **p)
                a = mk().fit(Xi, yi, eval_set=[(Xv, yv)], verbose=False).evals_result()["validation_0"]["mae"]
                b = mk().fit(Xf, yf, eval_set=[(Xt, yt)], verbose=False).evals_result()["validation_0"]["mae"]
                bi = int(np.argmin(a))
                rows.append(dict(location=loc, fold=fold, family="XGB(M3 feats)", config=nm, n_inner=int(inner.sum()), n_val=int(val.sum()),
                                 best_iter_on_val=bi + 1, val_mae_best=a[bi], val_mae_at600=a[599], test_mae_at_valbest_DIAG=b[bi], test_mae_at600_DIAG=b[599],
                                 test_best_iter_DIAG=int(np.argmin(b)) + 1, test_mae_min_DIAG=min(b)))
                log(f"tune {loc} {fold} {nm}")
            for nm, p in RF.items():
                v = mae(yv, models.make_rf().set_params(**p).fit(Xi, yi).predict(Xv))
                t = mae(yt, models.make_rf().set_params(**p).fit(Xf, yf).predict(Xt))
                rows.append(dict(location=loc, fold=fold, family="RF(M2)", config=nm, n_inner=int(inner.sum()), n_val=int(val.sum()),
                                 val_mae_best=v, test_mae_at_valbest_DIAG=t))
                log(f"tune {loc} {fold} {nm}")
            pd.DataFrame(rows).to_csv(OUT / "tune_inner_validation.csv", index=False)
    d = pd.DataFrame(rows); d["val_selected"] = d.groupby(["location", "fold", "family"]).val_mae_best.transform("min") == d.val_mae_best
    d.to_csv(OUT / "tune_inner_validation.csv", index=False)

# ---------------------------------------------------------------- 4 residuals
def stage_resid():
    P = pd.read_csv(ROOT / "outputs" / "predictions.csv", parse_dates=["origin_time", "target_time"])
    P = P[P.model.isin(["M2_random_forest", "M4_physics_xgboost", "M3_xgboost"])].copy(); P["res"] = P.y_pred - P.y_true
    for loc in C.LOCATIONS:
        raw = load(loc)[0]; r6 = raw.precipitation.rolling(6, min_periods=6).sum()
        m = P.location == loc; P.loc[m, "rain6h"] = np.where(r6.reindex(P.loc[m, "origin_time"]).to_numpy() >= 0.1, "rain_prev6h", "dry_prev6h")
    P["hour"] = P.target_time.dt.hour; P["month"] = P.target_time.dt.month
    rows = []
    def add(dim, grp, g):
        for (loc, t, mod), h in g:
            rows.append(dict(dimension=dim, group=grp(h) if callable(grp) else None, location=loc, target=t, model=mod))
    for (loc, t, mod), g in P.groupby(["location", "target", "model"]):
        g = g.copy(); g["decile"] = pd.qcut(g.y_true, 10, labels=False, duplicates="drop") + 1
        for dim, key in [("decile", "decile"), ("hour", "hour"), ("month", "month"), ("rain6h", "rain6h"), ("fold", "fold")]:
            for k, h in g.groupby(key):
                rows.append(dict(dimension=dim, group=k, location=loc, target=t, model=mod, n=len(h), mean_y_true=h.y_true.mean(),
                                 bias=h.res.mean(), mae=h.res.abs().mean(), rmse=np.sqrt((h.res ** 2).mean())))
        b = np.polyfit(g.y_true, g.y_pred, 1)
        rows.append(dict(dimension="calibration_slope_ypred_on_ytrue", group="all", location=loc, target=t, model=mod, n=len(g), bias=b[0], mae=b[1]))
    S = pd.DataFrame(rows).dropna(subset=["n"]); S.to_csv(OUT / "residual_summary.csv", index=False)
    col = {"M2_random_forest": "C0", "M3_xgboost": "C1", "M4_physics_xgboost": "C2"}
    for dim, fn, xl in [("decile", "residual_by_decile.png", "decile of y_true (10 = highest PM2.5)"), ("hour", "residual_by_hour.png", "hour of target time (WIB)")]:
        fig, ax = plt.subplots(2, 2, figsize=(10, 7))
        for j, loc in enumerate(C.LOCATIONS):
            for i, tgt in enumerate(["pm25", "wb"]):
                for mod, g in S[(S.dimension == dim) & (S.location == loc) & (S.target == tgt)].groupby("model"):
                    ax[i, j].plot(g.group.astype(float), g.bias, "-o", ms=3, c=col[mod], label=mod[:2])
                ax[i, j].axhline(0, c="k", lw=.5); ax[i, j].set_title(f"{loc} {tgt}: bias (pred - true)", fontsize=9)
                ax[i, j].set_xlabel(xl, fontsize=8)
        ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / fn, dpi=110); plt.close(fig)
    ac = []
    for (loc, t, mod, f), g in P[P.model != "M3_xgboost"].groupby(["location", "target", "model", "fold"]):
        s = g.set_index("origin_time").res.asfreq("h")
        for k in range(1, 49): ac.append(dict(location=loc, target=t, model=mod, fold=f, lag=k, acf=s.autocorr(k)))
    A = pd.DataFrame(ac).groupby(["location", "target", "model", "lag"]).acf.mean().reset_index(); A.to_csv(OUT / "residual_acf.csv", index=False)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    for j, loc in enumerate(C.LOCATIONS):
        for i, tgt in enumerate(["pm25", "wb"]):
            for mod, g in A[(A.location == loc) & (A.target == tgt)].groupby("model"): ax[i, j].plot(g.lag, g.acf, c=col[mod], label=mod[:2])
            ax[i, j].set_title(f"{loc} {tgt} residual ACF (mean over folds)", fontsize=9); ax[i, j].set_ylim(0, 1)
    ax[0, 0].legend(); fig.tight_layout(); fig.savefig(OUT / "residual_acf.png", dpi=110); plt.close(fig)
    # CAMS upgrade: test origins are all >= 2025, so compare the DATA before/after instead
    up = []
    for loc in C.LOCATIONS:
        raw = load(loc)[0]
        for lab, s in [("pre", raw[raw.index < POST]), ("post", raw[raw.index >= POST]),
                       ("30d_before", raw[(raw.index >= POST - pd.Timedelta(days=30)) & (raw.index < POST)]),
                       ("30d_after", raw[(raw.index >= POST) & (raw.index < POST + pd.Timedelta(days=30))])]:
            r = dict(location=loc, period=lab, n=len(s))
            for v in ("pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide"):
                r.update({f"{v}_mean": s[v].mean(), f"{v}_p90": s[v].quantile(.9), f"{v}_std": s[v].std()})
            r["pm25_over_pm10"] = s.pm2_5.mean() / s.pm10.mean(); r["pm25_diurnal_amp"] = s.groupby(s.index.hour).pm2_5.mean().agg(lambda x: x.max() - x.min())
            up.append(r)
    pd.DataFrame(up).to_csv(OUT / "cams_upgrade_shift.csv", index=False)
    log("resid done; test origins min = " + str(P.origin_time.min()))

# ---------------------------------------------------------------- 5 post-upgrade
def stage_post():
    V = pd.read_csv(ROOT / "outputs" / "predictions.csv", parse_dates=["origin_time"]); V = V[(V.target == "pm25")]
    rows, ae = [], []
    for loc in C.LOCATIONS:
        _, fr, com, ph = load(loc)
        for fold, tr, te in folds(loc, "pm25", only=("F2", "F3", "F4")):
            trp = tr & (fr.index >= POST); yte = fr.loc[te, "y_pm25"]
            for mname, (mk, cs) in mk_models().items():
                cols = com if cs == "com" else com + ph
                p = mk().fit(fr[trp][cols], fr.loc[trp, "y_pm25"]).predict(fr[te][cols])
                v = V[(V.location == loc) & (V.fold == fold) & (V.model == mname)]
                assert (v.origin_time.to_numpy() == fr.index[te].to_numpy()).all()
                e1, e2 = np.abs(v.y_pred.to_numpy() - v.y_true.to_numpy()), np.abs(p - yte.to_numpy())
                rows.append(dict(location=loc, fold=fold, model=mname, n_train_v1=int(tr.sum()), n_train_post=int(trp.sum()), n_test=int(te.sum()),
                                 mae_v1=e1.mean(), mae_post=e2.mean(), delta=e2.mean() - e1.mean(), rel_pct=100 * (e2.mean() / e1.mean() - 1)))
                ae.append(pd.DataFrame(dict(location=loc, fold=fold, model=mname, e1=e1, e2=e2)))
                log(f"post {loc} {fold} {mname}")
    D = pd.DataFrame(rows); A = pd.concat(ae)
    for (loc, mname), g in A.groupby(["location", "model"]):
        D.loc[len(D)] = dict(location=loc, fold="F2-F4", model=mname, n_test=len(g), mae_v1=g.e1.mean(), mae_post=g.e2.mean(),
                             delta=g.e2.mean() - g.e1.mean(), rel_pct=100 * (g.e2.mean() / g.e1.mean() - 1))
    D.to_csv(OUT / "post_upgrade_sensitivity.csv", index=False)
    print(D.round(3).to_string())


if __name__ == "__main__":
    for s in sys.argv[1:]: globals()["stage_" + s]()
