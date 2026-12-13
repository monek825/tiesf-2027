"""Physical-consistency perturbation tests (EXTREME_PLAN.md + Amendment 7). Conditional what-if tests, not forecast skill.
Perturb RAW hourly windows ending at eligible origins, rebuild features with xfeatures.build, compare predictions."""
import json
import re
import sys
import time
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from . import xconfig as X, xdata, xfeatures, xmodels as M, xtrain

OUTD = X.OUT
GRID_H = 49
TESTS = {  # name: (window hours, expectation: -1 => violation if pert > base+eps, +1 => violation if pert < base-eps)
    "A1": (3, -1), "A2": (3, -1), "A1_strict": (3, -1), "A2_strict": (3, -1), "B1": (6, -1), "C1": (6, -1), "C2": (6, +1)}
A_MM = {"A1": 2.0, "A2": 5.0, "A1_strict": 2.0, "A2_strict": 5.0}
MODELS = ["MLR", "RF", "XA", "XB", "XC"]
OBJS = ["std", "wext"]
WIND_COLS = ["wind_speed_10m", "wind_speed_100m", "wind_gusts_10m", "wind_u10", "wind_v10", "wind_u100", "wind_v100"]
# feature-name families that may legitimately change per perturbed variable (sanity assertion)
FAMILY = {"A": r"precip|rain|washout|spell|hours_since", "B": r"wind|vc|adv|stagnant|gust",
          "C1": r"boundary|blh|^vc|vc_mean", "C2": r"temperature_(925|850)hPa|lapse|inversion"}
FLAGS = ["upwind_gt_local", "rh_ge_95", "rain_lt_1", "fire_season", "pre_upgrade", "sea_breeze", "high_gust"]


# ---------------------------------------------------------------- pure helpers
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def window_mask(index, origins, w):
    """Boolean mask over index: True for the w hours ending at each origin (inclusive)."""
    pos = index.get_indexer(pd.DatetimeIndex(origins))
    m = np.zeros(len(index), bool)
    for p in pos:
        if p >= 0:
            m[max(p - w + 1, 0):p + 1] = True
    return m


def perturb(raw, test, origins, mag=None, cap=None):
    """Return a modified COPY of raw. Only the window ending at each origin and only the intended columns change.
    test in A (mag = mm/h added), B (mag = wind factor), C1 (mag = BLH factor), C2 (mag = K). cap: scalar (A, B dict
    per column) or Series per hour-of-day (C1) used to limit raised values (response curves)."""
    r = raw.copy()
    w = 3 if test.startswith("A") else 6
    m = window_mask(r.index, origins, w)
    if test.startswith("A"):
        add = A_MM.get(test, mag) if mag is None else mag
        if cap is not None:
            add = min(add, cap)
        for c in ("precipitation", "rain"):
            if c in r:
                r.loc[m, c] = r.loc[m, c] + add
    elif test == "B1" or test == "B":
        f = 1.5 if mag is None else mag
        for c in WIND_COLS:
            if c in r:
                sp = c if c.startswith(("wind_speed", "wind_gusts")) else (
                    "wind_speed_10m" if c.endswith("10") else "wind_speed_100m")
                ratio = pd.Series(f, index=r.index[m])
                if cap is not None and f > 1:     # per-value cap on the SPEED column; u/v scaled by the same ratio
                    v = raw.loc[m, sp]
                    ratio = np.minimum(f, np.maximum(1.0, cap[sp] / v.where(v > 0))).fillna(1.0)
                r.loc[m, c] = r.loc[m, c] * ratio
    elif test in ("C1", "BLH"):
        f = 1.5 if mag is None else mag
        new = r.loc[m, "boundary_layer_height"] * f
        if cap is not None and f > 1:
            capv = pd.Series(r.index[m].hour, index=r.index[m]).map(cap)
            new = np.minimum(new, np.maximum(r.loc[m, "boundary_layer_height"], capv))
        r.loc[m, "boundary_layer_height"] = new
    elif test in ("C2", "T"):
        k = 1.0 if mag is None else mag
        r.loc[m, cap] = r.loc[m, cap] + k          # cap = name of upper-level column
    else:
        raise ValueError(test)
    return r


def by_construction(changed_dirs, expect, monotone=None):
    """changed_dirs: {feature: set of signs (+1/-1) of its change}. expect: -1 (response must not rise) or +1.
    True iff every changed feature is monotone-constrained and each change pushes yhat the expected way."""
    monotone = M.MONOTONE if monotone is None else monotone
    if not changed_dirs:
        return False
    for c, ds in changed_dirs.items():
        if c not in monotone:
            return False
        if any(monotone[c] * d * expect < 0 for d in ds):
            return False
    return True


def changed_features(base, pert, origins, tol=1e-9):
    """{feature: set(signs)} where pert differs from base at the origins."""
    b, p = base.loc[origins], pert.loc[origins]
    out = {}
    for c in b.columns:
        d = (p[c].astype(float) - b[c].astype(float)).to_numpy()
        d = d[np.isfinite(d)]
        d = d[np.abs(d) > tol]
        if len(d):
            out[c] = set(np.sign(d).astype(int).tolist())
    return out


def check_changed_family(changed, test):
    fam = FAMILY["A" if test.startswith("A") else test if test in FAMILY else "B"]
    bad = [c for c in changed if not re.search(fam, c)]
    assert not bad, f"{test}: unexpected features changed {bad}"


def upwind_pm(raw):
    """Ring PM interpolated toward the wind-from direction (same scheme as xfeatures._adv). None if rings missing."""
    if not all(f"ring_{r}_pm2_5" in raw for r in X.RINGS):
        return None
    th = raw["wind_direction_10m"].to_numpy(float) % 360.0
    k = np.floor(th / 90.0)
    fr = th / 90.0 - k
    ring = np.column_stack([raw[f"ring_{r}_pm2_5"].to_numpy(float) for r in X.RINGS])
    ki = np.nan_to_num(k).astype(int) % 4
    rows = np.arange(len(raw))
    return pd.Series((1 - fr) * ring[rows, ki] + fr * ring[rows, (ki + 1) % 4], index=raw.index)


# ---------------------------------------------------------------- caps, grid, eligibility
def fold_caps(raw, train_idx):
    tr = raw.loc[train_idx]
    wet = tr["precipitation"][tr["precipitation"] >= 0.1]
    caps = dict(precip_p99=float(np.nanpercentile(tr["precipitation"], 99)), precip_wet_p99=float(np.nanpercentile(wet, 99)),
                gust_p90=float(np.nanpercentile(tr["wind_gusts_10m"], 90)))
    for c in ("wind_speed_10m", "wind_speed_100m", "wind_gusts_10m"):
        if c in tr:
            caps[c] = float(np.nanpercentile(tr[c], 99))
    caps["blh_p95"] = tr["boundary_layer_height"].groupby(tr.index.hour).quantile(0.95).to_dict()
    return caps


def grid_origins(test_index, start, end):
    """Systematic 49 h grid from the first test origin; returns (grid_times, valid mask)."""
    first = test_index[0]
    g = pd.date_range(first, end, freq=f"{GRID_H}h")
    return g, g.isin(test_index)


def eligibility(raw, test, origins, caps, upw, ring_ok, upper_col, apply_cap=True):
    """DataFrame indexed by origin: eligible bool + reason. origins: grid times (already target-valid)."""
    P, RH, CL = raw["precipitation"], raw["relative_humidity_2m"], raw["cloud_cover"]
    rows = []
    for t in origins:
        reason, note = "", ""
        if test.startswith("A"):
            strict = test.endswith("_strict")        # Amendment 8: relaxed rule is primary
            back, rh_min, cl_min = (24, 80, 60) if strict else (5, 70, 50)
            win = P.loc[t - pd.Timedelta(hours=back):t]
            capv = caps["precip_p99"] if strict else caps["precip_wet_p99"]
            if win.isna().any() or len(win) < back + 1:
                reason = "precip_missing"
            elif (win >= 0.1).any():
                reason = "not_dry_24h" if strict else "not_dry_6h"
            elif not (RH.get(t, np.nan) >= rh_min):
                reason = f"rh_lt_{rh_min}"
            elif not (CL.get(t, np.nan) >= cl_min):
                reason = f"cloud_lt_{cl_min}"
            elif apply_cap and A_MM[test] > capv:
                reason = "exceeds_training_p99"
        elif test == "B1":
            w = raw.loc[t - pd.Timedelta(hours=5):t, ["wind_speed_10m", "wind_speed_100m", "wind_gusts_10m"]]
            if w.isna().any().any():
                reason = "wind_missing"
            elif apply_cap and any((w[c] * 1.5 > caps[c]).any() for c in w.columns):
                reason = "exceeds_training_p99"
            elif ring_ok:
                u, pm = upw.get(t, np.nan), raw["pm2_5"].get(t, np.nan)
                if not np.isfinite(u) or not np.isfinite(pm):
                    reason = "upwind_missing"
                elif u > pm:
                    reason = "upwind_gt_local"
            else:
                note = "ring_unavailable"
        elif test == "C1":
            b = raw.loc[t - pd.Timedelta(hours=5):t, "boundary_layer_height"]
            if b.isna().any():
                reason = "blh_missing"
            elif apply_cap and (b * 1.5 > pd.Series(b.index.hour, index=b.index).map(caps["blh_p95"])).any():
                reason = "exceeds_hod_p95"
        elif test == "C2":
            if upper_col is None or raw.loc[t - pd.Timedelta(hours=5):t, upper_col].isna().any():
                reason = "upper_T_missing"
        rows.append(dict(origin_time=t, eligible=reason == "", reason=reason, b_note=note))
    return pd.DataFrame(rows).set_index("origin_time")


def flags_by_fold(S, el, rain_lt_1=False):
    if not len(el):
        return None
    return pd.concat([exception_flags(S.raw, S.frame, el.index[el.fold == f], S.upw, d["caps"], rain_lt_1)
                      for f, d in S.folds.items() if (el.fold == f).any()])


def exception_flags(raw, frame, origins, upw, caps, rain_lt_1=False):
    t = pd.DatetimeIndex(origins)
    r = raw.loc[t]
    d = r["wind_direction_10m"].to_numpy(float) % 360
    pm = r["pm2_5"].to_numpy(float)
    u = np.full(len(t), np.nan) if upw is None else upw.loc[t].to_numpy(float)
    f = pd.DataFrame(index=t)
    f["upwind_gt_local"] = u > pm
    f["rh_ge_95"] = r["relative_humidity_2m"].to_numpy(float) >= 95
    f["rain_lt_1"] = bool(rain_lt_1)
    f["fire_season"] = t.month.isin([8, 9, 10])
    f["pre_upgrade"] = frame.loc[t, "cams_cycle"].to_numpy() == 0
    f["sea_breeze"] = (t.hour >= 9) & (t.hour <= 18) & ((d >= 315) | (d <= 45))
    f["high_gust"] = r["wind_gusts_10m"].to_numpy(float) > caps["gust_p90"]
    return f.fillna(False).astype(bool)


# ---------------------------------------------------------------- models
def load_model(site, h, fold, mid, obj, cols):
    stem = X.MODELS / f"{site}_h{h}_{fold}_{mid}_{obj}"
    if mid in M.XGB_MODELS:
        m = XGBRegressor()
        m.load_model(str(stem) + ".json")
    else:
        m = joblib.load(str(stem) + ".joblib")
    return dict(model=m, cols=cols)


def models_available(site, h):
    return (X.MODELS / f"{site}_h{h}_features.json").exists() and \
        any(X.MODELS.glob(f"{site}_h{h}_F*_XC_std.json"))


# ---------------------------------------------------------------- pipeline
class SiteH:
    """Everything for one site x horizon: base raw/frame, per-fold caps, grid, eligibility."""

    def __init__(self, site, h, build=xfeatures.build, raw=None):
        self.site, self.h, self.build = site, h, build
        self.raw = xdata.load_raw(site) if raw is None else raw
        self.frame, self.CONV, self.PHYS = build(self.raw, h)
        b2, _, _ = build(self.raw.copy(), h)
        pd.testing.assert_frame_equal(self.frame, b2)           # base frame == rebuild of unmodified raw
        src = self.frame.attrs.get("lapse_source")
        self.upper = "temperature_925hPa" if src == "T925-T1000" else ("temperature_850hPa" if src else None)
        self.upw = upwind_pm(self.raw)
        self.ring_ok = self.upw is not None
        self.folds = {}
        for fold, s, e in X.FOLDS:
            trm, tem = xtrain.fold_masks(self.frame.index, h, s, e, self.frame["y"], self.frame["pm_now"])
            if not tem.any():
                continue
            tidx = self.frame.index[tem]
            g = pd.date_range(tidx[0], e, freq=f"{GRID_H}h")
            self.folds[fold] = dict(caps=fold_caps(self.raw, self.frame.index[trm]), grid=g,
                                    valid=g[g.isin(tidx)], missing=int((~g.isin(tidx)).sum()))

    def eligible_all(self, test, apply_cap=True):
        parts = []
        for fold, d in self.folds.items():
            el = eligibility(self.raw, test, d["valid"], d["caps"], self.upw, self.ring_ok, self.upper, apply_cap)
            el["fold"] = fold
            parts.append(el)
        return pd.concat(parts) if parts else pd.DataFrame()

    def variant(self, test, el, mag=None, cap_kind=None):
        """Perturb + rebuild once for all eligible origins; returns (pert_feature_subset, changed_dirs)."""
        org = el.index[el.eligible]
        if len(org) == 0:
            return None, {}
        raw_p = self._perturb(test, org, el, mag, cap_kind)
        pert, _, _ = self.build(raw_p, self.h)
        ch = changed_features(self.frame, pert, org)
        check_changed_family(ch, test)
        # only perturbed raw columns differ in raw
        diff = [c for c in self.raw.columns if not self.raw[c].equals(raw_p[c])]
        return pert.loc[org], ch, diff

    def _perturb(self, test, org, el, mag, cap_kind):
        if cap_kind is None:
            if test == "C2":
                return perturb(self.raw, "C2", org, mag, cap=self.upper)
            return perturb(self.raw, test, org, mag)
        # response-curve caps are per fold -> apply fold by fold on the same copy
        r = self.raw
        for fold, d in self.folds.items():
            o = [t for t in org if t in set(el.index[el.fold == fold])]
            if not o:
                continue
            c = d["caps"]
            cap = {"A": c["precip_wet_p99"], "B": {k: c[k] for k in ("wind_speed_10m", "wind_speed_100m", "wind_gusts_10m")},
                   "BLH": c["blh_p95"]}[cap_kind]
            r = perturb(r, {"A": "A2", "B": "B1", "BLH": "C1"}[cap_kind], o, mag, cap)
        return r


def run_tests(sites=None, horizons=None, curves=True, fast=False):
    sites, horizons = sites or X.SITES, horizons or X.HORIZONS
    res, cand, changed_rows, curve_rows, meta = [], [], [], [], []
    t0 = time.time()
    for site in sites:
        for h in horizons:
            if not models_available(site, h):
                print(f"models missing for {site} h{h}; skip", flush=True)
                continue
            S = SiteH(site, h)
            feats = json.loads((X.MODELS / f"{site}_h{h}_features.json").read_text())
            mcols = {m: (feats["CONV"] if m in ("MLR", "RF", "XA") else feats["CONV"] + feats["PHYS"]) for m in MODELS}
            variants = []   # (tag, test, mag, el, Xp, dirs)
            for test in TESTS:
                el = S.eligible_all(test)
                out = S.variant(test, el)
                Xp, ch = (out[0], out[1]) if out[0] is not None else (None, {})
                fl = flags_by_fold(S, el)
                variants.append(dict(tag=test, test=test, mag=np.nan, el=el, Xp=Xp, ch=ch, flags=fl, curve=None))
                cand.append(dict(site=site, horizon=h, test=test, n_grid=len(el) + sum(d["missing"] for d in S.folds.values()),
                                 n_eligible=int(el.eligible.sum()),
                                 reasons=json.dumps(dict(el.reason[~el.eligible].value_counts().to_dict(),
                                                         target_missing=sum(d["missing"] for d in S.folds.values()))),
                                 ring_note=el.b_note.iloc[0] if (test == "B1" and len(el)) else ""))
                changed_rows.append(dict(site=site, horizon=h, test=test,
                                         changed_features=json.dumps(sorted(ch)),
                                         xc_changed=json.dumps(sorted(set(ch) & set(mcols["XC"]))),
                                         xc_by_construction=by_construction({c: v for c, v in ch.items() if c in mcols["XC"]},
                                                                            TESTS[test][1]),
                                         perturbed_raw=json.dumps(out[2] if Xp is not None else [])))
            if curves and h == 12 and not fast:
                variants += curve_variants(S)
            print(f"{site} h{h}: variants built ({time.time()-t0:.0f}s)", flush=True)
            for fold in S.folds:
                for mid in MODELS:
                    for obj in OBJS:
                        if mid == "MLR" and obj != "std":
                            continue
                        need = [v for v in variants if v["Xp"] is not None and (obj == "std" or v["curve"] is None)]
                        if not need:
                            continue
                        fit = load_model(site, h, fold, mid, obj, mcols[mid])
                        for v in need:
                            o = v["el"].index[v["el"].eligible & (v["el"].fold == fold)]
                            if len(o) == 0:
                                continue
                            yb = M.predict(fit, S.frame.loc[o])
                            yp = M.predict(fit, v["Xp"].loc[o])
                            d = pd.DataFrame(dict(site=site, horizon=h, fold=fold, origin_time=o, model=mid, objective=obj,
                                                  tag=v["tag"], test=v["test"], mag=v["mag"], curve=v["curve"],
                                                  y_base=yb, y_pert=yp))
                            res.append(d.join(v["flags"], on="origin_time") if v["flags"] is not None else d)
                print(f"{site} h{h} {fold} predicted ({time.time()-t0:.0f}s)", flush=True)
    return (pd.concat(res, ignore_index=True) if res else pd.DataFrame()), pd.DataFrame(cand), pd.DataFrame(changed_rows)


CURVES = {"rain": ("A", [0.5, 1, 2, 5, 10], "A2"), "wind": ("B", [0.5, 0.75, 1.25, 1.5, 2], "B1"),
          "blh": ("BLH", [0.5, 0.75, 1.25, 1.5, 2], "C1"), "temp": (None, [-2, -1, 1, 2], "C2")}


def curve_variants(S):
    out = []
    for name, (ck, mags, test) in CURVES.items():
        el = S.eligible_all(test, apply_cap=False)
        for mg in mags:
            flags = flags_by_fold(S, el, rain_lt_1=(name == "rain" and mg < 1))
            o = S.variant("C2" if name == "temp" else test, el, mag=mg, cap_kind=ck)
            if o[0] is None:
                continue
            tt = "A2" if name == "rain" else test
            out.append(dict(tag=f"curve_{name}_{mg}", test=tt, mag=mg, el=el, Xp=o[0], ch={}, flags=flags, curve=name))
    return out


# ---------------------------------------------------------------- outputs
def add_violation(res):
    exp = res["test"].map(lambda t: TESTS[t][1])
    res["delta"] = res["y_pert"] - res["y_base"]
    res["eps"] = np.maximum(1.0, 0.02 * res["y_base"])
    # excess in the violating direction (positive = violating)
    res["excess"] = np.where(exp < 0, res["delta"], -res["delta"])
    res["violation"] = res["excess"] > res["eps"]
    res["any_flag"] = res[FLAGS].any(axis=1)
    return res


def summarise(res, cand, chg):
    main = res[res.curve.isna()]
    out = []
    bc = {(r.site, r.horizon, r.test): r.xc_by_construction for r in chg.itertuples()}
    cd = {(r.site, r.horizon, r.test): r for r in cand.itertuples()}
    for (mdl, obj, test, site, h), g in main.groupby(["model", "objective", "test", "site", "horizon"]):
        n, k = len(g), int(g.violation.sum())
        lo, hi = wilson(k, n)
        ng = g[~g.any_flag]
        nl, nh = wilson(int(ng.violation.sum()), len(ng))
        vm = g.loc[g.violation, "excess"]
        c = cd[(site, h, test)]
        out.append(dict(model=mdl, objective=obj, test=test, site=site, horizon=h, n_eligible=c.n_eligible, n_grid=c.n_grid,
                        n_excluded=c.n_grid - c.n_eligible, excluded_by_reason=c.reasons, ring_note=c.ring_note,
                        n_violations=k, violation_pct=100 * k / n, wilson95_lo=100 * lo, wilson95_hi=100 * hi,
                        median_violation=vm.median() if k else np.nan, max_violation=vm.max() if k else np.nan,
                        mean_delta=g.delta.mean(),
                        by_construction="zero_by_construction" if (mdl == "XC" and bc[(site, h, test)]) else "",
                        n_noflag=len(ng), n_viol_noflag=int(ng.violation.sum()),
                        violation_pct_noflag=100 * ng.violation.mean() if len(ng) else np.nan,
                        wilson95_lo_noflag=100 * nl, wilson95_hi_noflag=100 * nh))
    return pd.DataFrame(out)


def write_log(res, S_ctx):
    """One row per violation with raw before/after + context. S_ctx: {(site,h): SiteH-like with raw/frame/upw}."""
    v = res[res.violation & res.curve.isna()].copy()
    rows = []
    for (site, h), g in v.groupby(["site", "horizon"]):
        S = S_ctx[(site, h)]
        r = S.raw
        for t, gg in g.groupby("test"):
            o = pd.DatetimeIndex(gg.origin_time)
            b = pd.DataFrame(index=o)
            if t.startswith("A"):
                b["var_base"], b["var_pert"] = r.loc[o, "precipitation"].to_numpy(), r.loc[o, "precipitation"].to_numpy() + A_MM[t]
                b["var"] = "precipitation_at_origin_mm_h"
            elif t == "B1":
                b["var_base"], b["var_pert"] = r.loc[o, "wind_speed_10m"].to_numpy(), 1.5 * r.loc[o, "wind_speed_10m"].to_numpy()
                b["var"] = "wind_speed_10m_at_origin"
            elif t == "C1":
                b["var_base"], b["var_pert"] = r.loc[o, "boundary_layer_height"].to_numpy(), 1.5 * r.loc[o, "boundary_layer_height"].to_numpy()
                b["var"] = "boundary_layer_height_at_origin"
            else:
                c = S.upper
                b["var_base"], b["var_pert"] = r.loc[o, c].to_numpy(), r.loc[o, c].to_numpy() + 1.0
                b["var"] = f"{c}_at_origin"
            ctx = pd.DataFrame(dict(pm_now=r.loc[o, "pm2_5"].to_numpy(), wind_dir_10m=r.loc[o, "wind_direction_10m"].to_numpy(),
                                    wind_speed_10m=r.loc[o, "wind_speed_10m"].to_numpy(),
                                    rh=r.loc[o, "relative_humidity_2m"].to_numpy(),
                                    blh=r.loc[o, "boundary_layer_height"].to_numpy(),
                                    upwind_pm=(S.upw.loc[o].to_numpy() if S.upw is not None else np.nan)), index=o)
            m = gg.set_index("origin_time")
            rows.append(pd.concat([m, b.set_index(o), ctx], axis=1).reset_index(names="origin_time"))
    if not rows:
        return pd.DataFrame()
    log = pd.concat(rows, ignore_index=True)
    log["expected"] = log.test.map(lambda t: "y_pert <= y_base + eps" if TESTS[t][1] < 0 else "y_pert >= y_base - eps")
    keep = ["model", "objective", "test", "site", "horizon", "fold", "origin_time", "var", "var_base", "var_pert", "pm_now",
            "wind_dir_10m", "wind_speed_10m", "rh", "blh", "upwind_pm", "expected", "y_base", "y_pert", "delta", "eps",
            "violation"] + FLAGS
    return log[keep]


def case33(res):
    out = []
    m = res[(res.curve.isna()) & (res.horizon == 12)]
    for (site, test), g in m.groupby(["site", "test"]):
        piv = g.pivot_table(index=["fold", "origin_time"], columns=["model", "objective"], values=["y_base", "y_pert"])
        piv.columns = [f"{m_}_{o}_{k.split('_')[1]}" for k, m_, o in piv.columns]
        piv = piv.reset_index().sort_values("origin_time").reset_index(drop=True)
        k = max(len(piv) // 33, 1)
        sel = piv.iloc[::k].head(33).copy()
        sel.insert(0, "test", test)
        sel.insert(0, "site", site)
        sel["n_eligible"], sel["k"], sel["all_included"] = len(piv), k, len(piv) < 33
        out.append(sel)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def curves_table(res):
    c = res[res.curve.notna() & (res.objective == "std")]
    rows = []
    for (cv, site, mdl, mg), g in c.groupby(["curve", "site", "model", "mag"]):
        rows.append(dict(curve=cv, site=site, model=mdl, magnitude=mg, n=len(g), mean_delta=g.delta.mean(),
                         q25=g.delta.quantile(.25), q75=g.delta.quantile(.75)))
    t = pd.DataFrame(rows)
    zero = {"rain": 0.0, "wind": 1.0, "blh": 1.0, "temp": 0.0}
    z = [dict(curve=cv, site=s, model=m, magnitude=zero[cv], n=int(g.n.max()), mean_delta=0.0, q25=0.0, q75=0.0)
         for (cv, s, m), g in t.groupby(["curve", "site", "model"])]
    return pd.concat([t, pd.DataFrame(z)], ignore_index=True).sort_values(["curve", "site", "model", "magnitude"])


def md_tables(summ, chg, cand):
    L = ["# Physical-consistency perturbation tests (numbers only)", "",
         "Violation = ŷ_pert > ŷ_base + ε (A, B, C1) or ŷ_pert < ŷ_base − ε (C2); ε = max(1, 2 % of ŷ_base). "
         "Wext objective results are in consistency_summary.csv.", ""]
    s = summ[summ.objective == "std"]
    for h in X.HORIZONS:
        L += [f"## Violation % (Wilson 95 % CI), std objective, h = {h}", "",
              "| Test | Site | n elig | " + " | ".join(MODELS) + " |", "|---|---|---|" + "---|" * len(MODELS)]
        for (t, site), g in s[s.horizon == h].groupby(["test", "site"]):
            cells = []
            for m in MODELS:
                r = g[g.model == m]
                cells.append("-" if r.empty else f"{r.violation_pct.iloc[0]:.1f} [{r.wilson95_lo.iloc[0]:.1f}, {r.wilson95_hi.iloc[0]:.1f}]"
                             + (" (zero by construction)" if r.by_construction.iloc[0] else ""))
            L.append(f"| {t} | {site} | {g.n_eligible.iloc[0]} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Violation % excluding rows with any exception flag, std objective", "",
          "| Test | Site | h | " + " | ".join(MODELS) + " |", "|---|---|---|" + "---|" * len(MODELS)]
    for (t, site, h), g in s.groupby(["test", "site", "horizon"]):
        cells = [("-" if g[g.model == m].empty else f"{g[g.model == m].violation_pct_noflag.iloc[0]:.1f} (n={g[g.model == m].n_noflag.iloc[0]})")
                 for m in MODELS]
        L.append(f"| {t} | {site} | {h} | " + " | ".join(cells) + " |")
    L += ["", "## Median / max violation magnitude (µg/m³), std objective, h = 12", "",
          "| Test | Site | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
    for (t, site), g in s[s.horizon == 12].groupby(["test", "site"]):
        L.append(f"| {t} | {site} | " + " | ".join(
            "-" if g[g.model == m].empty else f"{g[g.model == m].median_violation.iloc[0]:.1f} / {g[g.model == m].max_violation.iloc[0]:.1f}"
            for m in MODELS) + " |")
    L += ["", "## Eligibility and exclusions (grid origins every 49 h)", "",
          "| Site | h | Test | grid | eligible | excluded by reason | B ring note |", "|---|---|---|---|---|---|---|"]
    for r in cand.itertuples():
        L.append(f"| {r.site} | {r.horizon} | {r.test} | {r.n_grid} | {r.n_eligible} | {r.reasons} | {r.ring_note} |")
    L += ["", "## Changed-feature set per test (XC feature space) and zero-by-construction", "",
          "| Site | h | Test | XC by construction | XC-visible changed features | All changed features | Raw columns modified |",
          "|---|---|---|---|---|---|---|"]
    for r in chg.itertuples():
        L.append(f"| {r.site} | {r.horizon} | {r.test} | {r.xc_by_construction} | {r.xc_changed} | {r.changed_features} | {r.perturbed_raw} |")
    return "\n".join(L) + "\n"


def main(fast=False):
    X.OUT.mkdir(parents=True, exist_ok=True)
    res, cand, chg = run_tests(fast=fast)
    if res.empty:
        print("no results (models missing)")
        return
    res = add_violation(res)
    summ = summarise(res, cand, chg)
    ctx = {(s, h): SiteH(s, h) for s, h in res[["site", "horizon"]].drop_duplicates().itertuples(index=False)}
    log = write_log(res, ctx)
    summ.to_csv(X.OUT / "consistency_summary.csv", index=False)
    log.to_csv(X.OUT / "inconsistency_log.csv", index=False)
    case33(res).to_csv(X.OUT / "case33.csv", index=False)
    cur = curves_table(res)
    cur.to_csv(X.OUT / "response_curves.csv", index=False)
    caps = {f"{s}_{h}_{f}": dict(precip_p99=d["caps"]["precip_p99"], precip_wet_p99=d["caps"]["precip_wet_p99"], gust_p90=d["caps"]["gust_p90"],
                                 wind10_p99=d["caps"].get("wind_speed_10m"))
            for (s, h), S in ctx.items() for f, d in S.folds.items()}
    (X.OUT / "response_caps.json").write_text(json.dumps(caps, indent=1))
    (X.OUT / "CONSISTENCY.md").write_text(md_tables(summ, chg, cand))
    from . import consistency_figures
    consistency_figures.make(cur, caps)
    print(summ[summ.objective == "std"][["model", "test", "site", "horizon", "n_eligible", "violation_pct"]].to_string())


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
