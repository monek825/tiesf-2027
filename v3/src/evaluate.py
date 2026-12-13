"""V3 evaluation: extreme/compound metrics, paired block bootstrap, controlled perturbation tests (V2 protocol, reused),
thermodynamic checks, inconsistency log, consolidated table, figures. EXPLORATORY (test period seen in V1/V2)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from v3.src import common as C
from v3.src.train import tw_frame
from v2.src import xconfig as X, xmodels as M, consistency as K, xtrain

OUT = C.OUT
PM_MODELS = {"XA": "CONV", "XB": "PGML-features", "XC": "PGML-partial-monotone (V2)", "XH": "PGML-hard (V3)"}
TW_MODELS = {"TW_CONV": "CONV", "TW_PGML": "PGML-hard (V3)"}
SYSTEMS = {"CONV": ("XA", "TW_CONV"), "PGML-hard": ("XH", "TW_PGML")}
TESTS = ["A1", "A2", "B1", "C1", "C2"]
TEST_NAME = {"A1": "rain +2 mm/h", "A2": "rain +5 mm/h", "B1": "wind x1.5", "C1": "BLH x1.5", "C2": "inversion +1 K"}
RNG = np.random.default_rng(C.SEED)


# ------------------------------------------------------------ loading
def load_pm():
    v2 = pd.read_csv(X.OUT / "predictions.csv.gz", parse_dates=["origin_time"])
    base = v2[v2.model == "P"][["site", "horizon", "fold", "origin_time", "y_true", "pm_now", "surge_thr", "high_thr"]]
    xh = pd.concat([pd.read_csv(OUT / f"pred_pm_{s}_h{h}.csv.gz", parse_dates=["origin_time"])
                    for s in C.SITES for h in C.HORIZONS])
    key = ["site", "horizon", "fold", "origin_time"]
    xh = xh.merge(base, on=key, how="left", validate="many_to_one")
    assert xh.y_true.notna().all()
    pm = pd.concat([v2[v2.model.isin(["P", "XA", "XB", "XC"])], xh], ignore_index=True)
    for (s, h, f), g in pm.groupby(["site", "horizon", "fold"]):      # identical evaluation rows
        ref = np.sort(g[g.model == "P"].origin_time.to_numpy())
        for _, gg in g.groupby(["model", "objective"]):
            assert np.array_equal(np.sort(gg.origin_time.to_numpy()), ref), (s, h, f)
    return pm


def load_tw():
    tw = pd.concat([pd.read_csv(OUT / f"pred_tw_{s}_h{h}.csv.gz", parse_dates=["origin_time"])
                    for s in C.SITES for h in C.HORIZONS], ignore_index=True)
    thr = []
    for s in C.SITES:
        for h in C.HORIZONS:
            f, _ = tw_frame(s, h)
            ok = f[["y_tw", "y_t", "y_td", "tw_now"]].notna().all(axis=1)
            for fold, st, _e in X.FOLDS:
                tr = f[ok & (f.index + pd.Timedelta(hours=h) <= st - pd.Timedelta(hours=X.EMBARGO))]
                sthr, hthr = C.thresholds(tr.y_tw, tr.tw_now)
                thr.append(dict(site=s, horizon=h, fold=fold, surge_thr=sthr, high_thr=hthr))
    thr = pd.DataFrame(thr)
    thr.to_csv(OUT / "thresholds_tw.csv", index=False)
    return tw.merge(thr, on=["site", "horizon", "fold"])


# ------------------------------------------------------------ metrics
def ev_flags(y, now, pred, kind, thr):
    if kind == "surge":
        return (y - now) > thr, (pred - now) > thr
    return y >= thr, pred >= thr


def event_metrics(d, y, now, pred, kinds):
    """kinds: {name: (kind, threshold column or scalar)}; d holds the columns."""
    e = np.abs(d[pred] - d[y])
    out = dict(n=len(d), mae=e.mean())
    for name, (kind, thr) in kinds.items():
        t = d[thr] if isinstance(thr, str) else thr
        o, p = ev_flags(d[y], d[now], d[pred], kind, t)
        no, npd = int(o.sum()), int(p.sum())
        out.update({f"{name}_n": no, f"{name}_mae": e[o].mean() if no else np.nan,
                    f"{name}_miss_pct": 100 * (o & ~p).sum() / no if no else np.nan,
                    f"{name}_false_alarms": int((p & ~o).sum()),
                    f"{name}_far_pct": 100 * (p & ~o).sum() / npd if npd else np.nan})
    return out


PM_KINDS = {"pm_surge": ("surge", "surge_thr"), "pm_high": ("level", "high_thr"), "pm_hazard": ("level", C.PM_HAZ)}
TW_KINDS = {"tw_surge": ("surge", "surge_thr"), "tw_high": ("level", "high_thr"), "tw_hazard": ("level", C.TW_HAZ)}


def metrics_tables(pm, tw):
    rows = []
    for (s, h, m, o), g in pm.groupby(["site", "horizon", "model", "objective"]):
        rows.append(dict(target="PM2.5", site=s, horizon=h, model=m, objective=o,
                         **event_metrics(g, "y_true", "pm_now", "y_pred", PM_KINDS)))
    for (s, h, m, o), g in tw.groupby(["site", "horizon", "model", "objective"]):
        r = event_metrics(g, "y_true", "tw_now", "tw_pred", TW_KINDS)
        if m != "P":
            fl = C.thermo_flags(g.t_pred.to_numpy(), g.td_pred.to_numpy(), g.tw_pred.to_numpy())
            anyv = np.logical_or.reduce(list(fl.values()))
            r.update({f"thermo_{k}_pct": 100 * v.mean() for k, v in fl.items()}, thermo_any_pct=100 * anyv.mean())
        rows.append(dict(target="Tw", site=s, horizon=h, model=m, objective=o, **r))
    return pd.DataFrame(rows)


def compound(pm, tw):
    key = ["site", "horizon", "fold", "origin_time", "objective"]
    rows, ep = [], []
    for sysname, (pmm, twm) in SYSTEMS.items():
        a = pm[pm.model == pmm][key + ["y_true", "pm_now", "y_pred", "surge_thr"]]
        b = tw[tw.model == twm][key + ["y_true", "tw_now", "tw_pred", "surge_thr"]]
        j = a.merge(b, on=key, suffixes=("_pm", "_tw"))
        j["obs"] = ((j.y_true_pm - j.pm_now) > j.surge_thr_pm) & ((j.y_true_tw - j.tw_now) > j.surge_thr_tw)
        j["pred"] = ((j.y_pred - j.pm_now) > j.surge_thr_pm) & ((j.tw_pred - j.tw_now) > j.surge_thr_tw)
        j["system"] = sysname
        ep.append(j)
        for (s, h, o), g in j.groupby(["site", "horizon", "objective"]):
            ob, pr = g.obs, g.pred
            rows.append(dict(system=sysname, site=s, horizon=h, objective=o, n_rows=len(g), compound_n=int(ob.sum()),
                             compound_pm_mae=(g.y_pred - g.y_true_pm).abs()[ob].mean(),
                             compound_tw_mae=(g.tw_pred - g.y_true_tw).abs()[ob].mean(),
                             compound_miss_pct=100 * (ob & ~pr).sum() / max(ob.sum(), 1),
                             compound_false_alarms=int((pr & ~ob).sum()),
                             compound_far_pct=100 * (pr & ~ob).sum() / pr.sum() if pr.sum() else np.nan))
    return pd.DataFrame(rows), pd.concat(ep, ignore_index=True)


# ------------------------------------------------------------ paired moving-block bootstrap (7-day blocks)
def boot_diff(t, a, b, mask, n=2000):
    """Mean over mask of a minus mean of b, resampling 7-day blocks of origin time. Returns est, lo, hi."""
    blk = (pd.DatetimeIndex(t) - pd.Timestamp("2025-01-01")).days // 7
    df = pd.DataFrame(dict(blk=blk, a=a * mask, b=b * mask, m=mask.astype(float))).groupby("blk").sum()
    A, B, Mk = df.a.to_numpy(), df.b.to_numpy(), df.m.to_numpy()
    est = A.sum() / Mk.sum() - B.sum() / Mk.sum()
    idx = RNG.integers(0, len(df), size=(n, len(df)))
    mm = Mk[idx].sum(1)
    d = (A[idx].sum(1) - B[idx].sum(1)) / np.where(mm > 0, mm, np.nan)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return est, lo, hi


def bootstrap(pm, tw, ep):
    key = ["site", "horizon", "fold", "origin_time", "objective"]
    rows = []
    def add(target, metric, s, h, o, j, ea, eb, mask):  # noqa: E306
        est, lo, hi = boot_diff(j.origin_time, ea, eb, mask)
        rows.append(dict(target=target, metric=metric, comparison="PGML-hard minus CONV", site=s, horizon=h, objective=o,
                         n=int(mask.sum()), diff=est, ci95_lo=lo, ci95_hi=hi, significant=not (lo <= 0 <= hi)))
    for (pa, pb, tgt, df, y, now, pred) in [("XH", "XA", "PM2.5", pm, "y_true", "pm_now", "y_pred"),
                                            ("XB", "XA", "PM2.5 (features)", pm, "y_true", "pm_now", "y_pred"),
                                            ("TW_PGML", "TW_CONV", "Tw", tw, "y_true", "tw_now", "tw_pred")]:
        j = df[df.model == pa].merge(df[df.model == pb][key + [pred]], on=key, suffixes=("", "_b"))
        for (s, h, o), g in j.groupby(["site", "horizon", "objective"]):
            ea, eb = (g[pred] - g[y]).abs().to_numpy(), (g[pred + "_b"] - g[y]).abs().to_numpy()
            obs = ((g[y] - g[now]) > g.surge_thr).to_numpy()
            add(tgt, "overall_mae", s, h, o, g, ea, eb, np.ones(len(g), bool))
            add(tgt, "surge_mae", s, h, o, g, ea, eb, obs)
            ma = (((g[pred] - g[now]) <= g.surge_thr).to_numpy() * 100.0)
            mb = (((g[pred + "_b"] - g[now]) <= g.surge_thr).to_numpy() * 100.0)
            add(tgt, "surge_miss_pct", s, h, o, g, ma, mb, obs)
    c, p = ep[ep.system == "CONV"], ep[ep.system == "PGML-hard"]
    j = p.merge(c[key + ["pred"]], on=key, suffixes=("", "_b"))
    for (s, h, o), g in j.groupby(["site", "horizon", "objective"]):
        ob = g.obs.to_numpy()
        if ob.sum() >= 5:
            add("Compound", "compound_miss_pct", s, h, o, g, (~g.pred.to_numpy()) * 100.0, (~g.pred_b.to_numpy()) * 100.0, ob)
    return pd.DataFrame(rows)


# ------------------------------------------------------------ controlled perturbation tests (V2 protocol, unchanged)
def perturbation_tests():
    res, chg, ctx = [], [], {}
    for site in C.SITES:
        for h in C.HORIZONS:
            S = K.SiteH(site, h)
            ctx[(site, h)] = S
            f2 = json.loads((X.MODELS / f"{site}_h{h}_features.json").read_text())
            fh = json.loads((C.MODELS / f"{site}_h{h}_XH_features.json").read_text())
            cols = {"XA": f2["CONV"], "XB": f2["CONV"] + f2["PHYS"], "XC": f2["CONV"] + f2["PHYS"], "XH": fh["cols"]}
            mono = {"XC": M.MONOTONE, "XH": fh["monotone"]}
            var = {}
            for t in TESTS:
                el = S.eligible_all(t)
                Xp, ch, _ = S.variant(t, el)
                var[t] = (el, Xp, K.flags_by_fold(S, el))
                for mdl in ("XA", "XB", "XC", "XH"):
                    sub = {c: v for c, v in ch.items() if c in cols[mdl]}
                    chg.append(dict(site=site, horizon=h, test=t, model=mdl, n_eligible=int(el.eligible.sum()),
                                    changed=json.dumps(sorted(sub)),
                                    by_construction=K.by_construction(sub, K.TESTS[t][1], mono[mdl]) if mdl in mono else False))
            for fold in S.folds:
                for mdl in ("XA", "XB", "XC", "XH"):
                    for obj in ("std", "wext"):
                        m = XGBRegressor()
                        d = X.MODELS if mdl != "XH" else C.MODELS
                        m.load_model(str(d / f"{site}_h{h}_{fold}_{mdl}_{obj}.json"))
                        for t, (el, Xp, fl) in var.items():
                            o = el.index[el.eligible & (el.fold == fold)]
                            if len(o) == 0:
                                continue
                            dd = pd.DataFrame(dict(site=site, horizon=h, fold=fold, origin_time=o, model=mdl, objective=obj,
                                                   tag=t, test=t, mag=np.nan, curve=np.nan,
                                                   y_base=m.predict(S.frame.loc[o, cols[mdl]]),
                                                   y_pert=m.predict(Xp.loc[o, cols[mdl]])))
                            res.append(dd.join(fl, on="origin_time"))
            print(f"perturbation {site} h{h} done", flush=True)
    res = K.add_violation(pd.concat(res, ignore_index=True))
    return res, pd.DataFrame(chg), ctx


def observed_rain_rises(pm, ctx):
    """Informational, NOT violations: test cases where observed PM2.5 rose although rain fell between origin and target,
    with the co-occurring mechanisms that can explain a rise (transport, stagnation, shallow BL, humidity, sea breeze)."""
    rows = []
    base = pm[pm.model == "P"]
    for (s, h), g in base.groupby(["site", "horizon"]):
        S = ctx[(s, h)]
        r = S.raw
        rain = r.precipitation.rolling(h, min_periods=h).sum().shift(-h)        # rain in (t, t+h]
        o = pd.DatetimeIndex(g.origin_time)
        rr = rain.reindex(o).to_numpy()
        rise = (g.y_true.to_numpy() - g.pm_now.to_numpy()) > 0
        sel = (rr >= 2.0) & rise
        if not sel.any():
            continue
        oo = o[sel]
        tt = oo + pd.Timedelta(hours=h)
        up = S.upw.reindex(tt).to_numpy() if S.upw is not None else np.full(len(tt), np.nan)
        blh_p25 = r.boundary_layer_height.loc[:"2024-12-31"].quantile(0.25)
        d = pd.DataFrame(dict(site=s, horizon=h, origin_time=oo, rain_next_h_mm=rr[sel], pm_now=g.pm_now.to_numpy()[sel],
                              pm_target=g.y_true.to_numpy()[sel],
                              upwind_gt_local_at_target=up > g.y_true.to_numpy()[sel],
                              stagnant_at_target=r.wind_speed_10m.reindex(tt).to_numpy() < X.STAGNANT_U,
                              shallow_blh_at_target=r.boundary_layer_height.reindex(tt).to_numpy() < blh_p25,
                              rh_ge_95_at_target=r.relative_humidity_2m.reindex(tt).to_numpy() >= 95,
                              sea_breeze_at_target=(tt.hour >= 9) & (tt.hour <= 18) & (
                                  (r.wind_direction_10m.reindex(tt).to_numpy() % 360 >= 315) |
                                  (r.wind_direction_10m.reindex(tt).to_numpy() % 360 <= 45))))
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    mech = [c for c in d.columns if c.endswith("_at_target")]
    d["any_mechanism"] = d[mech].any(axis=1)
    d["classification"] = "informational_not_violation"
    return d


# ------------------------------------------------------------ main
def main():
    pm, tw = load_pm(), load_tw()
    met = metrics_tables(pm, tw)
    met.to_csv(OUT / "metrics_v3.csv", index=False)
    comp, ep = compound(pm, tw)
    comp.to_csv(OUT / "metrics_compound.csv", index=False)
    bs = bootstrap(pm, tw, ep)
    bs.to_csv(OUT / "bootstrap_v3.csv", index=False)
    res, chg, ctx = perturbation_tests()  # ~min; deterministic
    chg.to_csv(OUT / "constraint_coverage.csv", index=False)
    res.to_csv(OUT / "perturbation_results.csv.gz", index=False)
    summ = (res.groupby(["model", "objective", "test", "site", "horizon"])
            .agg(n=("violation", "size"), n_viol=("violation", "sum"), max_excess=("excess", "max")).reset_index())
    summ["viol_pct"] = 100 * summ.n_viol / summ.n
    summ.to_csv(OUT / "perturbation_summary.csv", index=False)
    # inconsistency log: perturbation violations + Tw thermodynamic violations + informational rain rises
    plog = K.write_log(res, ctx)
    plog.insert(0, "kind", "perturbation_violation")
    twl = tw[tw.model != "P"].copy()
    fl = C.thermo_flags(twl.t_pred.to_numpy(), twl.td_pred.to_numpy(), twl.tw_pred.to_numpy())
    for k, v in fl.items():
        twl[k] = v
    twl = twl[np.logical_or.reduce([twl[k] for k in fl])]
    twl.insert(0, "kind", "thermodynamic_violation")
    plog.to_csv(OUT / "inconsistency_log.csv", index=False)
    twl.to_csv(OUT / "inconsistency_log_thermo.csv", index=False)
    rr = observed_rain_rises(pm, ctx)
    rr.to_csv(OUT / "observed_rain_rises_not_violations.csv", index=False)
    consolidated(met, comp, summ, chg, bs, rr)
    figures(met, comp, summ, ep)


def sel(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def _f(x, d=1):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def consolidated(met, comp, summ, chg, bs, rr):
    """One table. Columns are 'JKT | KRW'. Physical inconsistency = pooled % of controlled-perturbation cases that
    moved against physics (5 tests) for PM; % of forecasts breaking thermodynamic identities/bounds for Tw."""
    bc = chg.groupby("model").by_construction.all()
    rows = []
    for h in C.HORIZONS:
        for obj in ("std", "wext"):
            for label, pmm, twm, sysn in [("Conventional ML", "XA", "TW_CONV", "CONV"),
                                          ("PGML physics features (V2)", "XB", None, None),
                                          ("PGML partial monotone (V2)", "XC", None, None),
                                          ("PGML hard-constrained (V3)", "XH", "TW_PGML", "PGML-hard")]:
                def g(target, model, col, d=1):  # noqa: E306
                    if model is None:
                        return "–"
                    v = [sel(met, target=target, model=model, objective=obj, horizon=h, site=s)[col]
                         for s in C.SITES]
                    return " \\| ".join(_f(x.iloc[0] if len(x) else np.nan, d) for x in v)
                def cp(col, d=1):  # noqa: E306
                    if sysn is None:
                        return "–"
                    return " \\| ".join(_f(sel(comp, system=sysn, objective=obj, horizon=h, site=s)[col].iloc[0], d)
                                        for s in C.SITES)
                ps = sel(summ, model=pmm, objective=obj, horizon=h)
                pv = " \\| ".join(_f(100 * ps[ps.site == s].n_viol.sum() / ps[ps.site == s].n.sum(), 1) for s in C.SITES)
                if pmm == "XH" and bc.get("XH", False):
                    pv += " (by construction)"
                rows.append({"h": h, "training": obj, "model": label,
                             "PM MAE all": g("PM2.5", pmm, "mae"), "PM surge MAE": g("PM2.5", pmm, "pm_surge_mae"),
                             "PM surge missed %": g("PM2.5", pmm, "pm_surge_miss_pct"),
                             "PM surge false alarms (n)": g("PM2.5", pmm, "pm_surge_false_alarms", 0),
                             "PM ≥125.5 MAE": g("PM2.5", pmm, "pm_hazard_mae"),
                             "PM ≥125.5 missed %": g("PM2.5", pmm, "pm_hazard_miss_pct"),
                             "Tw MAE all": g("Tw", twm, "mae", 2), "Tw surge MAE": g("Tw", twm, "tw_surge_mae", 2),
                             "Tw surge missed %": g("Tw", twm, "tw_surge_miss_pct"),
                             "Tw surge false alarms (n)": g("Tw", twm, "tw_surge_false_alarms", 0),
                             "Tw ≥26 °C missed %": g("Tw", twm, "tw_hazard_miss_pct"),
                             "Compound PM MAE": cp("compound_pm_mae"), "Compound Tw MAE": cp("compound_tw_mae", 2),
                             "Compound missed %": cp("compound_miss_pct"), "Compound false alarms (n)": cp("compound_false_alarms", 0),
                             "PM inconsistency %": pv,
                             "Tw thermo inconsistency %": g("Tw", twm, "thermo_any_pct", 2)
                             + (" (by construction)" if twm == "TW_PGML" else "")})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "CONSOLIDATED_V3.csv", index=False)
    pers = met[met.model == "P"]
    with open(OUT / "CONSOLIDATED_V3.md", "w") as fh:
        fh.write("# V3 consolidated comparison (EXPLORATORY: test period 2025-26 already seen in V1/V2)\n\n"
                 "Cells: JKT \\| KRW. Units: PM2.5 µg/m³, Tw °C. Surge = rise over h larger than the P90 of positive rises in "
                 "that fold's training labels. Hazard = fixed absolute level. Compound = PM2.5 surge AND Tw surge at the same "
                 "origin; a compound event counts as detected only if both surges are forecast. PM inconsistency = pooled % of "
                 "controlled-perturbation cases moving against physics (rain +2/+5 mm/h, wind ×1.5, BLH ×1.5, inversion +1 K). "
                 "Tw thermo inconsistency = % of forecasts with Td>T, Tw>T, Tw<Td (tol 0.05 K) or |Tw−f(T,Td)|>0.5 K.\n\n")
        fh.write(tab.to_markdown(index=False))
        fh.write("\n\n## Persistence reference\n\n")
        fh.write(pers[["target", "site", "horizon", "mae"]].drop_duplicates(["target", "site", "horizon"]).to_markdown(index=False))
        fh.write("\n\n## Paired 7-day block bootstrap, PGML-hard minus CONV (95% CI; negative = PGML better)\n\n")
        fh.write(bs.round(3).to_markdown(index=False))
        cn = comp[comp.system == "CONV"].drop_duplicates(["site", "horizon"])[["site", "horizon", "compound_n"]]
        fh.write("\n\n## Number of observed compound events (small n: rates at h=12 rest on ONE event per site)\n\n")
        fh.write(cn.to_markdown(index=False))
        fh.write(f"\n\n## Observed PM2.5 rises with ≥2 mm rain before target (NOT counted as violations)\n\n"
                 f"{len(rr)} cases; {100*rr.any_mechanism.mean():.0f}% coincide with at least one mechanism that can raise "
                 f"PM2.5 despite rain (upwind > local, stagnation, shallow BL, RH ≥ 95 %, sea breeze). Stagnation (U < "
                 f"{X.STAGNANT_U} m/s) alone covers {100*rr.stagnant_at_target.mean():.0f}%, so this is a weak, descriptive "
                 "attribution, not proof of mechanism.\n")
    print(tab.to_string())


def figures(met, comp, summ, ep):
    cols = {"XA": "#4C72B0", "XB": "#DD8452", "XC": "#937860", "XH": "#55A868", "TW_CONV": "#4C72B0", "TW_PGML": "#55A868",
            "CONV": "#4C72B0", "PGML-hard": "#55A868"}
    # 1 extreme MAE
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for i, h in enumerate(C.HORIZONS):
        for j, (tgt, col, models, title) in enumerate([("PM2.5", "pm_surge_mae", ["XA", "XB", "XC", "XH"], "PM2.5 surge MAE (µg/m³)"),
                                                       ("Tw", "tw_surge_mae", ["TW_CONV", "TW_PGML"], "Tw surge MAE (°C)")]):
            a = ax[i, j]
            for k, m in enumerate(models):
                for q, obj in enumerate(("std", "wext")):
                    v = [sel(met, target=tgt, model=m, objective=obj, horizon=h, site=s)[col].iloc[0]
                         for s in C.SITES]
                    a.bar(np.arange(2) + (k * 2 + q) * 0.1 - 0.35, v, 0.1, color=cols[m], alpha=1 if obj == "std" else 0.5,
                          label=f"{m} {obj}" if i == 0 else None)
            a.set_xticks([0, 1], C.SITES)
            a.set_title(f"{title}, h={h}")
        a = ax[i, 2]
        for k, sysn in enumerate(SYSTEMS):
            for q, obj in enumerate(("std", "wext")):
                v = [sel(comp, system=sysn, objective=obj, horizon=h, site=s).compound_miss_pct.iloc[0]
                     for s in C.SITES]
                a.bar(np.arange(2) + (k * 2 + q) * 0.15 - 0.25, v, 0.15, color=cols[sysn], alpha=1 if obj == "std" else 0.5,
                      label=f"{sysn} {obj}" if i == 0 else None)
        a.set_xticks([0, 1], C.SITES)
        a.set_title(f"Compound events missed (%), h={h}")
        a.set_ylim(0, 105)
    for a in ax[0]:
        a.legend(fontsize=7)
    fig.suptitle("Extreme-event error (EXPLORATORY). Solid = standard loss, faded = extreme-weighted loss")
    fig.tight_layout()
    fig.savefig(OUT / "fig_v3_extreme_mae.png", dpi=130)
    plt.close(fig)
    # 2 miss vs false-alarm
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (tgt, pre, models) in zip(ax, [("PM2.5", "pm_surge", ["XA", "XB", "XC", "XH"]), ("Tw", "tw_surge", ["TW_CONV", "TW_PGML"])]):
        d = met[(met.target == tgt) & met.model.isin(models)]
        for r in d.itertuples():
            a.scatter(getattr(r, f"{pre}_far_pct"), getattr(r, f"{pre}_miss_pct"), color=cols[r.model],
                      marker="o" if r.objective == "std" else "^", s=40 if r.horizon == 12 else 80, alpha=0.8)
            a.annotate(f"{r.site}{r.horizon}", (getattr(r, f"{pre}_far_pct"), getattr(r, f"{pre}_miss_pct")), fontsize=6)
        a.set_xlabel("False-alarm ratio (% of forecast surges)")
        a.set_ylabel("Missed surges (%)")
        a.set_title(f"{tgt} surges: colour=model, ○ std, △ wext")
        for m in models:
            a.scatter([], [], color=cols[m], label=m)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_v3_miss_vs_false_alarm.png", dpi=130)
    plt.close(fig)
    # 3 violations
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, h in zip(ax, C.HORIZONS):
        d = summ[(summ.horizon == h) & (summ.objective == "std")].groupby(["model", "test"])[["n_viol", "n"]].sum()
        for k, m in enumerate(["XA", "XB", "XC", "XH"]):
            v = [100 * d.loc[(m, t), "n_viol"] / d.loc[(m, t), "n"] for t in TESTS]
            a.bar(np.arange(len(TESTS)) + k * 0.2 - 0.3, v, 0.2, color=cols[m], label=m)
        a.set_xticks(range(len(TESTS)), [TEST_NAME[t] for t in TESTS], fontsize=8)
        a.set_ylabel("% cases against physics")
        a.set_title(f"Controlled perturbation violations, h={h}, std loss (XH = 0 by construction)")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_v3_violations.png", dpi=130)
    plt.close(fig)
    # 4 compound episodes: 3 largest compound PM2.5 surges per site (>= 5 days apart), h=24, standard loss
    H = 24
    e = ep[(ep.horizon == H) & (ep.objective == "std") & ep.obs & (ep.system == "CONV")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 6.5))
    for i, s in enumerate(C.SITES):
        cand = e[e.site == s].assign(r=lambda d: d.y_true_pm - d.pm_now).sort_values("r", ascending=False)
        picks = []
        for t0 in cand.origin_time:
            if all(abs((t0 - p).total_seconds()) > 5 * 86400 for p in picks):
                picks.append(t0)
            if len(picks) == 3:
                break
        for j, t0 in enumerate(picks):
            a = ax[i, j]
            w = ep[(ep.site == s) & (ep.horizon == H) & (ep.objective == "std") &
                   (ep.origin_time.between(t0 - pd.Timedelta(hours=48), t0 + pd.Timedelta(hours=48)))]
            a2 = a.twinx()
            for sysn in SYSTEMS:
                ww = w[w.system == sysn].sort_values("origin_time")
                tt = ww.origin_time + pd.Timedelta(hours=H)
                if sysn == "CONV":
                    a.plot(tt, ww.y_true_pm, "k-", lw=2, label="obs PM2.5 (CAMS)")
                    a2.plot(tt, ww.y_true_tw, "m-", lw=1, label="obs Tw")
                a.plot(tt, ww.y_pred, color=cols[sysn], label=f"{sysn} PM2.5")
                a2.plot(tt, ww.tw_pred, ":", color=cols[sysn], label=f"{sysn} Tw")
            a.axvline(t0 + pd.Timedelta(hours=H), color="r", ls=":")
            a.set_ylabel("PM2.5 µg/m³", fontsize=7)
            a2.set_ylabel("Tw °C (dotted / magenta)", fontsize=7)
            a.set_title(f"{s}, compound surge at {(t0 + pd.Timedelta(hours=H)):%Y-%m-%d %H}h", fontsize=9)
            a.tick_params(axis="x", labelsize=6, rotation=30)
            if i == 0 and j == 0:
                a.legend(fontsize=6, loc="upper left")
                a2.legend(fontsize=6, loc="upper right")
    fig.suptitle("Three largest compound PM2.5 + Tw surges per site, 24-h forecasts, standard loss (EXPLORATORY)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_v3_compound_episodes.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
