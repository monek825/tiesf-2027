"""Independent verifier + final table/figures. Reads raw prediction files only; does NOT import v3/src/evaluate.py.
Run: .venv/bin/python v3/src/verify_and_final.py   (writes only VERIFY_NUMBERS.md, FINAL_TABLE.md, final_table.csv, fig_final_*.png)"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2]
V3, V2 = R / "v3/outputs", R / "v2/outputs/extreme"
SITES, HS, OBJS = ["JKT", "KRW"], [12, 24], ["std", "wext"]
PM_HAZ, TW_HAZ, TOL_B, TOL_ID = 125.5, 26.0, 0.05, 0.5
KEY = ["site", "horizon", "fold", "origin_time"]
checks = []   # (name, ok, detail)


def chk(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


# ---------------------------------------------------------------- load
v2 = pd.read_csv(V2 / "predictions.csv", parse_dates=["origin_time", "target_time"])
chk("V2 target_time - origin_time == horizon (all rows)",
    ((v2.target_time - v2.origin_time) / pd.Timedelta(hours=1) == v2.horizon).all(), f"{len(v2)} rows")
base = v2[v2.model == "P"][KEY + ["y_true", "pm_now", "surge_thr", "high_thr"]]
xh = pd.concat([pd.read_csv(V3 / f"pred_pm_{s}_h{h}.csv.gz", parse_dates=["origin_time"]) for s in SITES for h in HS])
xh = xh.merge(base, on=KEY, how="left", validate="many_to_one")
pm = pd.concat([v2[v2.model.isin(["XA", "XB", "XC", "RF"])].drop(columns="target_time"), xh], ignore_index=True)
chk("XH rows all match a V2 base row (so target_time = origin+h inherited)", pm.y_true.notna().all(), f"{len(xh)} XH rows")
tw = pd.concat([pd.read_csv(V3 / f"pred_tw_{s}_h{h}.csv.gz", parse_dates=["origin_time"]) for s in SITES for h in HS])
thr_tw = pd.read_csv(V3 / "thresholds_tw.csv")
tw = tw.merge(thr_tw, on=["site", "horizon", "fold"], validate="many_to_one")

# identical evaluation rows across models
bad = 0
for (s, h, f, o), g in pm.groupby(["site", "horizon", "fold", "objective"]):
    ref = np.sort(g[g.model == "XA"].origin_time.to_numpy())
    bad += sum(not np.array_equal(np.sort(gg.origin_time.to_numpy()), ref) for _, gg in g.groupby("model"))
    if (s, h, f, o) and len(g[g.model == "XA"]) != len(set(g[g.model == "XA"].origin_time)):
        bad += 1
chk("PM: identical origin rows across XA/XB/XC/XH/RF per site x h x fold x objective", bad == 0, f"{bad} mismatches")
bad = 0
for (s, h, f, o), g in tw.groupby(["site", "horizon", "fold", "objective"]):
    ref = np.sort(g[g.model == "TW_CONV"].origin_time.to_numpy())
    bad += sum(not np.array_equal(np.sort(gg.origin_time.to_numpy()), ref) for _, gg in g.groupby("model"))
chk("Tw: identical origin rows across TW_CONV/TW_PGML (and P) per cell", bad == 0, f"{bad} mismatches")
pmx = pm[pm.model.isin(["XA", "XH"])].pivot_table(index=KEY + ["objective"], columns="model", values="y_true")
chk("PM: XA and XH share identical y_true", (pmx.XA == pmx.XH).all())

# thresholds constant within fold, vary across folds
nu = pm.groupby(["site", "horizon", "fold"])[["surge_thr", "high_thr"]].nunique()
chk("PM thresholds constant within each site x h x fold (all models/objectives)", (nu == 1).all().all())
nf = pm.groupby(["site", "horizon", "fold"])[["surge_thr", "high_thr"]].first().groupby(["site", "horizon"]).nunique()
chk("PM thresholds differ across the 4 folds (training-derived)", (nf >= 3).all().all(), f"min distinct per site/h: {nf.min().min()}")
t2 = pd.read_csv(V2 / "thresholds.csv").set_index(["site", "horizon", "fold"])
pf = pm.groupby(["site", "horizon", "fold"])[["surge_thr", "high_thr"]].first()
chk("PM thresholds in predictions == v2 thresholds.csv", np.allclose(pf.sort_index().values, t2.sort_index().loc[pf.sort_index().index].values))
chk("Tw thresholds: one per fold; vary across folds (>=2 distinct surge or high values per site/h; data are 0.1 degC-quantised)",
    thr_tw.groupby(["site", "horizon"])[["surge_thr", "high_thr"]].nunique().max(axis=1).ge(2).all()
    and thr_tw.groupby(["site", "horizon", "fold"]).size().eq(1).all(), "surge distinct per site/h: " + str(thr_tw.groupby(["site", "horizon"]).surge_thr.nunique().round(0).tolist()))


# ---------------------------------------------------------------- metrics (own code)
def ev_block(e, err, o, p, name, out):
    n = int(o.sum())
    out[f"{name}_n"] = n
    out[f"{name}_mae"] = e[o].mean() if n else np.nan
    out[f"{name}_bias"] = err[o].mean() if n else np.nan
    out[f"{name}_miss"] = 100 * (o & ~p).sum() / n if n else np.nan
    out[f"{name}_fp"] = int((p & ~o).sum())
    out[f"{name}_far"] = 100 * (p & ~o).sum() / p.sum() if p.sum() else np.nan


def mets(g, y, now, pred, haz):
    err = g[pred] - g[y]
    e = err.abs()
    out = dict(n=len(g), mae=e.mean())
    ev_block(e, err, (g[y] - g[now]) > g.surge_thr, (g[pred] - g[now]) > g.surge_thr, "surge", out)
    ev_block(e, err, g[y] >= g.high_thr, g[pred] >= g.high_thr, "high", out)
    ev_block(e, err, g[y] >= haz, g[pred] >= haz, "haz", out)
    return out


rows = []
for (s, h, m, o), g in pm.groupby(["site", "horizon", "model", "objective"]):
    rows.append(dict(target="PM2.5", site=s, horizon=h, model=m, objective=o, **mets(g, "y_true", "pm_now", "y_pred", PM_HAZ)))
for (s, h, m, o), g in tw[tw.model != "P"].groupby(["site", "horizon", "model", "objective"]):
    rows.append(dict(target="Tw", site=s, horizon=h, model=m, objective=o, **mets(g, "y_true", "tw_now", "tw_pred", TW_HAZ)))
M = pd.DataFrame(rows)


def thermo(g):
    t, td, w = g.t_pred.to_numpy(), g.td_pred.to_numpy(), g.tw_pred.to_numpy()
    es = lambda x: 6.1094 * np.exp(17.625 * x / (x + 243.04))
    rh = np.clip(100 * es(np.minimum(td, t)) / es(t), 0, 100)
    ident = t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331) \
        + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035
    f = dict(supersat=td > t + TOL_B, tw_gt_t=w > t + TOL_B, tw_lt_td=w < td - TOL_B, identity=np.abs(w - ident) > TOL_ID)
    f["bound"] = f["supersat"] | f["tw_gt_t"] | f["tw_lt_td"]
    f["any"] = f["bound"] | f["identity"]
    return {f"thermo_{k}": 100 * v.mean() for k, v in f.items()} | {"thermo_nviol": int(f["any"].sum()), "thermo_n": len(g)}


T = pd.DataFrame([dict(site=s, horizon=h, model=m, objective=o, **thermo(g))
                  for (s, h, m, o), g in tw[tw.model != "P"].groupby(["site", "horizon", "model", "objective"])])

# compound
CONV_PAIR, PG_PAIR = ("XA", "TW_CONV"), ("XH", "TW_PGML")
ck = KEY + ["objective"]
comp_rows, comp_ep = [], []
for sysname, (pmm, twm) in {"CONV": CONV_PAIR, "PGML-hard": PG_PAIR}.items():
    a = pm[pm.model == pmm][ck + ["y_true", "pm_now", "y_pred", "surge_thr"]]
    b = tw[tw.model == twm][ck + ["y_true", "tw_now", "tw_pred", "surge_thr"]]
    j = a.merge(b, on=ck, suffixes=("_pm", "_tw"), validate="1:1")
    j["obs"] = ((j.y_true_pm - j.pm_now) > j.surge_thr_pm) & ((j.y_true_tw - j.tw_now) > j.surge_thr_tw)
    j["pred"] = ((j.y_pred - j.pm_now) > j.surge_thr_pm) & ((j.tw_pred - j.tw_now) > j.surge_thr_tw)
    j["system"] = sysname
    comp_ep.append(j)
    for (s, h, o), g in j.groupby(["site", "horizon", "objective"]):
        ob, pr = g.obs, g.pred
        comp_rows.append(dict(system=sysname, site=s, horizon=h, objective=o, n_rows=len(g), n=int(ob.sum()),
                              pm_mae=(g.y_pred - g.y_true_pm).abs()[ob].mean(), tw_mae=(g.tw_pred - g.y_true_tw).abs()[ob].mean(),
                              miss=100 * (ob & ~pr).sum() / ob.sum(), fp=int((pr & ~ob).sum()),
                              far=100 * (pr & ~ob).sum() / pr.sum() if pr.sum() else np.nan))
CP = pd.DataFrame(comp_rows)
EP = pd.concat(comp_ep, ignore_index=True)


# ---------------------------------------------------------------- compare with stored tables
def cmp(mine, theirs):
    a, b = np.asarray(mine, float), np.asarray(theirs, float)
    nanmis = int((np.isnan(a) != np.isnan(b)).sum())
    ok = ~np.isnan(a) & ~np.isnan(b)
    return (np.abs(a[ok] - b[ok]).max() if ok.any() else 0.0), nanmis


mv = pd.read_csv(V3 / "metrics_v3.csv")
mm = M.merge(mv, on=["target", "site", "horizon", "model", "objective"], suffixes=("", "_s"), validate="1:1")
pairs = {"overall MAE": ("mae", "mae_s"), "n rows": ("n", "n_s")}
for ev, st in [("surge", "surge"), ("high", "high"), ("haz", "hazard")]:
    for suf, ss in [("n", "n"), ("mae", "mae"), ("miss", "miss_pct"), ("fp", "false_alarms"), ("far", "far_pct")]:
        pairs[f"{ev} {suf}"] = (f"{ev}_{suf}", None)
disc = {}
for tgt, pre in [("PM2.5", "pm"), ("Tw", "tw")]:
    d = mm[mm.target == tgt]
    for ev, st in [("surge", "surge"), ("high", "high"), ("haz", "hazard")]:
        for suf, ss in [("n", "n"), ("mae", "mae"), ("miss", "miss_pct"), ("fp", "false_alarms"), ("far", "far_pct")]:
            disc[f"{tgt} {ev} {suf}"] = cmp(d[f"{ev}_{suf}"], d[f"{pre}_{st}_{ss}"])
    disc[f"{tgt} overall MAE"] = cmp(d["mae"], d["mae_s"])
for k in ["supersat", "tw_gt_t", "tw_lt_td", "identity"]:
    tt = T.merge(mv[mv.target == "Tw"], on=["site", "horizon", "model", "objective"])
    disc[f"Tw thermo {k} %"] = cmp(tt[f"thermo_{k}"], tt[f"thermo_{k}_pct" if k != "supersat" else "thermo_supersat_pct"])
tt = T.merge(mv[mv.target == "Tw"], on=["site", "horizon", "model", "objective"])
disc["Tw thermo any %"] = cmp(tt.thermo_any, tt.thermo_any_pct)
mc = pd.read_csv(V3 / "metrics_compound.csv").rename(columns={"compound_n": "n_s", "compound_miss_pct": "miss_s", "compound_false_alarms": "fp_s",
                                                              "compound_far_pct": "far_s", "compound_pm_mae": "pm_mae_s", "compound_tw_mae": "tw_mae_s"})
cc = CP.merge(mc, on=["system", "site", "horizon", "objective"], validate="1:1")
for k in ["n", "miss", "fp", "far", "pm_mae", "tw_mae"]:
    disc[f"compound {k}"] = cmp(cc[k], cc[f"{k}_s"])
worst = max(v[0] for v in disc.values())
nm = sum(v[1] for v in disc.values())
rel = [f"{k}: {v[0]:.2e}" for k, v in disc.items() if v[0] > 1e-6 or v[1]]
chk(f"Recomputed metrics == metrics_v3.csv / metrics_compound.csv ({len(disc)} metric families, {len(mm)} + {len(cc)} rows)",
    worst < 1e-6 and nm == 0, f"max abs disc {worst:.2e}; NaN-pattern mismatches {nm}; offenders: {rel[:6]}")

# CONSOLIDATED_V3.csv (rounded strings, "JKT | KRW")
cons = pd.read_csv(V3 / "CONSOLIDATED_V3.csv")
mapn = {"Conventional ML": ("XA", "TW_CONV", "CONV"), "PGML physics features (V2)": ("XB", None, None),
        "PGML partial monotone (V2)": ("XC", None, None), "PGML hard-constrained (V3)": ("XH", "TW_PGML", "PGML-hard")}
pert = pd.read_csv(V3 / "perturbation_results.csv.gz")
pg = pert.groupby(["model", "objective", "site", "horizon"]).violation.agg(["sum", "size"])
cdisc, cover, nbad = {}, 0, []
for _, r in cons.iterrows():
    pmm, twm, sysn = mapn[r["model"]]
    for si, s in enumerate(SITES):
        def sel(df, **kw):
            q = df
            for k, v in kw.items():
                q = q[q[k] == v]
            return q.iloc[0]
        obj = r["training"]
        mp = sel(M, target="PM2.5", site=s, horizon=r.h, model=pmm, objective=obj)
        vals = {"PM MAE all": mp.mae, "PM surge MAE": mp.surge_mae, "PM surge missed %": mp.surge_miss, "PM surge false alarms (n)": mp.surge_fp,
                "PM ≥125.5 MAE": mp.haz_mae, "PM ≥125.5 missed %": mp.haz_miss}
        sm = pg.loc[(pmm, obj, s, r.h)] if (pmm, obj, s, r.h) in pg.index else None
        vals["PM inconsistency %"] = 100 * pert[(pert.model == pmm) & (pert.objective == obj) & (pert.site == s) & (pert.horizon == r.h)].violation.mean()
        if twm:
            mt = sel(M, target="Tw", site=s, horizon=r.h, model=twm, objective=obj)
            th = sel(T, site=s, horizon=r.h, model=twm, objective=obj)
            c = sel(CP, system=sysn, site=s, horizon=r.h, objective=obj)
            vals |= {"Tw MAE all": mt.mae, "Tw surge MAE": mt.surge_mae, "Tw surge missed %": mt.surge_miss, "Tw surge false alarms (n)": mt.surge_fp,
                     "Tw ≥26 °C missed %": mt.haz_miss, "Compound PM MAE": c.pm_mae, "Compound Tw MAE": c.tw_mae, "Compound missed %": c.miss,
                     "Compound false alarms (n)": c.fp, "Tw thermo inconsistency %": th.thermo_any}
        for col, mine in vals.items():
            cell = str(r[col]).split("|")[si].strip() if "|" in str(r[col]) else str(r[col])
            m_ = re.match(r"-?\d+(\.\d+)?", cell.replace("\\", ""))
            if not m_:
                continue
            dec = len(m_.group(1)) - 1 if m_.group(1) else 0
            diff = abs(float(m_.group(0)) - mine)
            cdisc[col] = max(cdisc.get(col, 0), diff)
            cover += 1
            if diff > 0.5 * 10 ** -dec + 1e-9:
                nbad.append((r.h, obj, r["model"], s, col, m_.group(0), round(float(mine), 3)))
chk(f"Recomputed == CONSOLIDATED_V3.csv displayed cells ({cover} cells; tolerance = half last printed digit)", not nbad,
    f"max abs disc (rounding-level) {max(cdisc.values()):.3f}; beyond-rounding: {nbad[:4]}")

# V2 reproduction
a = M[(M.model == "XA") & (M.target == "PM2.5") & (M.horizon == 12) & (M.objective == "std")].set_index("site").surge_mae
chk("V2 XA 12-h surge MAE reproduces 37.9 | 34.9", round(a["JKT"], 1) == 37.9 and round(a["KRW"], 1) == 34.9,
    f"{a['JKT']:.3f} | {a['KRW']:.3f}")

# ---------------------------------------------------------------- perturbation
ps = pd.read_csv(V3 / "perturbation_summary.csv")
pr = pert.groupby(["model", "objective", "test", "site", "horizon"]).agg(n=("violation", "size"), n_viol=("violation", "sum")).reset_index()
pr["viol_pct"] = 100 * pr.n_viol / pr.n
j = pr.merge(ps, on=["model", "objective", "test", "site", "horizon"], suffixes=("", "_s"), validate="1:1")
chk(f"Perturbation n, n_viol, viol_pct == perturbation_summary.csv ({len(j)} cells)",
    len(j) == len(ps) and (j.n == j.n_s).all() and (j.n_viol == j.n_viol_s).all() and np.allclose(j.viol_pct, j.viol_pct_s),
    f"max abs viol_pct disc {np.abs(j.viol_pct - j.viol_pct_s).max():.2e}")
vi = pert[pert.violation]
chk("Perturbation: every flagged violation has excess>0; XH has zero violations", (vi.excess > 0).all() and not (pert.model.eq("XH") & pert.violation).any(),
    f"{len(vi)} violations; min excess {vi.excess.min():.3g}")
c2 = pd.read_csv(V2 / "consistency_summary.csv")
c2 = c2[c2.test.isin(["A1", "A2", "B1", "C1", "C2"]) & c2.model.isin(["XA", "XB", "XC"])]
jj = c2.merge(ps, left_on=["model", "objective", "test", "site", "horizon"], right_on=["model", "objective", "test", "site", "horizon"], suffixes=("", "_v3"))
chk("V2 consistency_summary == V3 re-run for XA/XB/XC (n_viol)", len(jj) == len(c2) and (jj.n_violations == jj.n_viol).all(),
    f"{len(jj)} cells; mismatches {(jj.n_violations != jj.n_viol).sum()}")

# Tw thermodynamic from prediction files vs log
lg = pd.read_csv(V3 / "inconsistency_log_thermo.csv")
lc = lg.groupby(["site", "horizon", "objective", "model"]).origin_time.nunique().rename("n_log").reset_index()
tl = T.merge(lc, on=["site", "horizon", "objective", "model"], how="left").fillna({"n_log": 0})
chk("Tw thermo: violation count from T/Td/Tw predictions == rows in inconsistency_log_thermo.csv", (tl.thermo_nviol == tl.n_log).all(),
    f"max abs count diff {(tl.thermo_nviol - tl.n_log).abs().max():.0f}; PGML-hard violations (any): {int(T[T.model=='TW_PGML'].thermo_nviol.sum())}")

_ts = T.groupby("model")[["thermo_bound", "thermo_identity"]].mean()
chk("Tw thermo split (pooled mean of cells): bound vs identity", True, "CONV bound {:.2f}% identity {:.2f}% | PGML bound {:.2f}% identity {:.2f}%".format(*_ts.loc["TW_CONV"], *_ts.loc["TW_PGML"]))
chk("Tw PGML-hard: zero bound AND zero identity violations", T[T.model == "TW_PGML"][["thermo_bound", "thermo_identity"]].max().max() == 0)
# ---------------------------------------------------------------- bootstrap spot-check (168-h blocks, 1000 reps, seed 42)
bs = pd.read_csv(V3 / "bootstrap_v3.csv")


def boot(t, A, B, Mk, reps=1000, L=168, seed=42, overlap=True):
    rng = np.random.default_rng(seed)
    h = ((pd.DatetimeIndex(t) - pd.DatetimeIndex(t).min()) / pd.Timedelta(hours=1)).astype(int)
    n = h.max() + 1
    sa, sb, sm = (np.bincount(h, weights=x, minlength=n) for x in (A * Mk, B * Mk, Mk.astype(float)))
    est = sa.sum() / sm.sum() - sb.sum() / sm.sum()
    if overlap:   # moving-block: start at any hour
        nb = int(np.ceil(n / L))
        ca = [np.concatenate([[0], np.cumsum(x)]) for x in (sa, sb, sm)]
        st = rng.integers(0, n - L + 1, size=(reps, nb))
        da, db, dm = ((c[st + L] - c[st]).sum(1) for c in ca)
    else:         # calendar 7-day blocks (the design stored in bootstrap_v3.csv)
        k = np.arange(n) // L
        ba, bb, bm = (np.bincount(k, weights=w_) for w_ in (sa, sb, sm))
        idx = rng.integers(0, len(ba), size=(reps, len(ba)))
        da, db, dm = ba[idx].sum(1), bb[idx].sum(1), bm[idx].sum(1)
    d = (da - db) / np.where(dm > 0, dm, np.nan)
    return est, *np.nanpercentile(d, [2.5, 97.5])


def pair_arrays(target, metric, s, h, o, base_m=None):
    ma, mb, y, now, pred = ("XH", base_m or "XA", "y_true", "pm_now", "y_pred") if target == "PM2.5" else ("TW_PGML", "TW_CONV", "y_true", "tw_now", "tw_pred")
    src = pm if target == "PM2.5" else tw
    q = src[(src.site == s) & (src.horizon == h) & (src.objective == o)]
    j = q[q.model == ma].merge(q[q.model == mb][KEY + [pred]], on=KEY, suffixes=("", "_b")).sort_values("origin_time")
    obs = ((j[y] - j[now]) > j.surge_thr).to_numpy()
    if metric == "overall_mae":
        A, B, Mk = (j[pred] - j[y]).abs().to_numpy(), (j[pred + "_b"] - j[y]).abs().to_numpy(), np.ones(len(j), bool)
    elif metric == "surge_mae":
        A, B, Mk = (j[pred] - j[y]).abs().to_numpy(), (j[pred + "_b"] - j[y]).abs().to_numpy(), obs
    else:
        A, B, Mk = ((j[pred] - j[now]) <= j.surge_thr).to_numpy() * 100.0, ((j[pred + "_b"] - j[now]) <= j.surge_thr).to_numpy() * 100.0, obs
    return j.origin_time, A, B, Mk


spot = [("PM2.5", "surge_mae", "JKT", 12, "std"), ("PM2.5", "surge_miss_pct", "KRW", 12, "std"), ("Tw", "surge_mae", "JKT", 24, "std")]
spot_lines, spot_ok = [], True
for tg, me, s, h, o in spot:
    ref = bs[(bs.target == tg) & (bs.metric == me) & (bs.site == s) & (bs.horizon == h) & (bs.objective == o)].iloc[0]
    t, A, B, Mk = pair_arrays(tg, me, s, h, o)
    res = {nm_: boot(t, A, B, Mk, overlap=ov) for nm_, ov in [("moving", True), ("calendar", False)]}
    w = ref.ci95_hi - ref.ci95_lo
    for nm_, (e, lo, hi) in res.items():
        ok = abs(e - ref["diff"]) < 1e-9 and abs(lo - ref.ci95_lo) < 0.15 * w and abs(hi - ref.ci95_hi) < 0.15 * w and ((lo > 0) | (hi < 0)) == ref.significant
        spot_ok &= ok
    spot_lines.append(f"{tg} {me} {s} h{h} {o}: stored {ref['diff']:+.3f} [{ref.ci95_lo:+.3f},{ref.ci95_hi:+.3f}] | "
                      + " | ".join(f"{k} {e:+.3f} [{lo:+.3f},{hi:+.3f}]" for k, (e, lo, hi) in res.items()))
chk("Bootstrap spot-check (3 rows; 168-h blocks, 1000 reps, seed 42; est exact, CI ends within 15% of CI width, same significance)", spot_ok,
    "see below")

# ---------------------------------------------------------------- write VERIFY_NUMBERS.md
L = ["# VERIFY_NUMBERS (independent recomputation from raw prediction files; EXPLORATORY test period)", "",
     "Own code in `v3/src/verify_and_final.py` (no import of evaluate.py). Nothing in v1/v2/v3 sources/outputs was edited or rerun.", ""]
for n_, ok, d in checks:
    L.append(f"- **{'PASS' if ok else 'FAIL'}** {n_}" + (f" — {d}" if d else ""))
L += ["", "## Max abs discrepancy per metric family (recomputed vs metrics_v3 / metrics_compound; 0 = exact)"]
L.append("; ".join(f"{k}: {v[0]:.1e}" for k, v in disc.items()))
L += ["", "## Max abs discrepancy per CONSOLIDATED_V3 column (vs printed value; rounding tolerance 0.05 or 0.005)"]
L.append("; ".join(f"{k}: {v:.3f}" for k, v in cdisc.items()))
L += ["", "## Bootstrap spot-check detail (diff [95% CI])"] + [f"- {x}" for x in spot_lines]
L += ["", "Notes: stored bootstrap used 2000 reps (calendar 7-day blocks); check used 1000 reps, so CI ends differ by MC noise only.",
      "PM thresholds are taken as stored (training-derived); I verified constancy/variation and equality to v2 thresholds.csv, not re-derivation from training labels.",
      "Surge/level event definitions follow RESULTS.md (surge: y-now > thr; high: y >= high_thr; hazard: PM>=125.5, Tw>=26)."]
(V3 / "VERIFY_NUMBERS.md").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- FINAL TABLE
v2b = pd.read_csv(V2 / "paired_bootstrap.csv")
sig = {}   # (model, site, h, obj, metric) -> bool ; metric in overall/surge/miss
for _, r in v2b.iterrows():
    mdl = {"XB-XA": "XB", "XC-XA": "XC"}.get(r.pair)
    me = {"MAE_all": "overall", "MAE_surge": "surge", "POD_surge": "miss", "POD_high": "highmiss"}.get(r.metric)
    if mdl and me:
        sig[(mdl, r.site, r.horizon, r.objective, me)] = not (r.ci_lo <= 0 <= r.ci_hi)
for _, r in bs[bs.target == "PM2.5"].iterrows():
    sig[("XH", r.site, r.horizon, r.objective, {"overall_mae": "overall", "surge_mae": "surge", "surge_miss_pct": "miss"}[r.metric])] = bool(r.significant)
for _, r in bs[bs.target == "Tw"].iterrows():
    sig[("TW_PGML", r.site, r.horizon, r.objective, {"overall_mae": "overall", "surge_mae": "surge", "surge_miss_pct": "miss"}[r.metric])] = bool(r.significant)
csig = {(r.site, r.horizon, r.objective): bool(r.significant) for _, r in bs[bs.target == "Compound"].iterrows()}

xhb = {}
for s_ in SITES:
    for h_ in HS:
        for o_ in OBJS:
            for me_ in ["overall_mae", "surge_mae", "surge_miss_pct"]:
                t_, A_, B_, M_ = pair_arrays("PM2.5", me_, s_, h_, o_, "XB")
                e_, lo_, hi_ = boot(t_, A_, B_, M_)
                xhb[(s_, h_, o_, me_)] = (e_, lo_, hi_, not (lo_ <= 0 <= hi_))
# PM pooled inconsistency (A2,B1,C1,C2)
POOL = ["A2", "B1", "C1", "C2"]
vi2 = pd.read_csv(V2 / "consistency_summary.csv")
vi2 = vi2[vi2.test.isin(POOL)].rename(columns={"n_eligible": "n", "n_violations": "nv"})[["model", "objective", "test", "site", "horizon", "n", "nv"]]
vi3 = ps[ps.test.isin(POOL) & (ps.model == "XH")].rename(columns={"n_viol": "nv"})[["model", "objective", "test", "site", "horizon", "n", "nv"]]
VI = pd.concat([vi2[vi2.model.isin(["XA", "XB", "XC", "RF"])], vi3])
inc = VI.groupby(["model", "objective", "site", "horizon"])[["n", "nv"]].sum()
inc["pct"] = 100 * inc.nv / inc.n

f1 = lambda x: "–" if pd.isna(x) else f"{x:.1f}"
f2 = lambda x: "–" if pd.isna(x) else f"{x:.2f}"
star = lambda m, s, h, o, me: "*" if sig.get((m, s, h, o, me)) else ""
PMM = ["XA", "XB", "XC", "XH", "RF"]
get = lambda tg, s, h, m, o: M[(M.target == tg) & (M.site == s) & (M.horizon == h) & (M.model == m) & (M.objective == o)].iloc[0]
csv_rows, pm_lines, tw_lines, cp_lines, xhb_lines = [], [], [], [], []
for s in SITES:
    for h in HS:
        for o in OBJS:
            rr = {m: get("PM2.5", s, h, m, o) for m in PMM}
            cell = lambda fn, me=None: " / ".join(fn(m, rr[m]) + (star(m, s, h, o, me) if me else "") for m in PMM)
            ic = " / ".join(("0 (bc)" if m == "XH" else f"{inc.loc[(m, o, s, h), 'pct']:.1f}") for m in PMM)
            pm_lines.append(f"| {s} {h} h {o} | " + " | ".join([
                cell(lambda m, r: f2(r.mae) if False else f1(r.mae), "overall"),
                cell(lambda m, r: f1(r.surge_mae), "surge"),
                cell(lambda m, r: f1(r.surge_miss), "miss"),
                cell(lambda m, r: f"{r.surge_fp} ({f1(r.surge_far)}%)"),
                cell(lambda m, r: f1(r.high_miss)),
                cell(lambda m, r: f1(r.haz_miss)),
                ic]) + f" | {int(rr['XA'].surge_n)} |")
            for m in PMM:
                csv_rows.append(dict(target="PM2.5", site=s, horizon=h, objective=o, model=m, role={"XA": "CONV", "XB": "PGML-soft", "XC": "PGML-monotone", "XH": "PGML-hard", "RF": "benchmark"}[m],
                                     overall_mae=rr[m].mae, surge_mae=rr[m].surge_mae, surge_bias=rr[m].surge_bias, surge_miss_pct=rr[m].surge_miss, surge_fp=rr[m].surge_fp,
                                     surge_far_pct=rr[m].surge_far, high_miss_pct=rr[m].high_miss, hazard_miss_pct=rr[m].haz_miss,
                                     inconsistency_pct=0.0 if m == "XH" else inc.loc[(m, o, s, h), "pct"], inconsistency_by_construction=m == "XH",
                                     sig_overall=sig.get((m, s, h, o, "overall")), sig_surge_mae=sig.get((m, s, h, o, "surge")), sig_surge_miss=sig.get((m, s, h, o, "miss")),
                                     n_surge=rr[m].surge_n))
            xr = [xhb[(s, h, o, k)] for k in ["overall_mae", "surge_mae", "surge_miss_pct"]]
            xhb_lines.append(f"| {s} {h} h {o} | " + " | ".join(f"{e:+.2f} [{lo:+.2f}, {hi:+.2f}]{'*' if sg else ''}" for e, lo, hi, sg in xr) + " |")
            csv_rows.append(dict(target="PM2.5", site=s, horizon=h, objective=o, model="XH-XB", role="paired_bootstrap", overall_mae=xr[0][0], surge_mae=xr[1][0], surge_miss_pct=xr[2][0],
                                 sig_overall=xr[0][3], sig_surge_mae=xr[1][3], sig_surge_miss=xr[2][3]))
            c, p = get("Tw", s, h, "TW_CONV", o), get("Tw", s, h, "TW_PGML", o)
            tc, tp = T[(T.site == s) & (T.horizon == h) & (T.model == "TW_CONV") & (T.objective == o)].iloc[0], T[(T.site == s) & (T.horizon == h) & (T.model == "TW_PGML") & (T.objective == o)].iloc[0]
            pg_ = lambda v, me=None: v + star("TW_PGML", s, h, o, me) if me else v
            tw_lines.append(f"| {s} {h} h {o} | {f2(c.mae)} / {f2(p.mae)}{star('TW_PGML', s, h, o, 'overall')} | {f2(c.surge_mae)} / {f2(p.surge_mae)}{star('TW_PGML', s, h, o, 'surge')} | "
                            f"{f1(c.surge_miss)} / {f1(p.surge_miss)}{star('TW_PGML', s, h, o, 'miss')} | {c.surge_fp} ({f1(c.surge_far)}%) / {p.surge_fp} ({f1(p.surge_far)}%) | "
                            f"{f1(c.high_miss)} / {f1(p.high_miss)} | {f1(c.haz_miss)} / {f1(p.haz_miss)} | {tc.thermo_bound:.1f} / {'0 (bc)' if tp.thermo_bound == 0 else f1(tp.thermo_bound)} | {tc.thermo_identity:.1f} / {'0 (bc)' if tp.thermo_identity == 0 else f1(tp.thermo_identity)} | {int(c.surge_n)} |")
            for m, rrr, tt_ in [("TW_CONV", c, tc), ("TW_PGML", p, tp)]:
                csv_rows.append(dict(target="Tw", site=s, horizon=h, objective=o, model=m, role="CONV" if m == "TW_CONV" else "PGML-hard", overall_mae=rrr.mae, surge_mae=rrr.surge_mae,
                                     surge_bias=rrr.surge_bias, surge_miss_pct=rrr.surge_miss, surge_fp=rrr.surge_fp, surge_far_pct=rrr.surge_far, high_miss_pct=rrr.high_miss,
                                     hazard_miss_pct=rrr.haz_miss, inconsistency_pct=tt_.thermo_any, inconsistency_by_construction=m == "TW_PGML",
                                     sig_overall=sig.get((m, s, h, o, "overall")), sig_surge_mae=sig.get((m, s, h, o, "surge")), sig_surge_miss=sig.get((m, s, h, o, "miss")), n_surge=rrr.surge_n))
            cv, cg = CP[(CP.system == "CONV") & (CP.site == s) & (CP.horizon == h) & (CP.objective == o)].iloc[0], CP[(CP.system == "PGML-hard") & (CP.site == s) & (CP.horizon == h) & (CP.objective == o)].iloc[0]
            cs = "*" if csig.get((s, h, o)) else ""
            cp_lines.append(f"| {s} {h} h {o} | {int(cv.n)}{' (n=1: uninformative)' if cv.n < 5 else ''} | {f1(cv.miss)} / {f1(cg.miss)}{cs} | {cv.fp} / {cg.fp} | {f1(cv.far)} / {f1(cg.far)} |")
            csv_rows.append(dict(target="Compound", site=s, horizon=h, objective=o, model="CONV|PGML-hard", role="compound", n_surge=cv.n, surge_miss_pct=f"{cv.miss:.1f}|{cg.miss:.1f}",
                                 surge_fp=f"{cv.fp}|{cg.fp}", sig_surge_miss=csig.get((s, h, o))))
pd.DataFrame(csv_rows).to_csv(V3 / "final_table.csv", index=False)
out = ["# FINAL TABLE: conventional ML (CONV) vs physics-guided ML (PGML) — EXPLORATORY",
       "", "Test period 2025-26 was already seen in V1/V2, so all numbers are exploratory. PM2.5 is **CAMS-modelled** PM2.5 (µg/m³); Tw is Open-Meteo wet-bulb (°C). Cells: JKT and KRW are separate rows.",
       "Numbers independently recomputed from raw prediction files (see VERIFY_NUMBERS.md). Surge = rise over the horizon above the training-fold P90 of positive rises; high level = above training P90 of level; fixed hazard: PM2.5 ≥ 125.5 µg/m³, Tw ≥ 26 °C.",
       "`*` = 95 % paired 7-day-block bootstrap CI of (PGML − CONV) excludes 0 (either direction; compare the numbers for sign). No `*` = not significant or not bootstrapped (FP, FAR, high-level and hazard miss are not bootstrapped; XB/XC bootstrap from V2, XH/Tw from V3).",
       "`0 (bc)` = zero violations by construction (model structure), not an empirical result. Other zeros are empirical.", "",
       "## PM2.5 — each cell: XA CONV / XB PGML-soft / XC PGML-monotone / XH PGML-hard / RF benchmark",
       "Inconsistency % = pooled controlled tests A2 (rain +5 mm/h), B1 (wind ×1.5), C1 (BLH ×1.5), C2 (inversion +1 K); n ≈ 60–300 eligible cases per test, so CIs are wide (figure shows Wilson CIs).", "",
       "| case (site h objective) | overall MAE µg/m³ | surge MAE µg/m³ | surge miss % | surge FP (FAR %) | high-level miss % | fixed-hazard miss % | inconsistency % | n surge |",
       "|---|---|---|---|---|---|---|---|---|"] + pm_lines + [
       "", "## PM2.5: PGML-hard (XH) minus PGML-soft (XB), paired 168-h moving-block bootstrap (1000 reps, seed 42); negative = XH better", "",
       "| case | overall MAE diff µg/m³ [95% CI] | surge MAE diff [95% CI] | surge miss diff, pct points [95% CI] |", "|---|---|---|---|"] + xhb_lines + [
       "", "Caveat (feature-set confound): XH lacks 24 wind_u/v columns and blh_tend3 that XB keeps, and carries 56 universal-sign monotone constraints on raw rain/wind/BLH/T925, so XH-XB mixes constraint and feature-set effects. `*` = CI excludes 0.",
       "", "## Tw (wet-bulb) — each cell: CONV / PGML-hard", "Bound violations are true law violations; identity mismatch is |Tw − Stull(T,Td)| > 0.5 K between separately forecast variables. PGML zeros are by construction (bc).", "",
       "| case | overall MAE °C | surge MAE °C | surge miss % | surge FP (FAR %) | high-level miss % | hazard (≥26 °C) miss % | thermo bound viol % (Td>T, Tw>T, Tw<Td) | thermo identity mismatch % (>0.5 K) | n surge |",
       "|---|---|---|---|---|---|---|---|---|---|"] + tw_lines + [
       "", "## Compound events (PM2.5 surge AND Tw surge at the same origin; detected only if both forecast) — CONV / PGML-hard", "",
       "| case | n events | miss % | false alarms (FP) | FAR % |", "|---|---|---|---|---|"] + cp_lines + [
       "", "Reading: at 12 h there is a single compound event per site, so 12-h rates carry no information. At 24 h both systems miss ≥ 94 %."]
(V3 / "FINAL_TABLE.md").write_text("\n".join(out) + "\n")

# ---------------------------------------------------------------- figures
CB = {"XA": "#0072B2", "XB": "#E69F00", "XC": "#009E73", "XH": "#D55E00", "TW_CONV": "#0072B2", "TW_PGML": "#D55E00"}
LAB = {"XA": "CONV (XA)", "XB": "PGML-soft (XB)", "XC": "PGML-monotone (XC)", "XH": "PGML-hard (XH)", "TW_CONV": "CONV", "TW_PGML": "PGML-hard"}
panels = [("PM2.5", "JKT"), ("PM2.5", "KRW"), ("Tw", "JKT"), ("Tw", "KRW")]
SUB = "Exploratory (test period seen in V1/V2)"
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), dpi=300)
for ax, (tg, s) in zip(axs.flat, panels):
    mods = ["XA", "XB", "XC", "XH"] if tg == "PM2.5" else ["TW_CONV", "TW_PGML"]
    groups = [(h, o) for h in HS for o in OBJS]
    w = 0.8 / len(mods)
    for i, m in enumerate(mods):
        v = [get(tg, s, h, m, o).surge_mae for h, o in groups]
        ax.bar(np.arange(4) + (i - (len(mods) - 1) / 2) * w, v, w, color=CB[m], label=LAB[m])
    ax.set_xticks(range(4), [f"{h} h\n{o}" for h, o in groups])
    ax.set_ylabel("surge MAE (µg/m³)" if tg == "PM2.5" else "surge MAE (°C)")
    ax.set_title(f"{'CAMS-modelled PM2.5' if tg == 'PM2.5' else 'Wet-bulb Tw'} — {s}", fontsize=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Surge-event MAE, conventional vs physics-guided ML (std = standard loss, wext = extreme-weighted)\n{SUB}", fontsize=10)
fig.tight_layout()
fig.savefig(V3 / "fig_final_extreme_mae.png")
plt.close(fig)

fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), dpi=300)
for ax, (tg, s) in zip(axs.flat, panels):
    mods = ["XA", "XB", "XC", "XH"] if tg == "PM2.5" else ["TW_CONV", "TW_PGML"]
    for m in mods:
        for h, mk in [(12, "o"), (24, "s")]:
            for o, fill in [("std", True), ("wext", False)]:
                r = get(tg, s, h, m, o)
                if pd.isna(r.surge_far):
                    continue
                ax.scatter(r.surge_far, r.surge_miss, marker=mk, s=45, facecolors=CB[m] if fill else "none", edgecolors=CB[m], linewidths=1.5)
    ax.set_xlabel("surge false-alarm ratio, FAR (% of predicted surges that did not occur)")
    ax.set_ylabel("surge miss (% of observed surges)")
    ax.set_title(f"{'CAMS-modelled PM2.5' if tg == 'PM2.5' else 'Wet-bulb Tw'} — {s}", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(left=0)
hd = [plt.Line2D([], [], marker="o", ls="", color=CB[m], label=LAB[m]) for m in ["XA", "XB", "XC", "XH"]]
hd += [plt.Line2D([], [], marker="o", ls="", color="k", label="12 h"), plt.Line2D([], [], marker="s", ls="", color="k", label="24 h"),
       plt.Line2D([], [], marker="o", ls="", mfc="k", mec="k", label="std loss"), plt.Line2D([], [], marker="o", ls="", mfc="none", mec="k", label="wext loss")]
fig.legend(handles=hd, loc="lower center", ncol=8, fontsize=7, frameon=False)
fig.suptitle(f"Surge detection: miss vs false alarm (lower-left is better; Tw CONV/PGML-hard use blue/orange as XA/XH)\n{SUB}", fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(V3 / "fig_final_miss_falsealarm.png")
plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(c - hw, 0), 100 * (c + hw)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300, gridspec_kw=dict(width_ratios=[3, 1.6]))
pmods = ["XA", "XB", "XC", "XH"]
pt = VI[VI.model.isin(pmods)].groupby(["model", "test"])[["n", "nv"]].sum()
w = 0.2
for i, m in enumerate(pmods):
    for k, t_ in enumerate(POOL):
        n_, v_ = pt.loc[(m, t_)]
        lo, hi = wilson(v_, n_)
        x = k + (i - 1.5) * w
        a1.bar(x, 100 * v_ / n_, w, color=CB[m], label=LAB[m] if k == 0 else None)
        a1.errorbar(x, 100 * v_ / n_, yerr=[[100 * v_ / n_ - lo], [hi - 100 * v_ / n_]], color="k", lw=0.8, capsize=2)
        if v_ == 0:
            a1.text(x, hi + 0.4, "0 (bc)" if m == "XH" else "0", ha="center", fontsize=7, rotation=90 if m == "XH" else 0)
a1.set_xticks(range(4), ["A2 rain +5 mm/h", "B1 wind ×1.5", "C1 BLH ×1.5", "C2 inversion +1 K"])
a1.set_ylabel("violation % (pooled sites, horizons, objectives; Wilson 95 % CI)")
a1.set_title("CAMS-modelled PM2.5: controlled what-if violations", fontsize=10)
a1.legend(fontsize=7, frameon=False)
T["nb"] = (T.thermo_bound * T.thermo_n / 100).round().astype(int)
T["ni"] = (T.thermo_identity * T.thermo_n / 100).round().astype(int)
tt = T.groupby("model")[["nb", "ni", "thermo_n"]].sum()
top = 0
for k_, (col, lab) in enumerate([("nb", "bound violations\n(Td>T, Tw>T, Tw<Td)"), ("ni", "identity mismatch\n(|Tw-Stull(T,Td)|>0.5 K)")]):
    for i, m in enumerate(["TW_CONV", "TW_PGML"]):
        v_, n_ = tt.loc[m, col], tt.loc[m, "thermo_n"]
        lo, hi = wilson(v_, n_)
        x = k_ + (i - 0.5) * 0.36
        a2.bar(x, 100 * v_ / n_, 0.36, color=CB[m], label=LAB[m] if k_ == 0 else None)
        a2.errorbar(x, 100 * v_ / n_, yerr=[[100 * v_ / n_ - lo], [hi - 100 * v_ / n_]], color="k", capsize=3, lw=0.8)
        a2.text(x, hi + 0.12, "0 (bc)" if v_ == 0 else f"{100 * v_ / n_:.1f}", ha="center", fontsize=8)
        top = max(top, hi)
a2.set_ylim(0, top * 1.2)
a2.set_xticks([0, 1], ["bound violations\n(Td>T, Tw>T, Tw<Td)", "identity mismatch\n(>0.5 K from Stull)"], fontsize=8)
a2.legend(fontsize=7, frameon=False, loc="upper left")
a2.set_ylabel("% of forecasts (CI ignores autocorrelation)")
a2.set_title("Tw thermodynamic consistency", fontsize=10)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Physical inconsistency; 0 (bc) = zero by construction. {SUB}", fontsize=10)
fig.tight_layout()
fig.savefig(V3 / "fig_final_inconsistency.png")
plt.close(fig)
print("\n".join(f"{'PASS' if ok else 'FAIL'} {n_} | {d}" for n_, ok, d in checks))
