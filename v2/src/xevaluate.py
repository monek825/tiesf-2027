"""Metrics, detection, thresholds, paired block bootstrap, SUMMARY.md from predictions.csv."""
import numpy as np
import pandas as pd
from . import xconfig as X

KEYS = ["site", "horizon", "model", "objective"]
BOOT_REPS, BLOCK, SEED = 1000, 168, 42


def load():
    p = pd.read_csv(X.OUT / "predictions.csv", parse_dates=["origin_time", "target_time"])
    p["err"] = p.y_pred - p.y_true
    p["true_surge"] = (p.y_true - p.pm_now) > p.surge_thr
    p["pred_surge"] = (p.y_pred - p.pm_now) > p.surge_thr
    p["true_high"] = p.y_true > p.high_thr
    p["pred_high"] = p.y_pred > p.high_thr
    return p


def _err(g):
    e = g.err.to_numpy()
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(), n=len(e))


def _folds(p):
    yield "ALL", p
    for f, g in p.groupby("fold"):
        yield f, g


def overall(p):
    out = []
    for keys, g0 in p.groupby(KEYS):
        for f, g in _folds(g0):
            r = _err(g)
            r["R2"] = 1 - (g.err ** 2).sum() / ((g.y_true - g.y_true.mean()) ** 2).sum()
            out.append(dict(zip(KEYS, keys), fold=f, **r))
    return pd.DataFrame(out)


def extreme(p):
    out = []
    for keys, g0 in p.groupby(KEYS):
        for f, g in _folds(g0):
            for ev in ("surge", "high"):
                s = g[g[f"true_{ev}"]]
                if len(s):
                    out.append(dict(zip(KEYS, keys), fold=f, event=ev, **_err(s)))
    return pd.DataFrame(out)


def _det(tp, fp, fn, tn):
    pod = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, POD=pod, miss_pct=100 * (1 - pod), precision=prec, F1=f1,
                FAR=fp / (tp + fp) if tp + fp else np.nan)


def detection(p):
    out = []
    for keys, g0 in p.groupby(KEYS):
        for f, g in _folds(g0):
            for ev in ("surge", "high"):
                t, q = g[f"true_{ev}"].to_numpy(), g[f"pred_{ev}"].to_numpy()
                out.append(dict(zip(KEYS, keys), fold=f, event=ev,
                                **_det((t & q).sum(), (~t & q).sum(), (t & ~q).sum(), (~t & ~q).sum())))
    return pd.DataFrame(out)


def thresholds(p):
    return p.groupby(["site", "horizon", "fold"])[["surge_thr", "high_thr"]].first().reset_index()


def _metrics(sub):
    """sub: dict with arrays err, ts, ps, th, ph (rows resampled). Returns the 7 bootstrap metrics."""
    ae = np.abs(sub["err"])
    m = {"MAE_all": ae.mean()}
    for ev, t, q in (("surge", sub["ts"], sub["ps"]), ("high", sub["th"], sub["ph"])):
        m[f"MAE_{ev}"] = ae[t].mean() if t.any() else np.nan
        tp, fp, fn = (t & q).sum(), (~t & q).sum(), (t & ~q).sum()
        m[f"POD_{ev}"] = tp / (tp + fn) if tp + fn else np.nan
        m[f"F1_{ev}"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return m


def bootstrap(p):
    rng = np.random.default_rng(SEED)
    out = []
    pairs = [("XB", "XA"), ("XC", "XA"), ("XB", "RF")]
    for (site, h), g in p.groupby(["site", "horizon"]):
        origins = np.sort(g.origin_time.unique())
        n = len(origins)
        nb = int(np.ceil(n / BLOCK))
        starts = rng.integers(0, n - BLOCK + 1, size=(BOOT_REPS, nb))
        idxs = [(s[:, None] + np.arange(BLOCK)).ravel()[:n] for s in starts]
        piv = {}
        for (m, o), gg in g.groupby(["model", "objective"]):
            gg = gg.set_index("origin_time").loc[origins]
            piv[(m, o)] = dict(err=gg.err.to_numpy(), ts=gg.true_surge.to_numpy(), ps=gg.pred_surge.to_numpy(),
                               th=gg.true_high.to_numpy(), ph=gg.pred_high.to_numpy())
        rep = {k: pd.DataFrame([_metrics({q: v[ix] for q, v in arr.items()}) for ix in idxs])
               for k, arr in piv.items() if k[0] in ("RF", "XA", "XB", "XC")}
        for obj in ("std", "wext"):
            for a, b in pairs:
                pt = {k: _metrics(piv[(a, obj)])[k] - _metrics(piv[(b, obj)])[k] for k in _metrics(piv[(a, obj)])}
                reps = rep[(a, obj)] - rep[(b, obj)]
                for k in pt:
                    d = reps[k].dropna()
                    fav = (d < 0).mean() if k.startswith("MAE") else (d > 0).mean()
                    out.append(dict(site=site, horizon=h, objective=obj, pair=f"{a}-{b}", metric=k, diff=pt[k],
                                    ci_lo=d.quantile(.025), ci_hi=d.quantile(.975), frac_favour_physics=fav,
                                    n_origins=n))
    return pd.DataFrame(out)


def _md(df, fmt="{:.3f}"):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    h = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return h + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)) + "\n"


def main():
    p = load()
    o, e, d, t, b = overall(p), extreme(p), detection(p), thresholds(p), bootstrap(p)
    for name, df in [("metrics_overall", o), ("metrics_extreme", e), ("detection", d), ("thresholds", t),
                     ("paired_bootstrap", b)]:
        df.to_csv(X.OUT / f"{name}.csv", index=False)
    md = ["# SUMMARY (numbers only; pooled over folds F1-F4 unless stated)\n"]
    for site in X.SITES:
        for h in X.HORIZONS:
            q = dict(site=site, horizon=h)
            sel = lambda df: df[(df.site == site) & (df.horizon == h) & (df.fold == "ALL")].drop(  # noqa: E731
                columns=["site", "horizon", "fold"])
            md.append(f"\n## {site} h={h}\n\n### Overall\n" + _md(sel(o)))
            md.append("\n### True-event rows (MAE/RMSE/bias, n)\n" + _md(sel(e)))
            md.append("\n### Detection\n" + _md(sel(d)))
            md.append("\n### Paired bootstrap (168-h blocks, 1000 reps, seed 42)\n" + _md(
                b[(b.site == site) & (b.horizon == h)].drop(columns=["site", "horizon"])))
    md.append("\n## Thresholds per fold\n" + _md(t))
    (X.OUT / "SUMMARY.md").write_text("".join(md))
    print("wrote metrics")


if __name__ == "__main__":
    main()
