"""Metrics, bootstrap, worst errors, extreme-event detection. Reads predictions.csv + feature frames only."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from . import config as C

PRED = C.OUT / "predictions.csv"
UNITS = {"pm25": "µg/m³", "wb": "°C"}
KEYS = ["location", "target", "model"]
BLOCK, REPS, SEED = 168, 1000, 42
PRE_START, PRE_END = pd.Timestamp("2023-12-12 00:00"), pd.Timestamp("2024-12-31 23:00")
PM25_FIXED = 55.5


def load():
    return pd.read_csv(PRED, parse_dates=["origin_time", "target_time"])


def _m(g):
    y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
    return pd.Series({"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)),
                      "R2": r2_score(y, p), "n": len(g)})


def metrics(df, extra=()):
    keys = KEYS + list(extra)
    out = df.groupby(keys).apply(_m, include_groups=False).reset_index()
    out["n"] = out["n"].astype(int)
    out["units"] = out.target.map(UNITS)
    return out


def block_boot(d, rng_seed=SEED, block=BLOCK, reps=REPS):
    """d: per-row error difference (ordered by time). Returns (mean, lo, hi, frac_positive)."""
    n = len(d); nb = -(-n // block); rng = np.random.default_rng(rng_seed)
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    means = d[idx].mean(axis=1)
    return d.mean(), *np.percentile(means, [2.5, 97.5]), float((means > 0).mean())


def _wide(g, col="y_pred"):
    return g.pivot_table(index="origin_time", columns="model", values=col).sort_index()


def improvement(df):
    rows = []
    comps = [("M4_physics_xgboost", "M3_xgboost"), ("M2_random_forest", "M3_xgboost"),
             ("M4_physics_xgboost", "M2_random_forest")]  # (new, base)
    for (loc, tg), g in df.groupby(["location", "target"]):
        for scope, sub in [("overall", g)] + [(s, g[g.season == s]) for s in ("rainy", "dry")]:
            y = sub.drop_duplicates("origin_time").set_index("origin_time").y_true.sort_index()
            P = _wide(sub)
            for new, base in comps:
                ea, eb = (P[new] - y).abs().to_numpy(), (P[base] - y).abs().to_numpy()
                sa, sb = ((P[new] - y) ** 2).mean() ** .5, ((P[base] - y) ** 2).mean() ** .5
                mean, lo, hi, fr = block_boot(eb - ea)
                rows.append(dict(location=loc, target=tg, scope=scope, comparison=f"{new}_vs_{base}",
                                 MAE_base=eb.mean(), MAE_new=ea.mean(), rel_improvement_MAE=(eb.mean() - ea.mean()) / eb.mean(),
                                 RMSE_base=sb, RMSE_new=sa, rel_improvement_RMSE=(sb - sa) / sb,
                                 MAE_diff_base_minus_new=mean, CI95_lo=lo, CI95_hi=hi, frac_reps_new_better=fr,
                                 n=len(y), units=UNITS[tg]))
    return pd.DataFrame(rows)


def worst_errors(df, k=3, min_gap_h=24):
    rows = []
    for (loc, tg), g in df.groupby(["location", "target"]):
        P = _wide(g); y = g.drop_duplicates("origin_time").set_index("origin_time").sort_index()
        tt = y.target_time; season = y.season
        err = (P["M4_physics_xgboost"] - y.y_true).abs().sort_values(ascending=False)
        chosen = []
        for o in err.index:
            if all(abs((tt[o] - tt[c]) / pd.Timedelta(hours=1)) >= min_gap_h for c in chosen):
                chosen.append(o)
            if len(chosen) == k:
                break
        for r, o in enumerate(chosen, 1):
            rows.append(dict(location=loc, target=tg, rank=r, origin_time=o, target_time=tt[o], season=season[o],
                             y_true=y.y_true[o], abs_err_M4=err[o], **{f"pred_{m}": P.loc[o, m] for m in C.MODEL_NAMES},
                             units=UNITS[tg], selection_rule=f"top |M4 error|; picks >= {min_gap_h} h apart in target_time"))
    return pd.DataFrame(rows)


def thresholds():
    rows = []
    for loc in C.LOCATIONS:
        f = pd.read_pickle(C.PROC / f"features_{loc}.pkl")
        tt = f.index + pd.Timedelta(hours=C.HORIZON)
        m = (tt >= PRE_START) & (tt <= PRE_END)
        for tg, col in (("pm25", "y_pm25"), ("wb", "y_wb")):
            s = f.loc[m, col].dropna()
            if tg == "pm25":
                rows.append(dict(location=loc, target=tg, threshold_name="fixed_55.5", value=PM25_FIXED, units=UNITS[tg],
                                 n_ref=len(s), source="ISPU/EPA unhealthy 24-h breakpoint applied hourly (proxy)"))
            rows.append(dict(location=loc, target=tg, threshold_name="P95", value=float(np.percentile(s, 95)), units=UNITS[tg],
                             n_ref=len(s), source=f"P95 of reference target series, target_time {PRE_START:%Y-%m-%d}..{PRE_END:%Y-%m-%d}"))
    return pd.DataFrame(rows)


def extreme_detection(df, th):
    rows = []
    for t in th.itertuples():
        g = df[(df.location == t.location) & (df.target == t.target)]
        for m, gm in g.groupby("model"):
            ev, pr = gm.y_true > t.value, gm.y_pred > t.value
            tp, fp, fn = int((ev & pr).sum()), int((~ev & pr).sum()), int((ev & ~pr).sum())
            div = lambda a, b: a / b if b else np.nan
            rows.append(dict(location=t.location, target=t.target, threshold_name=t.threshold_name, threshold=t.value,
                             model=m, n=len(gm), base_rate=ev.mean(), TP=tp, FP=fp, FN=fn,
                             POD=div(tp, tp + fn), FAR=div(fp, tp + fp), CSI=div(tp, tp + fp + fn),
                             F1=div(2 * tp, 2 * tp + fp + fn)))
    return pd.DataFrame(rows)


def _md(df, title, note):
    d = df.copy()
    for c in d.select_dtypes("float"):
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return f"## {title}\n{note}\n\n{head}" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.to_numpy()) + "\n\n"


def main():
    df = load(); O = C.OUT
    met = metrics(df); met.to_csv(O / "metrics.csv", index=False)
    fm = metrics(df, ["fold"]); fm.to_csv(O / "fold_metrics.csv", index=False)
    sm = metrics(df, ["season"]); sm.to_csv(O / "seasonal_metrics.csv", index=False)
    imp = improvement(df); imp.to_csv(O / "improvement_m4_vs_m3.csv", index=False)
    we = worst_errors(df); we.to_csv(O / "worst_errors.csv", index=False)
    th = thresholds(); th.to_csv(O / "thresholds.csv", index=False)
    ed = extreme_detection(df, th); ed.to_csv(O / "extreme_detection.csv", index=False)
    # self-check
    r = met.sample(1, random_state=0).iloc[0]
    g = df[(df.location == r.location) & (df.target == r.target) & (df.model == r.model)]
    assert np.isclose((g.y_true - g.y_pred).abs().mean(), r.MAE)
    md = "# Results summary (auto-generated by src/evaluate.py)\n\nPM2.5 is CAMS-modelled (reference), not observed.\n\n"
    md += _md(met, "Pooled metrics", "MAE/RMSE/R2 per model, pooled over folds F1-F4.")
    md += _md(imp[imp.scope == "overall"].drop(columns=["scope"]), "Model comparisons (overall)",
              "rel_improvement = (base-new)/base; CI95 = moving-block bootstrap (168 h, 1000 reps, seed 42) of MAE_base - MAE_new.")
    md += _md(imp[imp.scope != "overall"][["location", "target", "scope", "comparison", "rel_improvement_MAE", "MAE_diff_base_minus_new", "CI95_lo", "CI95_hi", "frac_reps_new_better"]],
              "Model comparisons by season", "Same definitions, per season.")
    md += _md(fm, "Per-fold metrics", "Pooled over rows within each fold.")
    md += _md(sm, "Seasonal metrics", "Rainy = Nov-Apr target months, dry = May-Oct.")
    md += _md(th.drop(columns=["source"]), "Thresholds", "Pre-test period target times 2023-12-12 to 2024-12-31 only.")
    md += _md(ed.drop(columns=["TP", "FP", "FN"]), "Extreme-event detection", "Hourly exceedance of threshold; test period pooled.")
    md += _md(we.drop(columns=["selection_rule"]), "Worst M4 errors", "Top 3 per location x target, >= 24 h apart.")
    (O / "results_summary.md").write_text(md)
    print(met.round(3).to_string())


if __name__ == "__main__":
    main()
