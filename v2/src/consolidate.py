"""One consolidated comparison table from saved extreme/consistency outputs (no retraining).
Run from project root: .venv/bin/python -m v2.src.consolidate"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs" / "extreme"
MODELS = ["RF", "XA", "XB", "XC", "MLR"]
TESTS = {"A2": "rain 5 mm/h (primary)", "A1": "rain 2 mm/h", "B1": "wind x1.5", "C1": "BLH x1.5", "C2": "inversion +1 K"}
EXPECT_UP = {"C2"}  # expected response: non-decrease; others non-increase


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def accuracy_block(h):
    me = pd.read_csv(OUT / "metrics_extreme.csv").query("fold == 'ALL' and horizon == @h")
    de = pd.read_csv(OUT / "detection.csv").query("fold == 'ALL' and horizon == @h")
    mo = pd.read_csv(OUT / "metrics_overall.csv").query("fold == 'ALL' and horizon == @h")
    rows = []
    for (site, model, obj), g in mo.groupby(["site", "model", "objective"]):
        r = {"site": site, "horizon": h, "model": model, "objective": obj, "MAE_all": g.MAE.iloc[0]}
        for ev in ("surge", "high"):
            m = me[(me.site == site) & (me.model == model) & (me.objective == obj) & (me.event == ev)]
            d = de[(de.site == site) & (de.model == model) & (de.objective == obj) & (de.event == ev)]
            r[f"MAE_{ev}"] = m.MAE.iloc[0] if len(m) else np.nan
            r[f"bias_{ev}"] = m.bias.iloc[0] if len(m) else np.nan
            for c in ("miss_pct", "FAR", "F1", "FP"):
                r[f"{c}_{ev}"] = d[c].iloc[0] if len(d) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def consistency_block(h):
    cs = pd.read_csv(OUT / "consistency_summary.csv").query("horizon == @h")
    rows = []
    for (model, obj, test), g in cs.groupby(["model", "objective", "test"]):
        if test not in TESTS:
            continue
        k, n = int(g.n_violations.sum()), int(g.n_eligible.sum())  # pooled over sites
        lo, hi = wilson(k, n)
        rows.append({"horizon": h, "model": model, "objective": obj, "test": test,
                     "viol_pooled_pct": 100 * k / n if n else np.nan, "ci_lo": lo, "ci_hi": hi,
                     "n_viol": k, "n_eligible": n})
    return pd.DataFrame(rows)


def case33_block():
    c = pd.read_csv(OUT / "case33.csv")
    c = c[c.test.isin(TESTS)]
    rows = []
    for test, g in c.groupby("test"):
        for col in [x[:-5] for x in g.columns if x.endswith("_base")]:
            b, p = g[f"{col}_base"], g[f"{col}_pert"]
            eps = np.maximum(1.0, 0.02 * b)
            v = (p < b - eps) if test in EXPECT_UP else (p > b + eps)
            m, o = col.split("_")
            rows.append({"test": test, "model": m, "objective": o, "n_cases": len(g), "n_viol": int(v.sum())})
    return pd.DataFrame(rows)


def main():
    acc = pd.concat([accuracy_block(12), accuracy_block(24)])
    con = pd.concat([consistency_block(12), consistency_block(24)])
    c33 = case33_block()
    acc.to_csv(OUT / "consolidated_accuracy.csv", index=False)
    con.to_csv(OUT / "consolidated_consistency.csv", index=False)
    c33.to_csv(OUT / "consolidated_case33.csv", index=False)

    # Wide headline table: h=12, per site; consistency pooled over sites.
    lines = ["# Consolidated comparison (EXPLORATORY: test period already inspected in V1)", ""]
    for h in (12, 24):
        lines += [f"## Horizon {h} h", "",
                  "| Site | Model | Obj | MAE all | Surge MAE | Surge bias | Surge miss % | Surge FAR | High MAE | High miss % | High FAR |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        a = acc[(acc.horizon == h) & (acc.model.isin(MODELS))].sort_values(["site", "objective", "model"])
        for _, r in a.iterrows():
            lines.append(f"| {r.site} | {r.model} | {r.objective} | {r.MAE_all:.2f} | {r.MAE_surge:.1f} | {r.bias_surge:.1f} | "
                         f"{r.miss_pct_surge:.1f} | {r.FAR_surge:.2f} | {r.MAE_high:.1f} | {r.miss_pct_high:.1f} | {r.FAR_high:.2f} |")
        lines += ["", f"Physical inconsistency, % of eligible perturbation tests that violated (JKT+KRW pooled) [Wilson 95 % CI], n_viol/n:", "",
                  "| Model | Obj | " + " | ".join(f"{t}: {d}" for t, d in TESTS.items()) + " |",
                  "|---|---|" + "---|" * len(TESTS)]
        cc = con[con.horizon == h]
        for (m, o), g in cc.groupby(["model", "objective"]):
            cells = []
            for t in TESTS:
                x = g[g.test == t]
                cells.append(f"{x.viol_pooled_pct.iloc[0]:.1f} [{x.ci_lo.iloc[0]:.1f}, {x.ci_hi.iloc[0]:.1f}] {x.n_viol.iloc[0]}/{x.n_eligible.iloc[0]}" if len(x) else "–")
            lines.append(f"| {m} | {o} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Case set of 33 (h = 12, objective sampling per site, both sites pooled): violations / cases", "",
              "| Test | " + " | ".join(f"{m}_{o}" for m, o in c33[["model", "objective"]].drop_duplicates().itertuples(index=False)) + " |",
              "|---|" + "---|" * len(c33[["model", "objective"]].drop_duplicates())]
    for t, g in c33.groupby("test"):
        g = g.groupby(["model", "objective"], sort=False)[["n_viol", "n_cases"]].sum()
        lines.append(f"| {t} | " + " | ".join(f"{int(r.n_viol)}/{int(r.n_cases)}" for r in g.itertuples()) + " |")
    (OUT / "CONSOLIDATED.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
