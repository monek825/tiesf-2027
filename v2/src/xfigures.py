"""Figures: surge episodes (h12), miss vs false-alarm, overall vs extreme MAE."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import xconfig as X, xevaluate as E

COL = {"P": "#888888", "MLR": "#a6761d", "RF": "#1b7837", "XA": "#4575b4", "XB": "#d95f02", "XC": "#7b3294"}


def _surge_picks(g, k=3, gap=72):
    d = g[g.model == "P"].assign(delta=lambda x: x.y_true - x.pm_now).sort_values("delta", ascending=False)
    picks = []
    for r in d.itertuples():
        if all(abs((r.target_time - t).total_seconds()) >= gap * 3600 for t in picks):
            picks.append(r.target_time)
        if len(picks) == k:
            break
    return picks


def surge_episodes(p, site, h=12):
    g = p[(p.site == site) & (p.horizon == h)]
    ref = g[g.model == "P"].drop_duplicates("target_time").set_index("target_time").y_true
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    for ax, t in zip(axes, _surge_picks(g)):
        w = pd.Timedelta(hours=48)
        ax.plot(ref.loc[t - w:t + w], color="black", lw=2, label="reference")
        for m in ["P", "RF", "XA", "XB", "XC"]:
            s = g[(g.model == m) & (g.objective.isin(["none", "std"]))].set_index("target_time").y_pred
            ax.plot(s.loc[t - w:t + w], color=COL[m], lw=1.2, label=m)
        ax.axvline(t, color="red", ls=":")
        ax.set_title(f"{site} h{h}: true surge at {t:%Y-%m-%d %H:%M} (delta {g[(g.model=='P')&(g.target_time==t)].eval('y_true-pm_now').iloc[0]:.0f})", fontsize=10)
        ax.set_ylabel("PM2.5 ug/m3")
    axes[0].legend(ncol=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(X.OUT / f"fig_surge_episodes_{site}_h12.png", dpi=130)
    plt.close(fig)


def miss_false_alarm(d):
    d = d[(d.fold == "ALL") & (d.model != "P")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey="row")
    for j, (ev, h) in enumerate([(e, h) for e in ("surge", "high") for h in X.HORIZONS]):
        for i, (col, lab) in enumerate([("miss_pct", "miss %"), ("FAR", "FAR")]):
            ax = axes[i, j]
            s = d[(d.event == ev) & (d.horizon == h)]
            labels = [f"{m}-{o}" for m, o in s[["model", "objective"]].drop_duplicates().itertuples(index=False)]
            for k, site in enumerate(X.SITES):
                v = s[s.site == site].set_index(["model", "objective"])[col]
                v = v.reindex(pd.MultiIndex.from_tuples([tuple(l.split("-")) for l in labels]))
                ax.bar(np.arange(len(labels)) + 0.4 * k, v.to_numpy() * (1 if col == "miss_pct" else 100),
                       width=0.4, label=site)
            ax.set_xticks(np.arange(len(labels)) + 0.2, labels, rotation=70, fontsize=7)
            ax.set_title(f"{ev} h{h}", fontsize=9)
            ax.set_ylabel(lab + (" (%)" if col == "FAR" else ""))
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(X.OUT / "fig_miss_falsealarm.png", dpi=130)
    plt.close(fig)


def overall_vs_extreme(o, e):
    o = o[o.fold == "ALL"][KEY := ["site", "horizon", "model", "objective", "MAE"]]
    e = e[(e.fold == "ALL") & (e.event == "surge")][["site", "horizon", "model", "objective", "MAE"]]
    m = o.merge(e, on=KEY[:4], suffixes=("_all", "_surge"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, ((site, h), g) in zip(axes.ravel(), m.groupby(["site", "horizon"])):
        for r in g.itertuples():
            ax.scatter(r.MAE_all, r.MAE_surge, color=COL[r.model], marker="o" if r.objective != "wext" else "^", s=60)
            ax.annotate(f"{r.model}{'*' if r.objective == 'wext' else ''}", (r.MAE_all, r.MAE_surge), fontsize=8)
        ax.set_title(f"{site} h{h} (* = wext)")
        ax.set_xlabel("overall MAE"); ax.set_ylabel("MAE on true-surge rows")
    fig.tight_layout()
    fig.savefig(X.OUT / "fig_overall_vs_extreme_mae.png", dpi=130)
    plt.close(fig)


def main():
    p = E.load()
    for s in X.SITES:
        surge_episodes(p, s)
    miss_false_alarm(pd.read_csv(X.OUT / "detection.csv"))
    overall_vs_extreme(pd.read_csv(X.OUT / "metrics_overall.csv"), pd.read_csv(X.OUT / "metrics_extreme.csv"))
    print("figures done")


if __name__ == "__main__":
    main()
