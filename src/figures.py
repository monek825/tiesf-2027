"""Publication figures + SHAP. Reads outputs/*.csv and predictions; no hard-coded results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from . import config as C, data, features

FIG = C.OUT / "figures"
COL = {"M1_persistence": "#7f7f7f", "M2_random_forest": "#009E73", "M3_xgboost": "#0072B2", "M4_physics_xgboost": "#D55E00"}
SHORT = {"M1_persistence": "M1 persistence", "M2_random_forest": "M2 random forest", "M3_xgboost": "M3 XGBoost", "M4_physics_xgboost": "M4 physics+XGBoost"}
LOCN = {"JKT": "Jakarta (gridded)", "KRW": "Karawang (gridded)"}
TGN = {"pm25": "PM2.5 (CAMS-modelled)", "wb": "Wet-bulb temperature"}
UN = {"pm25": "µg/m³", "wb": "°C"}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 100})
MODELS = C.MODEL_NAMES


def _save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight"); plt.close(fig)


def _grid(figsize=(10, 7), **kw):
    return plt.subplots(2, 2, figsize=figsize, **kw)  # rows = target, cols = location


def _legend(fig, ax):
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in MODELS]
    fig.legend(h, [SHORT[m] for m in MODELS], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))


def fig1(met):
    fig, axs = _grid((11, 7.5))
    for i, tg in enumerate(C.TARGETS):
        for j, loc in enumerate(C.LOCATIONS):
            ax = axs[i, j]; g = met[(met.target == tg) & (met.location == loc)].set_index("model").loc[MODELS]
            x = np.arange(2); w = 0.2
            for k, m in enumerate(MODELS):
                ax.bar(x + (k - 1.5) * w, [g.loc[m, "MAE"], g.loc[m, "RMSE"]], w, color=COL[m])
            ax.set_xticks(x, ["MAE", "RMSE"]); ax.set_ylabel(f"Error ({UN[tg]})")
            ax.set_title(f"{TGN[tg]}, {LOCN[loc]}")
    fig.suptitle("24 h-ahead forecast error vs reference, pooled over folds F1-F4", y=1.0)
    fig.tight_layout(); _legend(fig, axs[0, 0]); _save(fig, "fig1_error_comparison.png")


def fig2(met):
    fr = {l: pd.read_pickle(C.PROC / f"features_{l}.pkl") for l in C.LOCATIONS}
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    lc = {"JKT": "#CC79A7", "KRW": "#56B4E9"}
    for ax, col, tg in [(axs[0], "y_pm25", "pm25"), (axs[1], "y_wb", "wb")]:
        for j, loc in enumerate(C.LOCATIONS):
            f = fr[loc]; s = f[col].dropna(); s.index = s.index + pd.Timedelta(hours=C.HORIZON)
            q = s.groupby(s.index.month).quantile([.25, .5, .75]).unstack()
            ax.plot(q.index, q[.5], color=lc[loc], marker="o", label=LOCN[loc])
            ax.fill_between(q.index, q[.25], q[.75], color=lc[loc], alpha=.2)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND")); ax.set_xlabel("Month of year")
        ax.set_ylabel(f"{TGN[tg]} ({UN[tg]})"); ax.set_title(f"Reference {TGN[tg]}: monthly median and IQR")
    axs[0].legend(frameon=False)
    p = pd.read_csv(C.OUT / "predictions.csv", usecols=["location", "target", "model", "y_true"])
    ym = p[p.model == MODELS[0]].groupby(["location", "target"]).y_true.mean()
    ax = axs[2]; xs = np.arange(4); w = .18
    cases = [(l, t) for t in C.TARGETS for l in C.LOCATIONS]
    for k, m in enumerate(MODELS):
        v = [met[(met.location == l) & (met.target == t) & (met.model == m)].MAE.iloc[0] / ym[(l, t)] for l, t in cases]
        ax.bar(xs + (k - 1.5) * w, v, w, color=COL[m], label=SHORT[m])
    ax.set_xticks(xs, [f"{'PM2.5' if t == 'pm25' else 'Wet-bulb'}\n{l}" for l, t in cases])
    ax.set_ylabel("Normalised MAE (MAE / mean reference)"); ax.set_title("Forecast error, normalised")
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Two gridded points compared (Jakarta vs Karawang); descriptive only, no causal claim", y=1.02)
    fig.tight_layout(); _save(fig, "fig2_jakarta_vs_karawang.png")


def fig3(sm):
    fig, axs = _grid((11, 7.5))
    for i, tg in enumerate(C.TARGETS):
        for j, loc in enumerate(C.LOCATIONS):
            ax = axs[i, j]; g = sm[(sm.target == tg) & (sm.location == loc)]
            for k, m in enumerate(MODELS):
                v = [g[(g.model == m) & (g.season == s)].MAE.iloc[0] for s in ("rainy", "dry")]
                ax.bar(np.arange(2) + (k - 1.5) * .2, v, .2, color=COL[m])
            ax.set_xticks([0, 1], ["Rainy (Nov-Apr)", "Dry (May-Oct)"]); ax.set_ylabel(f"MAE ({UN[tg]})")
            ax.set_title(f"{TGN[tg]}, {LOCN[loc]}")
    fig.suptitle("MAE by season (season of target time), pooled over folds", y=1.0)
    fig.tight_layout(); _legend(fig, axs[0, 0]); _save(fig, "fig3_seasonal.png")


def fig4(fm):
    fig, axs = _grid((11, 7.5))
    for i, tg in enumerate(C.TARGETS):
        for j, loc in enumerate(C.LOCATIONS):
            ax = axs[i, j]
            for m in MODELS:
                g = fm[(fm.target == tg) & (fm.location == loc) & (fm.model == m)].sort_values("fold")
                ax.plot(g.fold, g.MAE, marker="o", color=COL[m])
            ax.set_xlabel("Fold (F1 = H1 2025 ... F4 = H2 2026)"); ax.set_ylabel(f"MAE ({UN[tg]})")
            ax.set_title(f"{TGN[tg]}, {LOCN[loc]}")
    fig.suptitle("MAE per walk-forward fold", y=1.0)
    fig.tight_layout(); _legend(fig, axs[0, 0]); _save(fig, "fig4_fold_mae.png")


def shap_all():
    rng_rows = []
    m3c = {}
    for loc in C.LOCATIONS:
        for tg in C.TARGETS:
            cols3 = list(pd.read_pickle(C.PROC / f"F4_test_X_M3_xgboost_{loc}_{tg}.pkl").columns)
            for mn in ("M4_physics_xgboost", "M3_xgboost"):
                X = pd.read_pickle(C.PROC / f"F4_test_X_{mn}_{loc}_{tg}.pkl")
                X = X.iloc[np.random.default_rng(42).choice(len(X), min(2000, len(X)), replace=False)]
                b = xgb.Booster(); b.load_model(str(C.MODELS_DIR / f"{mn}_{loc}_{tg}_F4.json"))
                sv = shap.TreeExplainer(b)(X)
                sv.feature_names = list(X.columns)
                tag = f"{mn[:2]}_{loc}_{tg}"
                if mn.startswith("M4"):
                    plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False)
                    plt.title(f"SHAP (model attribution, not causal): M4, {LOCN[loc]}, {TGN[tg]}", fontsize=10)
                    plt.savefig(FIG / f"shap_beeswarm_{tag}.png", bbox_inches="tight", dpi=300); plt.close("all")
                plt.figure(); shap.plots.bar(sv, max_display=15, show=False)
                plt.title(f"Mean |SHAP|: {mn[:2]}, {LOCN[loc]}, {TGN[tg]} ({UN[tg]})", fontsize=10)
                plt.savefig(FIG / f"shap_bar_{tag}.png", bbox_inches="tight", dpi=300); plt.close("all")
                imp = np.abs(sv.values).mean(0)
                for c, v in zip(X.columns, imp):
                    rng_rows.append(dict(model=mn, location=loc, target=tg, feature=c, mean_abs_shap=v,
                                         is_physics=c not in cols3))
    d = pd.DataFrame(rng_rows); d.to_csv(C.OUT / "shap_importance.csv", index=False)
    share = d[d.model.str.startswith("M4")].groupby(["location", "target"]).apply(
        lambda g: g[g.is_physics].mean_abs_shap.sum() / g.mean_abs_shap.sum(), include_groups=False)
    share.rename("physics_share_of_mean_abs_shap").to_csv(C.OUT / "shap_physics_share.csv")
    print("physics share (M4):\n", share.round(3).to_string())
    for k, g in d[d.model.str.startswith("M4")].groupby(["location", "target"]):
        print(k, g.nlargest(5, "mean_abs_shap").feature.tolist())


def event_figs(p, th):
    for tg, tag, what in [("pm25", "pm25", "PM2.5 (CAMS-modelled)"), ("wb", "wb", "upper-tail wet-bulb")]:
        for loc in C.LOCATIONS:
            g = p[(p.location == loc) & (p.target == tg)]
            ref = g[g.model == MODELS[0]].sort_values("target_time")
            r = ref.loc[ref.y_true.idxmax()]; t0 = r.target_time
            lo, hi = t0 - pd.Timedelta(hours=84), t0 + pd.Timedelta(hours=84)
            fig, ax = plt.subplots(figsize=(12, 4.8))
            ax.plot(ref.target_time, ref.y_true, color="k", lw=2.2, label="Reference")
            for m in MODELS:
                gm = g[g.model == m].sort_values("target_time")
                ax.plot(gm.target_time, gm.y_pred, color=COL[m], lw=1.3, label=SHORT[m])
            tt = th[(th.location == loc) & (th.target == tg)]
            for _, t in tt.iterrows():
                ax.axhline(t.value, color="k", ls="--" if t.threshold_name == "P95" else ":", lw=1,
                           label=f"{'P95' if t.threshold_name == 'P95' else 'Fixed 55.5'} = {t.value:.1f} {UN[tg]}")
            ax.set_xlim(lo, hi)
            w = g[(g.target_time >= lo) & (g.target_time <= hi)]
            vals = np.r_[w.y_true, w.y_pred, tt.value]; pad = .05 * np.ptp(vals); ax.set_ylim(vals.min() - pad, vals.max() + pad)
            ax.set_xlabel("Target time (local grid time)", labelpad=4); ax.set_ylabel(f"{what} ({UN[tg]})")
            ax.set_title(f"{LOCN[loc]}: 24 h-ahead forecasts around the maximum {what}")
            fig.text(0.01, -0.02, f"Window: target_time of the maximum reference value in the pooled test set ({t0}) ± 84 h; "
                     f"pre-test P95{' and 55.5 proxy' if tg == 'pm25' else ''} thresholds.", fontsize=9)
            ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2))
            import matplotlib.dates as md
            ax.xaxis.set_major_formatter(md.DateFormatter("%d %b")); fig.tight_layout(); _save(fig, f"fig_event_{tag}_{loc}.png")


def scatter(p):
    fig, axs = _grid((10, 9))
    for i, tg in enumerate(C.TARGETS):
        for j, loc in enumerate(C.LOCATIONS):
            ax = axs[i, j]; g = p[(p.location == loc) & (p.target == tg)]
            lim = [g.y_true.min(), max(g.y_true.max(), g.y_pred.max())]
            for m in ("M3_xgboost", "M4_physics_xgboost"):
                gm = g[g.model == m]
                ax.scatter(gm.y_true, gm.y_pred, s=4, alpha=.12, color=COL[m], label=SHORT[m], rasterized=True)
            ax.plot(lim, lim, "k-", lw=1, label="1:1")
            ax.set_xlabel(f"Reference ({UN[tg]})"); ax.set_ylabel(f"Predicted ({UN[tg]})")
            ax.set_title(f"{TGN[tg]}, {LOCN[loc]}")
            lg = ax.legend(frameon=False, markerscale=4, fontsize=9)
            for h in lg.legend_handles: h.set_alpha(1)
    fig.suptitle("Predicted vs reference, pooled test folds", y=1.0)
    fig.tight_layout(); _save(fig, "fig_pred_vs_ref_scatter.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    O = C.OUT
    met, sm, fm = (pd.read_csv(O / f) for f in ("metrics.csv", "seasonal_metrics.csv", "fold_metrics.csv"))
    th = pd.read_csv(O / "thresholds.csv")
    p = pd.read_csv(O / "predictions.csv", parse_dates=["origin_time", "target_time"])
    fig1(met); fig2(met); fig3(sm); fig4(fm); event_figs(p, th); scatter(p); shap_all()


if __name__ == "__main__":
    main()
