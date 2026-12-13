"""Response-curve figures (h=12, std objective)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import xconfig as X

SPEC = {"rain": ("fig_response_wet.png", "Rain added at t-2..t (mm/h)"),
        "wind": ("fig_response_dispersion.png", "Wind-speed factor, t-5..t"),
        "blh": ("fig_response_dispersion.png", "BLH factor, t-5..t"),
        "temp": ("fig_response_stability.png", "Upper-level T change (K), t-5..t")}
COL = {"RF": "#1b9e77", "XA": "#d95f02", "XB": "#7570b3", "XC": "#e7298a", "MLR": "#666666"}


def _panel(ax, d, xlabel, site, note):
    for m, g in d.groupby("model"):
        g = g.sort_values("magnitude")
        ax.plot(g.magnitude, g.mean_delta, "--" if m == "MLR" else "-", color=COL[m], marker="o", ms=3, label=m)
        if m != "MLR":
            ax.fill_between(g.magnitude, g.q25, g.q75, color=COL[m], alpha=0.10)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_title(f"{site}{note}", fontsize=9)


def make(cur, caps):
    for fn in sorted({v[0] for v in SPEC.values()}):
        keys = [k for k, v in SPEC.items() if v[0] == fn]
        fig, axs = plt.subplots(len(keys), 2, figsize=(9, 3.2 * len(keys)), squeeze=False)
        for i, k in enumerate(keys):
            for j, site in enumerate(X.SITES):
                d = cur[(cur.curve == k) & (cur.site == site)]
                note = ""
                if k == "rain":
                    cp = [v["precip_wet_p99"] for kk, v in caps.items() if kk.startswith(f"{site}_12_")]
                    note = f" (rain capped at training wet-hour P99 = {min(cp):.1f}-{max(cp):.1f} mm/h)" if cp else ""
                if k == "wind":
                    note = " (values capped at training P99)"
                if k == "blh":
                    note = " (values capped at hour-of-day P95)"
                _panel(axs[i, j], d, SPEC[k][1], site, note)
                axs[i, j].set_ylabel("mean ŷ_pert − ŷ_base, µg/m³ (band: IQR)")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("Response curves, h = 12, std objective", fontsize=10)
        fig.tight_layout()
        fig.savefig(X.OUT / fn, dpi=130)
        plt.close(fig)
