"""Train all models for site x horizon x fold; write predictions.csv, models/, features json, drop log."""
import json
import sys
import time
import numpy as np
import pandas as pd
from . import xconfig as X, xdata, xfeatures, xmodels as M

GROUPS = {"P": "none", "MLR": "std"}


def fold_masks(index, h, test_start, test_end, y, pm_now):
    """Train: label time (origin+h) <= test_start - 48 h, valid y/pm_now. Test: origins in the fold window."""
    ok = y.notna() & pm_now.notna()
    label = index + pd.Timedelta(hours=h)
    train = (label <= test_start - pd.Timedelta(hours=X.EMBARGO)) & ok
    test = (index >= test_start) & (index <= test_end) & ok
    return np.asarray(train), np.asarray(test)


def thresholds(y_train, pm_train):
    """Surge thr = P90 of positive delta in training labels; high thr = P90(y_train). Training rows only."""
    d = np.asarray(y_train, float) - np.asarray(pm_train, float)
    return float(np.percentile(d[d > 0], 90)), float(np.percentile(y_train, 90))


def drop_sparse(frame, cols, train_masks):
    """Drop features with >30 % NaN in the training rows of ANY fold. Returns (kept, dropped list)."""
    keep, dropped = [], []
    for c in cols:
        if c.startswith(X.SPARSE_EXEMPT):
            keep.append(c)
            continue
        worst = max(frame.loc[m, c].isna().mean() for m in train_masks)
        (dropped if worst > 1 - X.MIN_NONNAN else keep).append((c, worst) if worst > 1 - X.MIN_NONNAN else c)
    return keep, dropped


def main(sites=None, horizons=None, models_dir=None):
    sites, horizons = sites or X.SITES, horizons or X.HORIZONS
    mdir = models_dir or X.MODELS
    mdir.mkdir(parents=True, exist_ok=True)
    rows, drops, ntrees, t0 = [], [], {}, time.time()
    for site in sites:
        raw = xdata.load_raw(site)
        for v in X.OPTIONAL_RAW:
            if v not in raw.columns:
                drops.append(dict(site=site, horizon="all", item=v, reason="absent from raw files", nan_frac=np.nan))
        for h in horizons:
            frame, CONV, PHYS = xfeatures.build(raw, h)
            masks = [fold_masks(frame.index, h, s, e, frame["y"], frame["pm_now"]) for _, s, e in X.FOLDS]
            CONV, d1 = drop_sparse(frame, CONV, [m[0] for m in masks])
            PHYS, d2 = drop_sparse(frame, PHYS, [m[0] for m in masks])
            drops += [dict(site=site, horizon=h, item=c, reason=">30% NaN in training", nan_frac=w) for c, w in d1 + d2]
            drops.append(dict(site=site, horizon=h, item="lapse_source", reason=str(frame.attrs.get("lapse_source")), nan_frac=np.nan))
            (mdir / f"{site}_h{h}_features.json").write_text(json.dumps({"CONV": CONV, "PHYS": PHYS}))
            label = frame.index + pd.Timedelta(hours=h)
            for (fold, ts, te), (trm, tem) in zip(X.FOLDS, masks):
                ytr, ptr = frame.loc[trm, "y"].to_numpy(), frame.loc[trm, "pm_now"].to_numpy()
                s_thr, h_thr = thresholds(ytr, ptr)
                te_df = frame[tem]
                base = dict(site=site, horizon=h, fold=fold, origin_time=te_df.index,
                            target_time=te_df.index + pd.Timedelta(hours=h), y_true=te_df["y"].to_numpy(),
                            pm_now=te_df["pm_now"].to_numpy(), surge_thr=s_thr, high_thr=h_thr)
                add = lambda m, o, p: rows.append(pd.DataFrame(dict(base, model=m, objective=o, y_pred=p)))  # noqa: E731
                add("P", "none", te_df["pm_now"].to_numpy())
                lt_in, val_in = M.inner_split(label[trm])
                for obj in ("std", "wext"):
                    w = M.sample_weights(ytr, obj)
                    for mid in ["MLR", "RF", "XA", "XB", "XC"]:
                        if mid == "MLR" and obj != "std":
                            continue
                        cols = CONV if mid in ("MLR", "RF", "XA") else CONV + PHYS
                        t1 = time.time()
                        fit = M.fit(mid, frame.loc[trm, cols], ytr, w, val_in, inner_train_mask=lt_in)
                        add(mid, obj, M.predict(fit, te_df))
                        M.save(fit, mdir / f"{site}_h{h}_{fold}_{mid}_{obj}")
                        ntrees[f"{site}_h{h}_{fold}_{mid}_{obj}"] = fit["n_trees"]
                        print(f"{site} h{h} {fold} {mid:3s} {obj:4s} n_trees={fit['n_trees']} {time.time()-t1:5.1f}s "
                              f"(total {time.time()-t0:.0f}s)", flush=True)
    pred = pd.concat(rows, ignore_index=True)
    # identical evaluation rows across models within site x horizon x fold
    for _, g in pred.groupby(["site", "horizon", "fold"]):
        ref = g[g.model == "P"].origin_time.to_numpy()
        for _, gg in g.groupby(["model", "objective"]):
            assert np.array_equal(gg.origin_time.to_numpy(), ref), "eval rows differ across models"
    X.OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(X.OUT / "predictions.csv", index=False)
    pd.DataFrame(drops).to_csv(X.OUT / "dropped_variables.csv", index=False)
    (mdir / "ntrees.json").write_text(json.dumps(ntrees, indent=1))
    print(f"done {time.time()-t0:.0f}s, {len(pred)} rows")


if __name__ == "__main__":
    main([sys.argv[1]] if len(sys.argv) > 1 else None, [int(sys.argv[2])] if len(sys.argv) > 2 else None)
