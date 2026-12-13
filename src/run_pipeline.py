"""Run all folds x locations x targets; write outputs/predictions.csv and F4 artefacts."""
import hashlib, time
import numpy as np
import pandas as pd
from . import config as C, data, features, models, validation


def _log(fh, msg):
    print(msg); fh.write(msg + "\n"); fh.flush()


def main():
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True); C.PROC.mkdir(parents=True, exist_ok=True)
    t00 = time.time()
    rows = []
    with open(C.OUT / "run_log.txt", "w") as log:
        for f in C.RAW_CSVS:
            _log(log, f"sha256 {f} {hashlib.sha256((C.ROOT / f).read_bytes()).hexdigest()}")
        for loc in C.LOCATIONS:
            frame, common, phys = features.build(data.load_location(loc))
            frame.to_pickle(C.PROC / f"features_{loc}.pkl")
            for tkey, (ycol, pcol) in C.TARGETS.items():
                ok = frame[ycol].notna().to_numpy()
                for fold, tr, te in validation.fold_masks(frame.index, ok):
                    te = te & frame[pcol].notna().to_numpy()   # eval set identical for M1-M4
                    Xtr, ytr, Xte, yte = frame[tr], frame.loc[tr, ycol], frame[te], frame.loc[te, ycol]
                    _log(log, f"{loc} {tkey} {fold}: train n={tr.sum()} {Xtr.index.min()}..{Xtr.index.max()} "
                              f"(labels<= {Xtr.index.max() + pd.Timedelta(hours=C.HORIZON)}) | test n={te.sum()} "
                              f"{Xte.index.min()}..{Xte.index.max()} | embargo ok")
                    preds = {"M1_persistence": models.m1_persistence(Xte, pcol)}
                    for name, mk, cols in [("M2_random_forest", models.make_rf, common),
                                           ("M3_xgboost", models.make_xgb, common),
                                           ("M4_physics_xgboost", models.make_xgb, common + phys)]:
                        t0 = time.time(); m = mk().fit(Xtr[cols], ytr); preds[name] = m.predict(Xte[cols])
                        _log(log, f"   {name} fit+predict {time.time()-t0:.1f}s")
                        if fold == "F4" and name in ("M3_xgboost", "M4_physics_xgboost"):
                            m.save_model(str(C.MODELS_DIR / f"{name}_{loc}_{tkey}_F4.json"))
                            Xte[cols].to_pickle(C.PROC / f"F4_test_X_{name}_{loc}_{tkey}.pkl")
                    for name, p in preds.items():
                        tt = Xte.index + pd.Timedelta(hours=C.HORIZON)
                        rows.append(pd.DataFrame({
                            "location": loc, "target": tkey, "fold": fold, "origin_time": Xte.index,
                            "target_time": tt,
                            "season": np.where(tt.month.isin([11, 12, 1, 2, 3, 4]), "rainy", "dry"),
                            "model": name, "y_true": yte.to_numpy(), "y_pred": p}))
        df = pd.concat(rows, ignore_index=True)
        for _, g in df.groupby(["location", "target", "fold"]):  # identical eval rows across models
            ref = g[g.model == C.MODEL_NAMES[0]].origin_time.to_numpy()
            assert all((g[g.model == m].origin_time.to_numpy() == ref).all() for m in C.MODEL_NAMES)
        df.to_csv(C.OUT / "predictions.csv", index=False)
        _log(log, f"predictions.csv rows={len(df)} total runtime {time.time()-t00:.0f}s")


if __name__ == "__main__":
    main()
