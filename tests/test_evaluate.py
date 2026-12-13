import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from src import evaluate as E

DF = E.load()
MET = pd.read_csv(E.C.OUT / "metrics.csv") if (E.C.OUT / "metrics.csv").exists() else E.metrics(DF)


def test_recompute_all_groups():
    for (l, t, m), g in DF.groupby(E.KEYS):
        r = MET[(MET.location == l) & (MET.target == t) & (MET.model == m)].iloc[0]
        e = g.y_pred - g.y_true
        assert np.isclose(e.abs().mean(), r.MAE) and np.isclose(np.sqrt((e**2).mean()), r.RMSE) and r.n == len(g)


def test_persistence_r2_manual():
    g = DF[(DF.location == "JKT") & (DF.target == "pm25") & (DF.model == "M1_persistence")]
    manual = 1 - ((g.y_true - g.y_pred) ** 2).sum() / ((g.y_true - g.y_true.mean()) ** 2).sum()
    r = MET[(MET.location == "JKT") & (MET.target == "pm25") & (MET.model == "M1_persistence")].R2.iloc[0]
    assert np.isclose(manual, r) and np.isclose(manual, r2_score(g.y_true, g.y_pred))


def test_bootstrap_deterministic():
    d = np.random.default_rng(1).normal(size=1000)
    assert E.block_boot(d) == E.block_boot(d)
    assert E.block_boot(d)[1] < d.mean() < E.block_boot(d)[2]


def test_worst_errors_spacing():
    w = E.worst_errors(DF)
    for _, g in w.groupby(["location", "target"]):
        t = g.target_time.sort_values().diff().dropna()
        assert (t >= pd.Timedelta(hours=24)).all() and len(g) == 3
