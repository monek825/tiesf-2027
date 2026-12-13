import numpy as np
import pandas as pd
import pytest
from v2.src import xconfig as X, xdata, xfeatures, xmodels as M, xtrain


@pytest.fixture(scope="module")
def raw():
    r = xdata.load_raw("JKT").iloc[:6000].copy()
    rng = np.random.default_rng(0)
    for k in "NESW":      # make sure every optional path is exercised
        r[f"ring_{k}_pm2_5"] = rng.uniform(5, 60, len(r))
    for c in ("temperature_925hPa", "temperature_1000hPa", "temperature_850hPa"):
        r[c] = 20 + rng.normal(size=len(r))
    return r


@pytest.mark.parametrize("h", [12, 24])
def test_target_alignment(raw, h):
    f, _, _ = xfeatures.build(raw, h)
    t = f.index[100]
    assert f.loc[t, "y"] == raw["pm2_5"].loc[t + pd.Timedelta(hours=h)]
    assert f.loc[t, "pm_now"] == raw["pm2_5"].loc[t]
    assert f["y"].iloc[-h:].isna().all()


@pytest.mark.parametrize("h", [12, 24])
def test_no_future_leak(raw, h):
    tau = raw.index[3000]
    r2 = raw.copy()
    num = r2.select_dtypes("number").columns
    r2.loc[r2.index > tau, num] = r2.loc[r2.index > tau, num] * 3 + 7
    f1, conv, phys = xfeatures.build(raw, h)
    f2, _, _ = xfeatures.build(r2, h)
    assert "adv" in phys and "lapse_dt" in phys
    pd.testing.assert_frame_equal(f1.loc[:tau, conv + phys], f2.loc[:tau, conv + phys])


def test_calendar_uses_target_time(raw):
    f, _, _ = xfeatures.build(raw, 12)
    t = f.index[500]
    assert np.isclose(f.loc[t, "hour_sin"], np.sin(2 * np.pi * ((t.hour + 12) % 24) / 24))


def test_embargo_and_thresholds(raw):
    idx = pd.date_range("2023-12-12", "2026-12-12 23:00", freq="h")
    rng = np.random.default_rng(1)
    y = pd.Series(rng.gamma(3, 10, len(idx)), index=idx)
    pm = pd.Series(rng.gamma(3, 10, len(idx)), index=idx)
    for h in (12, 24):
        for _, s, e in X.FOLDS:
            tr, te = xtrain.fold_masks(idx, h, s, e, y, pm)
            assert (idx[tr] + pd.Timedelta(hours=h)).max() <= s - pd.Timedelta(hours=48)
            assert idx[te].min() >= s and not (tr & te).any()
            thr = xtrain.thresholds(y[tr], pm[tr])
            y2 = y.copy(); y2[~tr] = 1e6                     # test/other rows must not influence thresholds
            assert thr == xtrain.thresholds(y2[tr], pm[tr])
            lt = idx[tr] + pd.Timedelta(hours=h)
            a, b = M.inner_split(lt)
            assert (lt[b].min() - lt[a].max()) >= pd.Timedelta(hours=48) and not (a & b).any()
            assert (lt[b].max() - lt[b].min()) <= pd.Timedelta(days=90)


def test_monotone_vector():
    cols = ["pm2_5_lag0", "foo", "vc", "adv", "washout6", "rain_now", "inversion"]
    v = M.monotone_vector(cols)
    assert len(v) == len(cols) and list(v) == [1, 0, -1, 1, 1, 0, 1]
    assert all(M.MONOTONE[c] == s for c, s in zip(cols, v) if c in M.MONOTONE)


def test_xc_monotone_toy():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"washout6": rng.uniform(0, 1, n), "vc": rng.uniform(0, 1, n), "z": rng.normal(size=n)})
    y = -3 * df.washout6 + 3 * df.vc + 0.3 * rng.normal(size=n)        # data contradict both signs
    lt = pd.date_range("2024-01-01", periods=n, freq="h")
    a, b = M.inner_split(lt)
    fit = M.fit("XC", df, y, np.ones(n), b, inner_train_mask=a)
    g = pd.DataFrame({"washout6": np.linspace(0, 1, 50), "vc": 0.5, "z": 0.0})
    assert (np.diff(M.predict(fit, g)) >= -1e-9).all()
    g = pd.DataFrame({"washout6": 0.5, "vc": np.linspace(0, 1, 50), "z": 0.0})
    assert (np.diff(M.predict(fit, g)) <= 1e-9).all()


def test_smoke_train_identical_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "FOLDS", X.FOLDS[:1])
    monkeypatch.setitem(X.RF_PARAMS, "n_estimators", 5)
    monkeypatch.setattr(X, "XGB_MAX_TREES", 20)
    xtrain.main(["JKT"], [12], models_dir=tmp_path / "models")
    p = pd.read_csv(tmp_path / "predictions.csv", parse_dates=["origin_time"])
    ref = p[p.model == "P"].origin_time.to_numpy()
    for _, g in p.groupby(["model", "objective"]):
        assert np.array_equal(g.origin_time.to_numpy(), ref)
    assert set(p.model) == {"P", "MLR", "RF", "XA", "XB", "XC"} and set(p.objective) == {"none", "std", "wext"}
    assert (tmp_path / "models" / "JKT_h12_features.json").exists()
    assert (tmp_path / "models" / "JKT_h12_F1_XC_wext.json").exists()
