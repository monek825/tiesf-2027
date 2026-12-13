import numpy as np, pandas as pd, pytest
from src import config as C, data, features, physics as P, validation, models

H = pd.Timedelta(hours=24)


@pytest.fixture(scope="module")
def raw():
    return data.load_location("JKT")


@pytest.fixture(scope="module")
def built(raw):
    return features.build(raw)


def test_target_alignment(raw, built):
    fr = built[0]
    rng = np.random.default_rng(0)
    for t in fr.index[rng.integers(0, len(fr) - 24, 200)]:
        assert fr.loc[t, "y_pm25"] == raw.loc[t + H, "pm2_5"] or (np.isnan(fr.loc[t, "y_pm25"]) and np.isnan(raw.loc[t + H, "pm2_5"]))
        assert fr.loc[t, "y_wb"] == raw.loc[t + H, "wet_bulb_temperature_2m"]
    assert fr[["y_pm25", "y_wb"]].iloc[-24:].isna().all().all()
    assert fr[["y_pm25", "y_wb"]].iloc[:-24].notna().all().all()


# Also covers the wet-bulb circularity guard (item 8): no feature may use wet_bulb, T or RH at times > origin.
@pytest.mark.parametrize("which", ["common", "physics"])
def test_future_perturbation(raw, built, which):
    fr, common, phys = built
    cols = common if which == "common" else phys
    tau = pd.Timestamp("2025-06-15 12:00")
    r2 = raw.copy().astype(float)
    after = r2.index > tau
    rng = np.random.default_rng(1)
    for c in r2.columns:
        r2.loc[after, c] = r2.loc[after, c] * 3 + rng.normal(0, 5, after.sum())
    fr2 = features.build(r2)[0]
    a, b = fr.loc[fr.index <= tau, cols], fr2.loc[fr2.index <= tau, cols]
    pd.testing.assert_frame_equal(a.astype(float), b.astype(float), check_exact=False, rtol=1e-12, atol=1e-12)
    # sanity: the perturbation does change later features
    assert not np.allclose(fr.loc[fr.index > tau + pd.Timedelta(days=5), cols].fillna(0),
                           fr2.loc[fr2.index > tau + pd.Timedelta(days=5), cols].fillna(0))


def test_embargo_and_folds(built):
    fr = built[0]
    ok = fr["y_pm25"].notna().to_numpy()
    for (name, tr, te), (_, start, end) in zip(validation.fold_masks(fr.index, ok), C.FOLDS):
        tri, tei = fr.index[tr], fr.index[te]
        assert (tri.max() + H) <= tei.min() - pd.Timedelta(hours=48)
        assert (tri.max() + H) <= start - pd.Timedelta(hours=48)
        assert len(tri.intersection(tei)) == 0
        assert tei.min() >= start and tei.max() <= end


def test_persistence(raw, built):
    fr = built[0]
    X = fr.iloc[100:200]
    np.testing.assert_array_equal(models.m1_persistence(X, "pm2_5_lag0"), raw["pm2_5"].iloc[100:200])
    np.testing.assert_array_equal(models.m1_persistence(X, "wet_bulb_temperature_2m_lag0"),
                                  raw["wet_bulb_temperature_2m"].iloc[100:200])


def test_no_target_interpolation(raw):
    pred = pd.read_csv(C.OUT / "predictions.csv", parse_dates=["origin_time", "target_time"]) \
        if (C.OUT / "predictions.csv").exists() else None
    if pred is None:
        pytest.skip("predictions.csv not generated yet (runs after pipeline)")
    col = {"pm25": "pm2_5", "wb": "wet_bulb_temperature_2m"}
    for (loc, t), g in pred.groupby(["location", "target"]):
        r = data.load_location(loc)[col[t]]
        assert (g.target_time - g.origin_time == H).all()
        np.testing.assert_allclose(g.y_true.to_numpy(), r.loc[g.target_time].to_numpy(), rtol=0, atol=1e-9)
        assert g.y_true.notna().all()


def test_physics_units():
    assert abs(P.stull_wet_bulb(20.0, 50.0) - 13.7) < 0.1
    assert abs(P.vpd_tetens(25.0, 100.0)) < 1e-12
    assert abs(P.vpd_tetens(30.0, 50.0) - 2.12) < 0.01
    assert P.scavenging_fraction(np.zeros(30), 6)[10] == 1.0
    rain = P.scavenging_fraction(np.r_[np.zeros(10), np.ones(10) * 2.0], 6)
    assert rain[-1] < rain[8] == 1.0 and P.scavenging_fraction(np.ones(30) * 5, 6)[-1] < rain[-1]
    assert P.ventilation_coefficient(800.0, 2.5) == 2000.0


def test_feature_lists(built):
    fr, common, phys = built
    assert set(common).isdisjoint(phys)
    for lst in (common, phys):
        assert not any(c in lst for c in ("y_pm25", "y_wb"))
        assert not any(c.startswith("y_") for c in lst)
    assert "wet_bulb_temperature_2m" not in common  # only lagged history
    assert all(c in fr.columns for c in common + phys)
