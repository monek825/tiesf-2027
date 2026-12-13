import numpy as np
import pandas as pd
import pytest
from v2.src import consistency as C


def synth(n=400):
    idx = pd.date_range("2025-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"precipitation": 0.0, "rain": 0.0, "wind_speed_10m": 2 + rng.random(n), "wind_speed_100m": 4.0,
                      "wind_gusts_10m": 5.0, "wind_u10": -1.0, "wind_v10": -1.0, "wind_u100": -2.0, "wind_v100": -2.0,
                      "boundary_layer_height": 500.0, "temperature_925hPa": 20.0, "pm2_5": 30.0}, index=idx)
    return d


def toy_build(raw, h):
    return raw.copy(), list(raw.columns), []


def only_changed(raw, p, cols, win_idx):
    diff = (raw != p) & ~(raw.isna() & p.isna())
    assert set(diff.columns[diff.any()]) <= set(cols)
    assert set(diff.index[diff.any(axis=1)]) <= set(win_idx)


def test_rain_window_only():
    r = synth(); o = [r.index[100], r.index[200]]
    p = C.perturb(r, "A2", o)
    win = [r.index[i] for i in (98, 99, 100, 198, 199, 200)]
    only_changed(r, p, ["precipitation", "rain"], win)
    assert (p.loc[win, "precipitation"] == 5).all()


def test_wind_keeps_direction_and_scales_uv():
    r = synth(); o = [r.index[100]]
    p = C.perturb(r, "B1", o)
    win = list(r.index[95:101])
    only_changed(r, p, C.WIND_COLS, win)
    assert np.allclose(p.loc[win, "wind_u10"], 1.5 * r.loc[win, "wind_u10"])
    assert np.allclose(p.loc[win, "wind_u10"] / p.loc[win, "wind_v10"], 1.0)


def test_blh_and_t():
    r = synth(); o = [r.index[50]]
    win = list(r.index[45:51])
    only_changed(r, C.perturb(r, "C1", o), ["boundary_layer_height"], win)
    p = C.perturb(r, "C2", o, cap="temperature_925hPa")
    only_changed(r, p, ["temperature_925hPa"], win)
    assert (p.loc[win, "temperature_925hPa"] == 21).all()


def test_rebuild_equals_base_and_changed_features():
    r = synth()
    b, _, _ = toy_build(r, 12)
    pd.testing.assert_frame_equal(b, toy_build(r.copy(), 12)[0])
    p = C.perturb(r, "A2", [r.index[100]])
    ch = C.changed_features(b, toy_build(p, 12)[0], [r.index[100]])
    assert set(ch) == {"precipitation", "rain"} and ch["precipitation"] == {1}


def test_wilson_known():
    lo, hi = C.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = C.wilson(0, 20)
    assert lo == 0 and hi == pytest.approx(0.1611, abs=1e-3)


def test_by_construction_toy():
    mono = {"vc": -1, "adv": 1, "washout6": 1}
    assert C.by_construction({"vc": {1}}, -1, mono)            # VC up -> yhat down: consistent with "not rise"
    assert not C.by_construction({"vc": {-1}}, -1, mono)       # VC down -> yhat up: violates
    assert not C.by_construction({"vc": {1}, "rain_now": {1}}, -1, mono)   # unconstrained feature changed
    assert C.by_construction({"washout6": {-1}}, -1, mono)
    assert not C.by_construction({}, -1, mono)
