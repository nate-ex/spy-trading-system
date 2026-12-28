import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from trading import skewt
from trading.engines import DensityEngine, TouchEngine
from trading.features import STATE
from trading.splits import WalkForwardSplit


@pytest.mark.parametrize("eta,lam", [(6, 0.0), (5, -0.3), (9, 0.5)])
def test_skewt_is_a_standardized_density(eta, lam):
    def moment(k):
        return quad(lambda z: z**k * np.exp(skewt.logpdf(z, eta, lam)), -80, 80, limit=300)[0]
    assert moment(0) == pytest.approx(1, abs=1e-4)
    assert moment(1) == pytest.approx(0, abs=1e-3)
    assert moment(2) == pytest.approx(1, abs=1e-2)
    area = quad(lambda z: np.exp(skewt.logpdf(z, eta, lam)), -80, 0.7, limit=300)[0]
    assert skewt.cdf(0.7, eta, lam) == pytest.approx(area, abs=1e-4)


def test_skewt_fit_recovers_known_parameters():
    grid = np.linspace(-30, 30, 60001)
    z = np.interp(np.random.default_rng(0).uniform(size=40000), skewt.cdf(grid, 7.0, 0.4), grid)
    fit = skewt.fit(z)
    assert fit["lam"] == pytest.approx(0.4, abs=0.05) and fit["eta"] == pytest.approx(7, abs=1.5)


def test_walk_forward_trains_only_on_known_labels():
    t = pd.Series(pd.date_range("2024-01-01 10:00", periods=2000, freq="1h"))
    end = t + pd.Timedelta(hours=30)
    folds = list(WalkForwardSplit(6).split(t, end))
    assert len(folds) == 5 and folds[-1][1][-1] == len(t) - 1
    for tr, te in folds:
        assert tr.max() < te.min() and (end.iloc[tr] <= t.iloc[te[0]]).all()


def test_touch_probability_behaves_like_a_probability(data, engine):
    d = data.dropna(subset=STATE)
    small, large = engine.prob(d, 5, 5), engine.prob(d, 5, 20)
    ok = np.isfinite(small)
    assert ((small[ok] >= 0) & (small[ok] <= 1)).all() and (small[ok] >= large[ok]).all()


def test_no_probability_for_a_horizon_past_the_close(data, engine):
    p = engine.prob(data, 5, 10)
    assert np.isnan(p[data["mtc"] < 5]).all() and np.isfinite(p[(data["mtc"] == 5) & data["rv_prior"].notna()]).all()


def test_missing_state_gives_no_probability(data, engine):
    row = data.iloc[[20]]  # before 30 bars of volatility exist
    assert np.isnan(engine.prob(row, 5, 10)).all()


def test_save_and_load_round_trip(tmp_path, data, engine):
    engine.save(tmp_path / "m.json")
    np.testing.assert_allclose(TouchEngine.load(tmp_path / "m.json").prob(data, 5, 10), engine.prob(data, 5, 10))


def test_state_beats_a_constant_model_out_of_sample(data):
    for eng in (DensityEngine(), TouchEngine()):
        cal = eng.fit(data, horizons=(5,)).calibration(data).iloc[0]
        assert cal["ks"] < cal["ks_constant"]
        assert cal["pred_10bps"] == pytest.approx(cal["actual_10bps"], abs=0.05)
