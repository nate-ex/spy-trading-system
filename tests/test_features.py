import numpy as np
import pandas as pd
import pytest

from trading.features import STATE, add_labels, build_dataset, day_features, realized_vol
from trading.synthetic import make_bars

BARS = make_bars(days=2, seed=3)
DAY = BARS.iloc[:390]


def test_features_do_not_change_when_later_bars_arrive():
    full = day_features(DAY, 3e-4)
    for n in (31, 100, 250, 389):
        part = day_features(DAY.iloc[:n], 3e-4)
        pd.testing.assert_frame_equal(part, full.iloc[:n])


def test_decision_time_is_when_the_bar_completes():
    f = day_features(DAY, 3e-4)
    assert f["decision_time"].iloc[0] == pd.Timestamp("2022-01-03 09:31")
    assert f["mtc"].iloc[0] == 389 and f["mtc"].iloc[-1] == 0


def test_signal_z_excludes_the_current_reading():
    f = day_features(DAY, 3e-4)
    past = DAY["signal"].iloc[:100]
    assert f["signal_z"].iloc[100] == pytest.approx((DAY["signal"].iloc[100] - past.mean()) / past.std(ddof=0))


def test_missing_signal_stays_missing():
    d = DAY.copy()
    d.loc[200, "signal"] = np.nan
    f = day_features(d, 3e-4)
    assert np.isnan(f["signal_z"].iloc[200]) and np.isfinite(f["signal_z"].iloc[201])


def test_labels_match_a_direct_calculation():
    lab = add_labels(day_features(DAY, 3e-4))
    i, h, c = 120, 5, DAY["close"].iloc[120]
    assert lab["ret_5"].iloc[i] == pytest.approx(DAY["close"].iloc[i + h] / c - 1)
    later = DAY.iloc[i + 1 : i + h + 1]
    assert lab["exc_5"].iloc[i] == pytest.approx(max(later["high"].max() / c - 1, 1 - later["low"].min() / c))


def test_labels_never_cross_the_close_or_a_gap():
    lab = add_labels(day_features(DAY, 3e-4))
    assert lab["ret_5"].iloc[-5:].isna().all() and lab["exc_5"].iloc[-5:].isna().all()
    gap = add_labels(day_features(DAY.drop(index=range(200, 203)), 3e-4)).set_index("time")
    assert gap.loc[DAY["time"].iloc[198:200], ["ret_5", "exc_5"]].isna().all().all()


def test_prior_vol_comes_from_the_previous_day():
    ds = build_dataset(BARS)
    assert ds["rv_prior"].iloc[:390].isna().all()
    assert ds["rv_prior"].iloc[390] == pytest.approx(realized_vol(DAY))
    assert not ds[STATE].iloc[420:].isna().any().any()
