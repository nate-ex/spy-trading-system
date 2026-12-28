"""Per-minute features and labels, from bars alone.

Bar convention: `time` is the START of the minute. A bar is usable only once
it is complete, one minute later. That moment, `decision_time`, is when every
feature in the row is known and when a decision may be made.

Backtest and live both call `day_features`, so there is one definition of
each input. tests/test_features.py checks that no value changes when later
bars are added.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OPEN_MIN, CLOSE_MIN = 9 * 60 + 30, 16 * 60
HORIZONS = (5, 10, 15, 30)
STATE = ["mtc", "mtc_sqrt", "mtc_sq", "rv_day", "rv_30", "rv_prior"]
MINUTE = pd.Timedelta(minutes=1)


def day_features(bars: pd.DataFrame, prior_rv: float) -> pd.DataFrame:
    """Features for one day's completed bars (time, open, high, low, close, signal).

    `signal` is any external directional input, NaN when unavailable.
    `prior_rv` is the previous session's per-minute realized volatility.
    """
    out = bars.sort_values("time").reset_index(drop=True).copy()
    if out["time"].dt.normalize().nunique() > 1:
        raise ValueError("day_features expects bars from a single day")
    if out["time"].duplicated().any():
        raise ValueError("duplicate bar times")
    out["decision_time"] = out["time"] + MINUTE
    end_min = out["decision_time"].dt.hour * 60 + out["decision_time"].dt.minute
    out["mtc"] = (CLOSE_MIN - end_min).astype(float)
    out["mtc_sqrt"] = np.sqrt(out["mtc"].clip(lower=0))
    out["mtc_sq"] = out["mtc"] ** 2

    sq = np.log(out["close"]).diff() ** 2
    out["rv_day"] = np.sqrt(sq.expanding(30).mean())
    out["rv_30"] = np.sqrt(sq.rolling(30).mean())
    out["rv_prior"] = prior_rv

    # Compare each reading with earlier readings from the same day only.
    past = out["signal"].shift(1).expanding(30)
    sd = past.std(ddof=0)
    out["signal_z"] = (out["signal"] - past.mean()) / sd.where(sd > 0)
    return out


def realized_vol(bars: pd.DataFrame) -> float:
    return float(np.sqrt((np.log(bars["close"]).diff() ** 2).mean()))


def add_labels(day: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Forward labels from each bar's close. Never used as features.

    ret_h:  return over the next h minutes.
    exc_h:  largest absolute move reached at any point in those h minutes.
    Labels that would need prices after the last bar, or that cross a gap in
    the data, are NaN.
    """
    out = day.copy()
    c, hi, lo = (out[k].to_numpy(float) for k in ("close", "high", "low"))
    t = out["time"]
    for h in horizons:
        whole = (t.shift(-h) - t) == h * MINUTE
        out[f"ret_{h}"] = (out["close"].shift(-h) / c - 1).where(whole)
        top = pd.Series(hi[::-1]).rolling(h).max().to_numpy()[::-1]
        bottom = pd.Series(lo[::-1]).rolling(h).min().to_numpy()[::-1]
        top, bottom = np.r_[top[1:], np.nan], np.r_[bottom[1:], np.nan]
        out[f"exc_{h}"] = pd.Series(np.maximum(top / c - 1, 1 - bottom / c), index=out.index).where(whole)
    return out


def build_dataset(bars: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Features and labels for many days. The first day has no prior volatility."""
    frames, prior = [], float("nan")
    for _, day in bars.groupby(bars["time"].dt.normalize(), sort=True):
        frames.append(add_labels(day_features(day, prior), horizons))
        prior = realized_vol(day)
    return pd.concat(frames, ignore_index=True)
