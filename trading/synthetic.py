"""Synthetic one-minute SPY-like sessions. Not fitted to real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter


def make_bars(days: int = 250, edge_bps: float = 0.0, seed: int = 0, minutes: int = 390,
              start: str = "2022-01-03") -> pd.DataFrame:
    """OHLC bars plus a `signal` column.

    Volatility clusters across days and is U-shaped within them; shocks are
    Student-t. `edge_bps` is the expected return over the NEXT minute per unit
    of signal. At zero, the signal is pure noise.
    """
    rng = np.random.default_rng(seed)
    steps = 6  # price moves per minute, used to build highs and lows
    x = np.linspace(-1, 1, minutes)
    shape = 0.7 + 0.9 * x**2
    log_vol = lfilter([1], [1, -0.95], rng.standard_normal(days) * 0.35 * np.sqrt(1 - 0.95**2))
    vol = 3e-4 * np.exp(log_vol)[:, None] * shape[None, :]

    shocks = rng.standard_normal((days, minutes)) * np.sqrt(1 - 0.97**2)
    shocks[:, 0] = rng.standard_normal(days)
    signal = lfilter([1], [1, -0.97], shocks, axis=1)

    drift = np.zeros((days, minutes))
    drift[:, 1:] = edge_bps * 1e-4 * signal[:, :-1]
    noise = rng.standard_t(5, (days, minutes, steps)) / np.sqrt(5 / 3)
    r = drift[..., None] / steps + vol[..., None] * noise / np.sqrt(steps)
    path = 500 * np.exp(np.cumsum(r.reshape(days, -1), axis=1)).reshape(days, minutes, steps)

    close = path[..., -1]
    open_ = np.c_[np.full(days, 500.0), close[:, :-1]]
    dates = pd.bdate_range(start, periods=days)
    t0 = (dates + pd.Timedelta(hours=9, minutes=30)).to_numpy()[:, None]
    times = t0 + np.arange(minutes)[None, :] * np.timedelta64(1, "m")
    return pd.DataFrame({
        "time": times.ravel(), "open": open_.ravel(),
        "high": np.maximum(path.max(-1), open_).ravel(), "low": np.minimum(path.min(-1), open_).ravel(),
        "close": close.ravel(), "signal": signal.ravel(),
    })
