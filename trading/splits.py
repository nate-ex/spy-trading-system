"""Expanding-window walk-forward split that trains only on the past.

A training row is dropped if its label is not fully known when the test block
starts (purging; Lopez de Prado, 2018, chapter 7).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _check(times: pd.Series, label_end: pd.Series, n_splits: int) -> tuple[np.ndarray, np.ndarray]:
    t = pd.to_datetime(pd.Series(times)).to_numpy()
    e = pd.to_datetime(pd.Series(label_end)).to_numpy()
    if len(t) != len(e):
        raise ValueError("times and label_end must have the same length")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(t) < n_splits:
        raise ValueError("fewer rows than splits")
    if (t[1:] < t[:-1]).any():
        raise ValueError("times must be sorted ascending")
    if (e < t).any():
        raise ValueError("label_end must not precede its own timestamp")
    return t, e


def _day_blocks(t: np.ndarray, n_splits: int) -> list[tuple[int, int]]:
    """Contiguous, near-equal blocks that never cut a trading day in half."""
    days = t.astype("datetime64[D]")
    starts = np.r_[0, np.nonzero(days[1:] != days[:-1])[0] + 1]
    if len(starts) < n_splits:
        raise ValueError("fewer days than splits")
    first = [int(chunk[0]) for chunk in np.array_split(starts, n_splits)]
    return list(zip(first, [*first[1:], len(t)], strict=True))


@dataclass(frozen=True)
class WalkForwardSplit:
    """Expanding-window walk-forward.

    The sample is cut into `n_splits` blocks of whole days. Block 0 is only
    ever used for training; each later block is tested once, after training
    on everything before it. A training row is kept only if its label is
    fully known by the time the test block starts.
    """

    n_splits: int = 6

    def split(self, times: pd.Series, label_end: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        t, e = _check(times, label_end, self.n_splits)
        for start, stop in _day_blocks(t, self.n_splits)[1:]:
            train = np.nonzero(e[:start] <= t[start])[0]
            if len(train):
                yield train, np.arange(start, stop)
