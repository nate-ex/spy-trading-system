"""Live inputs: completed one-minute bars, and an optional external signal."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol

import pandas as pd

from trading.features import CLOSE_MIN, MINUTE, OPEN_MIN

COLS = ["time", "open", "high", "low", "close"]


class SignalFeed(Protocol):
    def read(self) -> float:
        """Current signal value. Return NaN, never 0, when it is unavailable."""


class CsvSignal:
    """Reads the last row of a `time,value` CSV that another process appends to.

    Returns NaN if the file is missing, malformed, or older than `max_age`.
    Times are US/Eastern without an offset.
    """

    def __init__(self, path: Path, now, max_age: pd.Timedelta = pd.Timedelta(minutes=2)):
        self.path, self.now, self.max_age = Path(path), now, max_age

    def read(self) -> float:
        try:
            with open(self.path, newline="") as f:
                last = list(csv.DictReader(f))[-1]
            age = self.now() - pd.Timestamp(last["time"])
            return float(last["value"]) if pd.Timedelta(0) <= age <= self.max_age else float("nan")
        except (OSError, IndexError, KeyError, ValueError, TypeError):
            return float("nan")


class AlpacaBars:
    """Regular-session one-minute bars from Alpaca's free IEX feed.

    IEX is one exchange, so highs, lows and volume differ from the
    consolidated tape.
    """

    def __init__(self, key: str, secret: str, symbol: str = "SPY"):
        from alpaca.data.historical.stock import StockHistoricalDataClient
        self.symbol, self._client = symbol, StockHistoricalDataClient(key, secret)

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        def utc(t):
            return pd.Timestamp(t).tz_localize("US/Eastern").tz_convert("UTC").to_pydatetime()

        bars = self._client.get_stock_bars(StockBarsRequest(
            symbol_or_symbols=self.symbol, timeframe=TimeFrame.Minute, feed=DataFeed.IEX,
            start=utc(start), end=utc(end))).data.get(self.symbol, [])
        return regular_session([{"time": b.timestamp, **{k: getattr(b, k) for k in COLS[1:]}} for b in bars])


def regular_session(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows)[COLS]
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("US/Eastern").dt.tz_localize(None)
    m = df["time"].dt.hour * 60 + df["time"].dt.minute
    return df[(m >= OPEN_MIN) & (m < CLOSE_MIN)].sort_values("time").reset_index(drop=True)


def completed(bars: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Drop the bar that is still forming."""
    return bars[bars["time"] + MINUTE <= now].reset_index(drop=True)
