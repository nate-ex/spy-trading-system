"""The live loop.

Each new completed bar is turned into features by the same function the
backtest uses, passed to the same `Book`, and the resulting orders are sent.
A bar is acted on once, however often the loop polls.

Safety rules that do not depend on market data:
  - From `flat_by` onward the account is flattened by the clock alone, and
    retried every poll until the broker reports no position.
  - If the newest completed bar is older than `max_stale` while a position is
    open, the account is flattened.
  - If an order fails, or the broker and the book disagree about the position,
    trading halts and the account is flattened.
"""

from __future__ import annotations

import time as clock

import pandas as pd

from trading.engines import TouchEngine
from trading.features import MINUTE, day_features
from trading.live import audit, ipc
from trading.live.feeds import completed
from trading.strategy import Book, Order, StrategyConfig


def eastern_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="US/Eastern").tz_localize(None)


class LiveTrader:
    def __init__(self, config: StrategyConfig, engine: TouchEngine, broker, fetch_bars, signal_feed,
                 prior_rv: float, now=eastern_now, symbol: str = "SPY",
                 max_stale: pd.Timedelta = pd.Timedelta(minutes=3)):
        self.config, self.engine, self.broker = config, engine, broker
        self.fetch_bars, self.signal_feed, self.prior_rv = fetch_bars, signal_feed, prior_rv
        self.now, self.symbol, self.max_stale = now, symbol, max_stale
        self.book = Book(config)
        self.signals: dict[pd.Timestamp, float] = {}
        self.last_bar: pd.Timestamp | None = None
        self.state, self.last_error, self.realized = "running", None, 0.0
        self._command_id = (ipc.pending(None) or {}).get("id")  # ignore commands from before startup
        if broker.position(symbol):
            raise RuntimeError(f"account already holds {symbol}; flatten it before starting")

    # ---- one poll ----
    def step(self) -> None:
        """One poll. Never raises: every failure ends in a safe state or a retry."""
        try:
            self._commands()
            now = self.now()
            if self.state in ("halted", "done") or now.strftime("%H:%M") >= self.config.flat_by:
                self._ensure_flat("halted" if self.state == "halted" else "done")
            else:
                self._trade(now)
        except Exception as exc:  # the loop must outlive any single failure
            self.last_error = f"{type(exc).__name__}: {exc}"
            audit.log("error", error=self.last_error)
        self._status()

    def _trade(self, now: pd.Timestamp) -> None:
        try:
            bars = completed(self.fetch_bars(), now)
        except Exception as exc:
            self.last_error = f"bar feed: {exc}"
            bars = pd.DataFrame()
        newest = bars["time"].iloc[-1] if len(bars) else None
        seen = max((t for t in (newest, self.last_bar) if t is not None), default=None)
        if self.book.positions and now - (seen + MINUTE) > self.max_stale:
            self.halt("stale bar data")
            return
        if newest is None or newest == self.last_bar:
            return

        self.signals[newest] = self._read_signal()
        day = day_features(bars.assign(signal=bars["time"].map(self.signals).astype(float)), self.prior_rv)
        day["p_touch"] = self.engine.prob(day, self.config.horizon, self.config.touch_bps)
        fresh = day if self.last_bar is None else day[day["time"] > self.last_bar]
        if self.last_bar is None:
            fresh = fresh.tail(1)  # started mid-session: do not replay the morning
        self.last_bar = newest
        rows = list(fresh.itertuples(index=False))
        for row in rows:
            # After a gap, older bars can still trigger exits but never entries.
            current = row is rows[-1] and now - row.decision_time < MINUTE
            for order in self.book.on_bar(row, allow_entry=current and self.state == "running"):
                try:
                    self._send(order, now, row.close)
                except Exception as exc:
                    # The order may still be working or part-filled. Cancel it and flatten.
                    self.halt(f"order failed: {exc}")
                    return
        self._reconcile()

    def _read_signal(self) -> float:
        try:
            return float(self.signal_feed.read())
        except Exception as exc:
            self.last_error = f"signal feed: {exc}"
            return float("nan")

    def _send(self, order: Order, now: pd.Timestamp, last_price: float) -> None:
        if order.action == "enter":
            shares = int(order.fraction * self.broker.equity() / last_price)
            if shares == 0:
                return
            side = "buy" if order.direction == 1 else "sell"
        else:
            shares, side = order.position.shares, "sell" if order.direction == 1 else "buy"
        filled = self.broker.market_order(self.symbol, shares, side)
        # Fills are stamped to the minute, matching the backtest's next-bar open,
        # so a maximum hold counts the same number of bars in both.
        trade = self.book.fill(order, now.floor("min"), filled, shares)
        if trade:
            self.realized += trade["pnl"]
            audit.log("trade_closed", **trade)

    # ---- safety ----
    def _reconcile(self) -> None:
        held, expected = self.broker.position(self.symbol), sum(p.direction * p.shares for p in self.book.positions)
        if held != expected:
            self.halt(f"broker holds {held:g} shares, book expects {expected}")

    def halt(self, reason: str) -> None:
        audit.log("halt", reason=reason)
        self.last_error = reason
        self.state = "halted"
        self._ensure_flat("halted")

    def _ensure_flat(self, state: str) -> None:
        """Idempotent. The book is cleared only once the broker confirms."""
        self.state = state
        if self.broker.position(self.symbol):
            self.broker.close_all()
        else:
            self.book.positions = []

    def _commands(self) -> None:
        command = ipc.pending(self._command_id)
        if command is None:
            return
        self._command_id = command["id"]
        action = command["action"]
        audit.log("command", action=action)
        if action == "kill":
            self.halt("kill command")
        elif action == "pause" and self.state == "running":
            self.state = "paused"
        elif action == "resume" and self.state == "paused":
            self.state = "running"

    def _status(self) -> None:
        ipc.write_status(state=self.state, strategy=self.config.name, open_positions=len(self.book.positions),
                         exposure=self.book.exposure, realized_return=self.realized, last_bar=self.last_bar,
                         last_error=self.last_error)

    def run(self, poll_seconds: float = 2.0) -> None:
        while True:
            self.step()
            if self.state in ("halted", "done") and not self.book.positions:
                return
            clock.sleep(poll_seconds)
