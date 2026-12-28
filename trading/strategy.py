"""Strategy rules and the position book.

`Book` holds every trading decision. The backtest and the live trader both
drive this same object: `on_bar` returns the orders to send, `fill` records
what was done. Neither caller contains any entry, exit or sizing logic.

Decisions use a completed bar and orders go out as market orders, so the
earliest possible fill is the next bar's open. Stops and targets work the
same way: a touch inside a bar is seen when the bar completes. There is no
assumption of being filled exactly at the stop price.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class StrategyConfig:
    name: str = "example"
    horizon: int = 5              # minutes; which touch probability gates entry
    touch_bps: float = 10.0       # size of move that probability refers to
    min_prob: float = 0.30        # enter only if P(touch) is at least this
    min_abs_z: float = 1.0        # and the signal is at least this unusual today
    direction: str = "signal"     # "signal", "long" or "short"
    start: str = "10:00"
    last_entry: str = "15:30"
    flat_by: str = "15:55"        # every position is closed from this time on
    max_hold_min: int | None = 5
    target_bps: float | None = 20.0
    stop_bps: float | None = 15.0
    size: float = 0.25            # fraction of equity per trade
    max_exposure: float = 1.0     # cap on the sum of open fractions
    cost_bps: float = 1.0         # round trip: spread, slippage and fees

    def __post_init__(self):
        if self.direction not in ("signal", "long", "short"):
            raise ValueError(f"unknown direction {self.direction!r}")
        if not self.start <= self.last_entry < self.flat_by <= "15:59":
            raise ValueError("need start <= last_entry < flat_by <= 15:59")
        if not 0 < self.size <= self.max_exposure:
            raise ValueError("need 0 < size <= max_exposure")
        if self.cost_bps < 0:
            raise ValueError("cost_bps cannot be negative")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> StrategyConfig:
        raw = json.loads(Path(path).read_text())
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        return cls(**raw)


@dataclass
class Position:
    direction: int
    fraction: float
    entry_time: pd.Timestamp
    entry_price: float
    shares: int = 0


@dataclass(frozen=True)
class Order:
    action: str                   # "enter" or "exit"
    direction: int                # direction of the position, not of the order
    fraction: float
    reason: str
    position: Position | None = field(default=None, compare=False)


class Book:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.positions: list[Position] = []

    @property
    def exposure(self) -> float:
        return sum(p.fraction for p in self.positions)

    def on_bar(self, bar, allow_entry: bool = True) -> list[Order]:
        """Orders to send after `bar` completes. Exits come before entries."""
        orders = [Order("exit", p.direction, p.fraction, why, p)
                  for p in self.positions if (why := self._exit_reason(p, bar))]
        leaving = sum(o.fraction for o in orders)
        if allow_entry and (d := self._entry_direction(bar)):
            if self.exposure - leaving + self.config.size <= self.config.max_exposure + 1e-9:
                orders.append(Order("enter", d, self.config.size, "signal"))
        return orders

    def fill(self, order: Order, time: pd.Timestamp, price: float, shares: int = 0) -> dict | None:
        """Record a fill. Returns the closed trade when the order was an exit."""
        if order.action == "enter":
            self.positions.append(Position(order.direction, order.fraction, time, price, shares))
            return None
        p = order.position
        self.positions = [q for q in self.positions if q is not p]
        gross = p.direction * (price / p.entry_price - 1)
        return {"entry_time": p.entry_time, "exit_time": time, "direction": p.direction, "fraction": p.fraction,
                "entry_price": p.entry_price, "exit_price": price, "reason": order.reason, "gross": gross,
                "pnl": p.fraction * (gross - self.config.cost_bps / 1e4)}

    def _entry_direction(self, bar) -> int:
        c, clock = self.config, bar.decision_time.strftime("%H:%M")
        if not c.start <= clock <= c.last_entry:
            return 0
        if not bar.p_touch >= c.min_prob:        # also False when NaN
            return 0
        if not abs(bar.signal_z) >= c.min_abs_z:  # also False when NaN
            return 0
        if c.direction != "signal":
            return 1 if c.direction == "long" else -1
        return int(math.copysign(1, bar.signal_z))

    def _exit_reason(self, p: Position, bar) -> str | None:
        c = self.config
        if bar.decision_time.strftime("%H:%M") >= c.flat_by:
            return "flat_by"
        worst, best = (bar.low, bar.high) if p.direction == 1 else (bar.high, bar.low)
        if c.stop_bps is not None and p.direction * (worst / p.entry_price - 1) * 1e4 <= -c.stop_bps:
            return "stop"
        if c.target_bps is not None and p.direction * (best / p.entry_price - 1) * 1e4 >= c.target_bps:
            return "target"
        if c.max_hold_min is not None and bar.decision_time >= p.entry_time + pd.Timedelta(minutes=c.max_hold_min):
            return "max_hold"
        return None
