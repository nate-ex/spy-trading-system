"""The live loop, driven by a fake clock, broker and feeds."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading import backtest as bt
from trading.features import MINUTE
from trading.live import ipc
from trading.live.broker import AlpacaBroker, OrderNotFilled
from trading.live.feeds import CsvSignal, regular_session
from trading.live.trader import LiveTrader
from trading.strategy import StrategyConfig

CFG = StrategyConfig(cost_bps=1.0)


class World:
    """One synthetic day replayed minute by minute. Fills at the forming bar's open."""

    def __init__(self, day: pd.DataFrame):
        self.day, self.t = day.reset_index(drop=True), day["time"].iloc[0]
        self.held, self.orders, self.close_all_calls = 0, [], 0
        self.bars_down = self.signal_down = self.orders_down = self.close_all_down = False

    def now(self):
        return self.t

    def fetch(self):
        if self.bars_down:
            raise ConnectionError("bars down")
        return self.day.loc[self.day["time"] <= self.t, ["time", "open", "high", "low", "close"]]

    def read(self):
        if self.signal_down:
            raise ConnectionError("signal down")
        return float(self.day.loc[self.day["time"] == self.t.floor("min") - MINUTE, "signal"].iloc[0])

    # broker
    def equity(self):
        return 1_000_000.0

    def position(self, symbol):
        return self.held

    def market_order(self, symbol, shares, side):
        if self.orders_down:
            raise OrderNotFilled("rejected")
        self.held += shares if side == "buy" else -shares
        price = float(self.day.loc[self.day["time"] == self.t.floor("min"), "open"].iloc[0])
        self.orders.append((self.t, side, shares, price))
        return price

    def close_all(self):
        self.close_all_calls += 1
        if self.close_all_down:
            raise ConnectionError("broker down")
        self.held = 0


@pytest.fixture
def day(data):
    """An active day from after the engine's training window."""
    return data[data["time"].dt.normalize() == "2022-03-17"].reset_index(drop=True)


def start(day, engine, cfg=CFG):
    w = World(day)
    w.t = day["time"].iloc[0] + pd.Timedelta(seconds=2)
    return w, LiveTrader(cfg, engine, w, w.fetch, w, prior_rv=float(day["rv_prior"].iloc[0]), now=w.now)


def play(w, trader, until, every=20):
    end = w.t.normalize() + pd.Timedelta(until)
    while w.t < end:
        trader.step()
        w.t += pd.Timedelta(seconds=every)


def run_to_open_position(w, trader):
    while not trader.book.positions:
        trader.step()
        w.t += pd.Timedelta(seconds=20)
        assert w.t.hour < 15, "never entered"


@pytest.mark.parametrize("every", [13, 59])
def test_live_replay_makes_exactly_the_backtest_trades(day, engine, every, monkeypatch):
    closed = []
    monkeypatch.setattr("trading.live.trader.audit.log", lambda e, **k: closed.append(k) if e == "trade_closed" else None)
    w, trader = start(day, engine)
    play(w, trader, "15:59:00", every)
    expected = bt.run(day.assign(p_touch=engine.prob(day, CFG.horizon, CFG.touch_bps)), CFG).trades
    assert len(expected) > 20
    pd.testing.assert_frame_equal(pd.DataFrame(closed)[bt.TRADE_COLS], expected, check_dtype=False)
    assert trader.state == "done" and w.held == 0


def test_a_bar_is_acted_on_once_however_often_it_is_polled(day, engine):
    w, trader = start(day, engine)
    run_to_open_position(w, trader)
    n = len(w.orders)
    w.t = w.t.floor("min") + pd.Timedelta(seconds=5)
    for _ in range(50):
        trader.step()
    assert len(w.orders) == n


def test_deadline_flattens_even_with_the_price_feed_down(day, engine):
    w, trader = start(day, engine, StrategyConfig(max_hold_min=None, stop_bps=None, target_bps=None))
    trader.max_stale = pd.Timedelta(days=1)  # isolate the clock-based rule
    run_to_open_position(w, trader)
    w.bars_down = True
    w.t = w.t.normalize() + pd.Timedelta("15:55:01")
    trader.step()
    assert w.held == 0 and w.close_all_calls == 1


def test_deadline_flatten_retries_until_the_broker_confirms(day, engine):
    w, trader = start(day, engine)
    run_to_open_position(w, trader)
    w.close_all_down = True
    w.t = w.t.normalize() + pd.Timedelta("15:55:01")
    for _ in range(3):
        trader.step()
    assert w.held != 0 and trader.book.positions and w.close_all_calls == 3
    w.close_all_down = False
    trader.step()
    trader.step()
    assert w.held == 0 and not trader.book.positions


def test_stale_prices_flatten_an_open_position(day, engine):
    w, trader = start(day, engine)
    run_to_open_position(w, trader)
    w.bars_down = True
    play(w, trader, str((w.t + pd.Timedelta(minutes=6)).time()))
    assert trader.state == "halted" and w.held == 0


def test_signal_outage_means_no_new_entries(day, engine):
    w, trader = start(day, engine)
    play(w, trader, "11:00:00")
    w.signal_down = True
    n = sum(o[0] >= w.t for o in w.orders)
    before = trader.book.positions[:]
    play(w, trader, "11:30:00")
    entered = [p for p in trader.book.positions if p not in before]
    assert n == 0 and not entered and w.held == 0 and trader.state == "running"
    assert np.isnan(trader.signals[max(trader.signals)])


def test_failed_order_halts_and_flattens(day, engine):
    w, trader = start(day, engine)
    run_to_open_position(w, trader)
    w.orders_down = True
    play(w, trader, "15:00:00")
    assert trader.state == "halted" and w.held == 0


def test_position_mismatch_halts(day, engine):
    w, trader = start(day, engine)
    run_to_open_position(w, trader)
    w.held += 7
    play(w, trader, str((w.t + pd.Timedelta(minutes=2)).time()))
    assert trader.state == "halted" and w.held == 0


def test_kill_and_pause_commands(day, engine):
    w, trader = start(day, engine)
    run_to_open_position(w, trader)
    ipc.send("pause")
    play(w, trader, str((w.t + pd.Timedelta(minutes=10)).time()))
    assert trader.state == "paused" and w.held == 0  # exits still ran, no new entries
    ipc.send("resume")
    trader.step()
    assert trader.state == "running"
    ipc.send("kill")
    trader.step()
    n = len(w.orders)
    play(w, trader, "15:00:00")
    assert trader.state == "halted" and len(w.orders) == n


def test_refuses_to_start_on_top_of_an_existing_position(day, engine):
    w = World(day)
    w.held = 10
    with pytest.raises(RuntimeError, match="already holds"):
        LiveTrader(CFG, engine, w, w.fetch, w, prior_rv=3e-4, now=w.now)


def test_starting_mid_session_does_not_replay_the_morning(day, engine):
    w, trader = start(day, engine)
    w.t = w.t.normalize() + pd.Timedelta("12:00:02")
    trader.step()
    assert not w.orders


# ---- broker and feeds ----
class FakeClient:
    def __init__(self, statuses):
        self.statuses, self.sent = list(statuses), []

    def _order(self):
        return SimpleNamespace(id="1", status=self.statuses.pop(0), filled_avg_price="500.25")

    def submit_order(self, req):
        self.sent.append(req)
        return self._order()

    def get_order_by_id(self, _):
        return self._order()


def test_broker_waits_for_the_fill_and_returns_its_price(monkeypatch):
    monkeypatch.setattr("trading.live.broker.time.sleep", lambda s: None)
    c = FakeClient(["new", "partially_filled", "filled"])
    assert AlpacaBroker("k", "s", paper=True, client=c).market_order("SPY", 3, "buy") == 500.25
    assert float(c.sent[0].qty) == 3 and c.sent[0].side.value == "buy"


def test_broker_raises_on_a_rejected_order():
    with pytest.raises(OrderNotFilled):
        AlpacaBroker("k", "s", paper=True, client=FakeClient(["rejected"])).market_order("SPY", 3, "sell")


def test_csv_signal_is_nan_when_missing_stale_or_malformed(tmp_path):
    p, now = tmp_path / "s.csv", pd.Timestamp("2024-01-02 11:00")
    feed = CsvSignal(p, lambda: now)
    assert np.isnan(feed.read())
    p.write_text("time,value\n2024-01-02 10:59:30,1.5\n")
    assert feed.read() == 1.5
    for bad in ("2024-01-02 10:50,1.5", "2024-01-02 11:05,1.5", "junk,1.5", "2024-01-02 10:59:30,", "2024-01-02 10:59:30"):
        p.write_text(f"time,value\n{bad}\n")
        assert np.isnan(feed.read()), bad


def test_regular_session_converts_from_utc_and_drops_extended_hours():
    rows = [{"time": pd.Timestamp(t, tz="UTC"), "open": 1, "high": 1, "low": 1, "close": 1}
            for t in ("2024-07-01 13:29", "2024-07-01 13:30", "2024-07-01 19:59", "2024-07-01 20:00")]
    assert [str(t.time()) for t in regular_session(rows)["time"]] == ["09:30:00", "15:59:00"]
