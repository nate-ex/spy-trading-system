from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trading import backtest as bt
from trading.features import build_dataset
from trading.strategy import StrategyConfig
from trading.synthetic import make_bars

CFG = StrategyConfig(size=1.0, cost_bps=0.0, max_hold_min=None, target_bps=None, stop_bps=None)


def bars(rows, day="2024-01-02", start="10:00"):
    """rows: (open, high, low, close, signal_z)"""
    t0 = pd.Timestamp(f"{day} {start}")
    return pd.DataFrame([{"time": t0 + pd.Timedelta(minutes=i), "decision_time": t0 + pd.Timedelta(minutes=i + 1),
                          "open": o, "high": h, "low": lo, "close": c, "signal_z": z, "p_touch": 0.9}
                         for i, (o, h, lo, c, z) in enumerate(rows)])


def flat(p, z=0.0):
    return (p, p, p, p, z)


def test_entry_fills_at_the_next_bars_open():
    r = bt.run(bars([(100, 105, 95, 104, 2.0), flat(103), flat(103)]), CFG)
    t = r.trades.iloc[0]
    assert t["entry_price"] == 103 and t["entry_time"] == pd.Timestamp("2024-01-02 10:01")


def test_a_signal_on_the_last_bar_cannot_trade():
    assert bt.run(bars([flat(100), flat(100, 2.0)]), CFG).trades.empty


def test_stop_is_filled_at_the_next_open_not_at_the_stop_price():
    r = bt.run(bars([flat(100, 2.0), flat(100), (100, 100, 99, 99.9, 0.0), flat(98.5), flat(98.5)]),
               replace(CFG, stop_bps=50))
    t = r.trades.iloc[0]
    assert t["reason"] == "stop" and t["exit_price"] == 98.5


def test_stop_takes_priority_over_target():
    r = bt.run(bars([flat(100, 2.0), flat(100), (100, 102, 98, 100, 0.0), flat(100)]),
               replace(CFG, stop_bps=50, target_bps=50))
    assert r.trades.iloc[0]["reason"] == "stop"


def test_short_side_profits_when_price_falls():
    r = bt.run(bars([flat(100, -2.0), flat(100), flat(99)]), CFG)
    assert r.trades.iloc[0]["direction"] == -1 and r.trades.iloc[0]["pnl"] == pytest.approx(0.01)


def test_max_hold_counts_minutes_from_the_fill():
    r = bt.run(bars([flat(100, 2.0)] + [flat(100)] * 8), replace(CFG, max_hold_min=5))
    t = r.trades.iloc[0]
    assert t["exit_time"] - t["entry_time"] == pd.Timedelta(minutes=5)


def test_everything_is_flat_by_the_deadline():
    d = bars([flat(100, 2.0)] * 30, start="15:25")
    t = bt.run(d, replace(CFG, size=0.25)).trades
    assert len(t) == 4 and (t["exit_time"] == pd.Timestamp("2024-01-02 15:55")).all()


def test_exposure_cap_and_nan_inputs_block_entries():
    d = bars([flat(100, 2.0)] * 10)
    assert len(bt.run(d, replace(CFG, size=0.4)).trades) == 2
    assert bt.run(d.assign(signal_z=np.nan), CFG).trades.empty
    assert bt.run(d.assign(p_touch=np.nan), CFG).trades.empty


def test_cost_is_charged_once_per_round_trip_on_position_size():
    d = bars([flat(100, 2.0), flat(100), flat(100)])
    assert bt.run(d, replace(CFG, size=0.5, cost_bps=2)).trades.iloc[0]["pnl"] == pytest.approx(-0.5 * 2e-4)


def test_idle_days_count_in_sharpe():
    d = pd.concat([bars([flat(100, 2.0), flat(100), flat(101)]),
                   bars([flat(100)] * 3, day="2024-01-03"), bars([flat(100)] * 3, day="2024-01-04")])
    r = bt.run(d, CFG)
    assert list(r.daily) == [pytest.approx(0.01), 0.0, 0.0]
    x = np.array([0.01, 0, 0])
    assert bt.metrics(r)["sharpe"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))


def test_drawdown_includes_a_losing_first_day():
    r = bt.run(bars([flat(100, 2.0), flat(100), flat(99)]), CFG)
    assert bt.metrics(r)["max_drawdown"] == pytest.approx(-0.01)


def test_breakeven_cost_really_breaks_even():
    s = build_dataset(make_bars(days=10, edge_bps=1.0, seed=5)).assign(p_touch=0.9)
    cfg = StrategyConfig(cost_bps=0)
    be = bt.metrics(bt.run(s, cfg))["breakeven_bps"]
    assert be > 0
    assert bt.metrics(bt.run(s, replace(cfg, cost_bps=be)))["total_return"] == pytest.approx(0, abs=1e-12)


def test_sweep_correction_is_never_more_generous(data, engine):
    s = data.assign(p_touch=engine.prob(data, 5, 10))
    table, test = bt.sweep(s, StrategyConfig(), {"min_abs_z": [0.5, 1.5], "max_hold_min": [5, 15]}, n_perm=99)
    assert len(table) == test["n_variants"] == 4 and test["p_corrected"] >= test["p_uncorrected"]


@pytest.mark.parametrize("bad", [{"direction": "up"}, {"size": 2.0}, {"flat_by": "16:00"}, {"cost_bps": -1}])
def test_bad_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        StrategyConfig(**bad)


def test_config_file_round_trip_and_unknown_fields(tmp_path):
    p = tmp_path / "c.json"
    StrategyConfig(name="x").save(p)
    assert StrategyConfig.load(p) == StrategyConfig(name="x")
    p.write_text('{"cost": 1}')
    with pytest.raises(ValueError, match="unknown"):
        StrategyConfig.load(p)


def test_repricing_matches_a_fresh_run():
    s = build_dataset(make_bars(days=5, seed=6)).assign(p_touch=0.9)
    a, b = bt.reprice(bt.run(s, StrategyConfig(cost_bps=0)), 1.5), bt.run(s, StrategyConfig(cost_bps=1.5))
    pd.testing.assert_frame_equal(a.trades, b.trades)
    pd.testing.assert_series_equal(a.daily, b.daily)
