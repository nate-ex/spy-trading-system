# SPY intraday trading system

Probability models for how far SPY moves in the next few minutes, a
bar-by-bar backtester, and an Alpaca execution loop. The backtest and the
live loop make decisions with the same object, and a test replays a full day
through both and checks that every trade matches.

**No trading edge is claimed.** All results below use synthetic data, so the
right answer is known. The system needs a directional signal from outside; it
does not include one.

## What it shows

![Calibration, and Sharpe against cost across 200 histories](results/demo.png)

200 separate 100-day histories, traded with models fitted on different data:

| | Signal with no edge | Signal with a small planted edge |
|---|---|---|
| Mean Sharpe at zero cost | 0.07 (standard error 0.12) | 2.83 |
| 5th to 95th percentile | -2.70 to 2.71 | -0.27 to 5.55 |
| Histories with Sharpe above 1 | **30%** | 86% |
| Mean Sharpe at 1 bp per round trip | -4.78 | **-2.20** |

- The backtester finds nothing when nothing is there. That is a check for
  look-ahead bias.
- A 100-day backtest is weak evidence. Almost a third of the histories with no
  edge still showed a Sharpe above 1.
- The planted edge is real, but breaks even near 0.57 bps per round trip. At
  1 bp it loses money.

In walk-forward testing on synthetic prices, the touch model puts the chance
of a 10 bp move within 5 minutes at 11.6% on average, against 11.7% observed.
Its distance from perfect calibration (Kolmogorov-Smirnov) is 0.012, compared
with 0.070 for a model that ignores time of day and volatility.

## Design

**One decision path.** `Book` in `trading/strategy.py` holds every entry, exit
and sizing rule. The backtest and the live loop only feed it bars and carry
out its orders. `test_live_replay_makes_exactly_the_backtest_trades` compares
the two, including timestamps and P&L.

**Conservative fills.** A decision uses a completed bar and fills at the next
bar's open. Stops are not assumed to fill at the stop price.

**Causal features.** Backtest and live share one feature function. A test
checks that no value changes when later bars are added.

**Models.** Both use a scale that depends on time of day and recent
volatility. Returns get a Hansen skewed-t shape, and the largest move within
the horizon gets a log-normal. They predict size, never direction.

**Fail-safe live behavior**, each covered by a test:

| If this happens | The system does this |
|---|---|
| Price feed is down at the closing deadline | Flattens by the clock, and retries until the broker confirms |
| Prices go stale while a position is open | Flattens and halts |
| Signal is missing or old | Treats it as missing, never as zero, and opens nothing |
| An order fails, or broker and book disagree | Cancels, flattens and halts |
| The trading process has crashed | `scripts/kill_switch.py` flattens through Alpaca directly |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.13
pip install -r requirements.txt
python -m pytest
python -m scripts.demo --quick --out /tmp/results    # seconds
python -m scripts.demo                               # about 10 minutes
```

Paper trading needs a free Alpaca account and a signal you supply:

```bash
cp .env.example .env     # add paper keys
python -m scripts.fit_touch --start 2024-01-02 --end 2025-12-31
python -m scripts.run_live configs/example.json --signal signal.csv --paper
python -m scripts.kill_switch --paper
```

`signal.csv` has `time,value` columns, with US/Eastern times, and another
process appends to it. Values older than two minutes are ignored.

## Layout

| Path | Contents |
|---|---|
| `trading/features.py` | Features and labels |
| `trading/engines.py`, `skewt.py` | Probability models and calibration |
| `trading/splits.py` | Walk-forward split |
| `trading/strategy.py` | Configuration, rules, position book |
| `trading/backtest.py` | Simulation, metrics, cost table, search-corrected sweep |
| `trading/live/` | Broker, feeds, trading loop, command files, audit log |
| `scripts/` | Demo, model fitting, live runner, kill switch |

## Limitations

- The live loop is tested against a simulated broker and clock. The current
  version has not been run against Alpaca's servers.
- The simulator has no jumps, bid-ask bounce or volatility trend, so real
  calibration will be worse than shown.
- Costs are one flat number per round trip. There is no market impact.
- Alpaca's free feed covers one exchange, so highs and lows can differ from
  the full market.
- Shortened trading days are not detected. The live loop assumes a 4:00 p.m. close.

The validation methods are studied in
[backtest-false-discoveries](https://github.com/nate-ex/backtest-false-discoveries).

Developed by Nathan Exelbirt.
