"""Run a strategy on Alpaca for the rest of today's session.

    python -m scripts.run_live configs/example.json --signal signal.csv --paper

Needs models/touch.json (see scripts.fit_touch). The process exits once the
session is over and the account is flat.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from trading.engines import TouchEngine
from trading.features import realized_vol
from trading.live.broker import AlpacaBroker
from trading.live.feeds import AlpacaBars, CsvSignal
from trading.live.trader import LiveTrader, eastern_now
from trading.strategy import StrategyConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--signal", type=Path, required=True, help="CSV with time,value columns, appended live")
    ap.add_argument("--model", type=Path, default=Path("models/touch.json"))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paper", action="store_true")
    mode.add_argument("--live", action="store_true")
    a = ap.parse_args()
    load_dotenv()
    keys = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
    if a.live and input("This trades REAL money. Type LIVE to continue: ") != "LIVE":
        raise SystemExit("aborted")

    feed, today = AlpacaBars(*keys), eastern_now().normalize()
    past = feed.fetch(today - pd.Timedelta(days=7), today)
    if past.empty:
        raise SystemExit("no bars from the previous session")
    prior = past[past["time"].dt.normalize() == past["time"].iloc[-1].normalize()]
    LiveTrader(
        StrategyConfig.load(a.config), TouchEngine.load(a.model), AlpacaBroker(*keys, paper=a.paper),
        fetch_bars=lambda: feed.fetch(today, eastern_now()), signal_feed=CsvSignal(a.signal, eastern_now),
        prior_rv=realized_vol(prior),
    ).run()


if __name__ == "__main__":
    main()
