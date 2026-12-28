"""Download SPY minute bars from Alpaca and fit the touch model on them.

    python -m scripts.fit_touch --start 2024-01-02 --end 2025-12-31

Prints the walk-forward calibration table and saves models/touch.json, which
scripts.run_live loads.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from trading.engines import TouchEngine
from trading.features import build_dataset
from trading.live.feeds import AlpacaBars


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, type=pd.Timestamp)
    ap.add_argument("--end", required=True, type=pd.Timestamp)
    ap.add_argument("--out", type=Path, default=Path("models/touch.json"))
    a = ap.parse_args()
    load_dotenv()
    feed = AlpacaBars(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    bars = feed.fetch(a.start, a.end + pd.Timedelta(days=1))
    df = build_dataset(bars.assign(signal=float("nan")))
    engine = TouchEngine().fit(df)
    print(engine.calibration(df).round(3).to_string(index=False))
    engine.save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
