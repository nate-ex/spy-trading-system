"""Flatten the account now, talking to Alpaca directly.

Works even if the trading process has crashed. Also tells that process to
halt, if it is running, so it does not open anything new.

    python -m scripts.kill_switch --paper
    python -m scripts.kill_switch --live
"""

import argparse
import os

from dotenv import load_dotenv

from trading.live import ipc
from trading.live.broker import AlpacaBroker


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paper", action="store_true")
    mode.add_argument("--live", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    ipc.send("kill")  # first, so the loop cannot re-enter behind the flatten
    AlpacaBroker(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=args.paper).close_all()
    print("Sent: cancel all orders and close all positions. Confirm in the Alpaca dashboard.")


if __name__ == "__main__":
    main()
