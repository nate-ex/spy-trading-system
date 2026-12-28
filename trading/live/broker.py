"""The only module that talks to Alpaca's trading API."""

from __future__ import annotations

import time

from trading.live import audit

DEAD = {"canceled", "expired", "rejected"}


class OrderNotFilled(RuntimeError):
    pass


class AlpacaBroker:
    def __init__(self, key: str, secret: str, paper: bool, client=None):
        """`paper` has no default, so every caller has to choose the account."""
        if client is None:
            from alpaca.trading.client import TradingClient
            client = TradingClient(key, secret, paper=paper)
        self.paper, self._client = paper, client

    def equity(self) -> float:
        return float(self._client.get_account().equity)

    def position(self, symbol: str) -> float:
        """Signed share count actually held at the broker."""
        return sum(float(p.qty) for p in self._client.get_all_positions() if p.symbol == symbol)

    def market_order(self, symbol: str, shares: int, side: str, timeout: float = 10.0) -> float:
        """Send a market order, wait for it, and return the average fill price."""
        if shares <= 0 or side not in ("buy", "sell"):
            raise ValueError(f"bad order: {shares} {side}")
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        info = {"symbol": symbol, "shares": shares, "side": side, "paper": self.paper}
        audit.log("order_intent", **info)
        try:
            order = self._client.submit_order(MarketOrderRequest(
                symbol=symbol, qty=shares, side=OrderSide(side), time_in_force=TimeInForce.DAY))
            deadline = time.monotonic() + timeout
            while (status := _status(order)) != "filled":
                if status in DEAD or time.monotonic() > deadline:
                    raise OrderNotFilled(f"order {order.id} ended as {status!r}")
                time.sleep(0.25)
                order = self._client.get_order_by_id(order.id)
        except Exception as exc:
            audit.log("order_failed", error=str(exc), **info)
            raise
        price = float(order.filled_avg_price)
        audit.log("order_filled", order_id=str(order.id), price=price, **info)
        return price

    def close_all(self) -> None:
        """Cancel open orders and flatten every position in the account."""
        audit.log("close_all", paper=self.paper)
        self._client.close_all_positions(cancel_orders=True)


def _status(order) -> str:
    return str(getattr(order.status, "value", order.status)).lower()
