"""Bar-by-bar simulation, performance metrics and parameter sweeps."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from trading.strategy import Book, Order, StrategyConfig

TRADE_COLS = ["entry_time", "exit_time", "direction", "fraction", "entry_price", "exit_price",
              "reason", "gross", "pnl"]


@dataclass
class Result:
    config: StrategyConfig
    trades: pd.DataFrame
    daily: pd.Series  # one entry per session in the data, zero when idle


def run(signals: pd.DataFrame, config: StrategyConfig) -> Result:
    """`signals` needs time, decision_time, OHLC, signal_z and p_touch.

    Orders decided on one bar fill at the next bar's open. Positions still
    open when a day's data ends (a half day, or missing bars) are closed at
    the last close. P&L is a sum of returns on fixed equity, not compounded.
    """
    trades: list[dict] = []
    days = signals["time"].dt.normalize()
    for _, day in signals.groupby(days, sort=True):
        book, pending, bar = Book(config), [], None
        for bar in day.itertuples(index=False):
            trades += [t for o in pending if (t := book.fill(o, bar.time, bar.open))]
            pending = book.on_bar(bar)
        # Exits still pending at the last bar are covered by the forced close.
        for p in list(book.positions):
            trades.append(book.fill(Order("exit", p.direction, p.fraction, "data_end", p),
                                    bar.decision_time, bar.close))
    df = pd.DataFrame(trades, columns=TRADE_COLS)
    return Result(config, df, _daily(df, pd.DatetimeIndex(sorted(days.unique()))))


def _daily(trades: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    if trades.empty:
        return pd.Series(0.0, index=sessions)
    pnl = trades.groupby(trades["exit_time"].dt.normalize())["pnl"].sum()
    return pnl.reindex(sessions, fill_value=0.0)


def sharpe(daily: pd.Series | np.ndarray) -> float:
    """Annualized. Expects a zero for every idle day."""
    x = np.asarray(daily, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


def metrics(r: Result) -> dict:
    t, equity = r.trades, np.r_[0.0, r.daily.cumsum()]
    n = len(t)
    return {
        "sharpe": sharpe(r.daily),
        "total_return": float(r.daily.sum()),
        "max_drawdown": float((equity - np.maximum.accumulate(equity)).min()),
        "trades": n,
        "days_traded": int(t["exit_time"].dt.normalize().nunique()) if n else 0,
        "days": len(r.daily),
        "win_rate": float((t["pnl"] > 0).mean()) if n else float("nan"),
        "avg_gross_bps": float(t["gross"].mean() * 1e4) if n else float("nan"),
        # Round-trip cost at which total P&L is zero, weighting trades by size.
        "breakeven_bps": float(np.average(t["gross"], weights=t["fraction"]) * 1e4) if n else float("nan"),
    }


def reprice(r: Result, cost_bps: float) -> Result:
    """The same trades at a different cost. Costs never affect which trades are taken."""
    t = r.trades.copy()
    t["pnl"] = t["fraction"] * (t["gross"] - cost_bps / 1e4)
    return Result(replace(r.config, cost_bps=cost_bps), t, _daily(t, r.daily.index))


def cost_table(r: Result, costs=(0, 0.25, 0.5, 1, 2)) -> pd.DataFrame:
    return pd.DataFrame([{"cost_bps": c, **metrics(reprice(r, float(c)))} for c in costs])


def sweep(signals: pd.DataFrame, base: StrategyConfig, grid: dict[str, list], n_perm: int = 999,
          seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Try every combination and test the best one against the search itself.

    `p_uncorrected` treats the winner as if it had been chosen in advance.
    `p_corrected` compares it with the best Sharpe that N strategies with no
    edge would reach, by flipping the sign of whole days jointly.
    """
    configs = [replace(base, **dict(zip(grid, v, strict=True))) for v in itertools.product(*grid.values())]
    results = [run(signals, c) for c in configs]
    table = pd.DataFrame([{**{k: getattr(c, k) for k in grid}, **metrics(r)}
                          for c, r in zip(configs, results, strict=True)])
    x = np.array([r.daily.to_numpy() for r in results])
    x = x[(x != 0).any(axis=1)]
    if not len(x):
        return table, {"n_variants": len(configs), "p_uncorrected": 1.0, "p_corrected": 1.0}
    observed = np.array([sharpe(v) for v in x])
    best = int(observed.argmax())
    rng = np.random.default_rng(seed)
    null = np.array([[sharpe(v) for v in x * rng.choice([-1.0, 1.0], x.shape[1])] for _ in range(n_perm)])
    return table, {
        "n_variants": len(configs),
        "best_sharpe": float(observed[best]),
        "p_uncorrected": float(((null[:, best] >= observed[best]).sum() + 1) / (n_perm + 1)),
        "p_corrected": float(((null.max(axis=1) >= observed[best]).sum() + 1) / (n_perm + 1)),
    }
