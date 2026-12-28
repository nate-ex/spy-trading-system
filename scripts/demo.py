"""End-to-end run on synthetic data: fit, calibrate, then trade fresh histories.

    python -m scripts.demo            # about 10 minutes on 2 cores, writes results/
    python -m scripts.demo --quick    # smoke test

Models are fitted once on their own training history. The strategy then trades
many separate 100-day histories, each with two signals: one with no edge and
one with a small planted edge. One backtest says little, so the output is the
spread of results across histories.
"""

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from trading import backtest as bt  # noqa: E402
from trading.engines import DensityEngine, TouchEngine  # noqa: E402
from trading.features import build_dataset  # noqa: E402
from trading.strategy import StrategyConfig  # noqa: E402
from trading.synthetic import make_bars  # noqa: E402

EDGES = {"no edge": 0.0, "planted edge": 0.12}  # bps per minute per unit of signal
COSTS = (0, 0.25, 0.5, 0.75, 1, 1.5, 2)
TRAIN_SEED, FIRST_TEST_SEED = 7, 1000


def one_history(seed: int, days: int, cfg: StrategyConfig, params: dict) -> pd.DataFrame:
    engine, out = TouchEngine(params), []
    for name, edge in EDGES.items():
        # One extra day, because the first has no prior-day volatility and cannot trade.
        df = build_dataset(make_bars(days=days + 1, edge_bps=edge, seed=seed)).iloc[390:]
        df = df.assign(p_touch=engine.prob(df, cfg.horizon, cfg.touch_bps))
        out.append(bt.cost_table(bt.run(df, cfg), COSTS).assign(signal=name, seed=seed))
    return pd.concat(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = StrategyConfig.load("configs/example.json")
    train_days, n, days = (40, 4, 10) if a.quick else (300, 200, 100)

    train = build_dataset(make_bars(days=train_days, seed=TRAIN_SEED))
    touch = TouchEngine().fit(train)
    cal = pd.concat([touch.calibration(train).assign(model="touch"),
                     DensityEngine().fit(train).calibration(train).assign(model="return")])
    with Pool() as pool:
        job = partial(one_history, days=days, cfg=cfg, params=touch.params)
        runs = pd.concat(pool.map(job, range(FIRST_TEST_SEED, FIRST_TEST_SEED + n)))

    g = runs.groupby(["signal", "cost_bps"])
    summary = pd.DataFrame({
        "histories": g.size(), "mean_sharpe": g["sharpe"].mean(), "se": g["sharpe"].sem(),
        "p05": g["sharpe"].quantile(0.05), "p95": g["sharpe"].quantile(0.95),
        "share_above_1": g["sharpe"].apply(lambda s: (s > 1).mean()),
        "mean_breakeven_bps": g["breakeven_bps"].mean(),
    }).reset_index()
    cal.to_csv(a.out / "calibration.csv", index=False, float_format="%.5g")
    summary.to_csv(a.out / "sharpe_by_cost.csv", index=False, float_format="%.5g")
    runs[runs["cost_bps"] == 0].to_csv(a.out / "histories_zero_cost.csv", index=False, float_format="%.5g")
    print("\nWalk-forward calibration\n", cal.round(3).to_string(index=False))
    print(f"\nSharpe across {n} separate {days}-day histories\n", summary.round(2).to_string(index=False))
    draw(cal, summary, days, a.out)


def draw(cal: pd.DataFrame, summary: pd.DataFrame, days: int, out: Path) -> None:
    muted = "#666666"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for model, marker, color in (("return", "o", "#257de0"), ("touch", "s", "#f47230")):
        d = cal[cal["model"] == model]
        for i, tau in enumerate((5, 10, 20)):
            left.scatter(d[f"pred_{tau}bps"], d[f"actual_{tau}bps"], marker=marker, color=color, s=42,
                         label=f"{model} model" if i == 0 else None)
    left.plot([0, 1], [0, 1], color=muted, lw=1, ls="--")
    left.set(xlabel="Predicted probability of the move", ylabel="Observed frequency",
             title="Walk-forward calibration (synthetic data)")
    left.legend(frameon=False)
    for name, color in (("planted edge", "#257de0"), ("no edge", "#f47230")):
        d = summary[summary["signal"] == name]
        right.fill_between(d["cost_bps"], d["p05"], d["p95"], color=color, alpha=0.15, lw=0)
        right.plot(d["cost_bps"], d["mean_sharpe"], color=color, lw=2, label=f"{name} (band: 5th to 95th percentile)")
    right.axhline(0, color=muted, lw=1, ls="--")
    right.set(xlabel="Round-trip cost (bps)", ylabel=f"Annualized Sharpe over {days} days",
              title="Mean and spread across histories (synthetic data)")
    right.legend(frameon=False, fontsize=9)
    fig.savefig(out / "demo.png", dpi=160)


if __name__ == "__main__":
    main()
