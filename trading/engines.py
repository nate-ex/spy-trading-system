"""Two probability models for how far price moves, not which way.

DensityEngine: distribution of the return h minutes ahead.
TouchEngine:   probability that price moves at least tau at any point within h.

Both use a scale that depends on time of day and recent volatility, estimated
by least squares, with a constant shape on top: a skewed-t for returns, a
log-normal for the largest move. Neither model uses the directional signal.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest, lognorm

from trading import skewt
from trading.features import HORIZONS, STATE
from trading.splits import WalkForwardSplit

FLOOR = 0.10  # predicted scale never falls below this share of the training mean


def _fit_scale(x: np.ndarray, target: np.ndarray) -> dict:
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    design = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": coef.tolist(), "floor": FLOOR * float(target.mean())}


def _scale(p: dict, x: np.ndarray) -> np.ndarray:
    z = (x - np.array(p["mu"])) / np.array(p["sd"])
    coef = np.array(p["coef"])
    pred = coef[0] + z @ coef[1:]
    return np.where(np.isnan(pred), np.nan, np.maximum(pred, p["floor"]))


class _Engine:
    label = ""

    def __init__(self, params: dict | None = None):
        self.params = params or {}

    def rows(self, df: pd.DataFrame, h: int) -> pd.DataFrame:
        return df.dropna(subset=[*STATE, f"{self.label}_{h}"])

    def fit(self, df: pd.DataFrame, horizons=HORIZONS) -> _Engine:
        for h in horizons:
            d = self.rows(df, h)
            self.params[str(h)] = self._fit(d[STATE].to_numpy(float), d[f"{self.label}_{h}"].to_numpy(float))
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.params, indent=1))

    @classmethod
    def load(cls, path: Path) -> _Engine:
        return cls(json.loads(Path(path).read_text()))

    def calibration(self, df: pd.DataFrame, taus_bps=(5, 10, 20), n_splits: int = 6) -> pd.DataFrame:
        """Refit on the past, score on the next block, for every horizon.

        `ks` is the distance of the probability-integral transform from
        uniform. `ks_constant` is the same for a model that ignores state.
        """
        out = []
        for h in (int(k) for k in self.params):
            d = self.rows(df, h).sort_values("decision_time").reset_index(drop=True)
            x, y = d[STATE].to_numpy(float), d[f"{self.label}_{h}"].to_numpy(float)
            t = d["decision_time"]
            u, u0, probs, truth = [], [], [], []
            for tr, te in WalkForwardSplit(n_splits).split(t, t + pd.Timedelta(minutes=h)):
                p, p0 = self._fit(x[tr], y[tr]), self._fit(np.zeros_like(x[tr]), y[tr])
                u.append(self._cdf(p, x[te], y[te]))
                u0.append(self._cdf(p0, np.zeros_like(x[te]), y[te]))
                probs.append([self._exceed(p, x[te], tau / 1e4) for tau in taus_bps])
                truth.append(y[te])
            y_te = np.abs(np.concatenate(truth))
            row = {"horizon_min": h, "n_test": len(y_te), "ks": kstest(np.concatenate(u), "uniform").statistic,
                   "ks_constant": kstest(np.concatenate(u0), "uniform").statistic}
            for tau, p in zip(taus_bps, np.concatenate(probs, axis=1), strict=True):
                row[f"pred_{tau}bps"], row[f"actual_{tau}bps"] = p.mean(), (y_te >= tau / 1e4).mean()
            out.append(row)
        return pd.DataFrame(out)

    def prob(self, state: pd.DataFrame, h: int, tau_bps: float) -> np.ndarray:
        """P(|move| >= tau). NaN if inputs are missing or the horizon passes the close."""
        x = state[STATE].to_numpy(float)
        p = self._exceed(self.params[str(h)], x, tau_bps / 1e4)
        return np.where(state["mtc"].to_numpy(float) >= h, p, np.nan)


class DensityEngine(_Engine):
    label = "ret"

    @staticmethod
    def _fit(x, y):
        scale = _fit_scale(x, np.abs(y - y.mean()))
        return {"scale": scale, "center": float(y.mean()), "shape": skewt.fit((y - y.mean()) / _scale(scale, x))}

    @staticmethod
    def _cdf(p, x, y):
        s = p["shape"]
        z = ((y - p["center"]) / _scale(p["scale"], x) - s["loc"]) / s["scale"]
        return skewt.cdf(z, s["eta"], s["lam"])

    @classmethod
    def _exceed(cls, p, x, tau):
        return 1 - cls._cdf(p, x, tau) + cls._cdf(p, x, -tau)


class TouchEngine(_Engine):
    label = "exc"

    @staticmethod
    def _fit(x, y):
        scale = _fit_scale(x, y)
        s, _, m = lognorm.fit(np.maximum(y, 1e-9) / _scale(scale, x), floc=0)
        return {"scale": scale, "s": float(s), "m": float(m)}

    @staticmethod
    def _cdf(p, x, y):
        return lognorm.cdf(np.asarray(y) / _scale(p["scale"], x), p["s"], scale=p["m"])

    @classmethod
    def _exceed(cls, p, x, tau):
        return 1 - cls._cdf(p, x, tau)
