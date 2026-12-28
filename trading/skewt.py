"""Hansen (1994) skewed Student-t, standardized to mean 0 and variance 1.

Parameters: eta > 2 (tail thickness) and lam in (-1, 1) (skew).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import t as student_t


def _constants(eta: float, lam: float) -> tuple[float, float, float]:
    log_c = gammaln((eta + 1) / 2) - 0.5 * np.log(np.pi * (eta - 2)) - gammaln(eta / 2)
    a = 4 * lam * np.exp(log_c) * (eta - 2) / (eta - 1)
    b = np.sqrt(1 + 3 * lam**2 - a**2)
    return a, b, log_c


def logpdf(z: np.ndarray, eta: float, lam: float) -> np.ndarray:
    a, b, log_c = _constants(eta, lam)
    z = np.asarray(z, dtype=float)
    side = np.where(z < -a / b, 1 - lam, 1 + lam)
    return np.log(b) + log_c - (eta + 1) / 2 * np.log1p(((b * z + a) / side) ** 2 / (eta - 2))


def cdf(z: np.ndarray, eta: float, lam: float) -> np.ndarray:
    a, b, _ = _constants(eta, lam)
    z = np.asarray(z, dtype=float)
    left = z < -a / b
    x = (b * z + a) / np.where(left, 1 - lam, 1 + lam) * np.sqrt(eta / (eta - 2))
    p = student_t.cdf(x, eta)
    return np.where(left, (1 - lam) * p, (1 - lam) / 2 + (1 + lam) * (p - 0.5))


def fit(z: np.ndarray) -> dict[str, float]:
    """Maximum likelihood for location, scale, eta and lam."""
    z = np.asarray(z, dtype=float)

    def unpack(p):
        return p[0], np.exp(p[1]), 2.05 + np.exp(p[2]), 0.99 * np.tanh(p[3])

    def nll(p):
        loc, scale, eta, lam = unpack(p)
        value = -(logpdf((z - loc) / scale, eta, lam) - np.log(scale)).mean()
        return value if np.isfinite(value) else 1e12

    res = minimize(nll, [z.mean(), np.log(z.std()), np.log(4.0), 0.0], method="Nelder-Mead",
                   bounds=[(None, None), (None, None), (-6.0, 5.3), (-4.0, 4.0)],  # caps eta near 200
                   options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-9})
    if not res.success:
        raise RuntimeError(f"skewed-t fit did not converge: {res.message}")
    return dict(zip(("loc", "scale", "eta", "lam"), map(float, unpack(res.x)), strict=True))
