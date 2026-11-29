"""Black-Scholes-Merton for European options, vectorized over every argument.

    price(+1, S, K, T, r, q, sigma)      # +1 call, -1 put; arrays broadcast
    delta(-1, S, K, T, r, q, sigma)

T is in years of calendar time (days / 365), the convention implied-vol indices such as
VIX use; r and q are continuously compounded. At or after expiry (T <= 0) a price is
the intrinsic value and a delta the exercise indicator.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

CALL, PUT = 1, -1
MIN_VOL = 1e-4


def _arrays(*xs: object) -> list[np.ndarray]:
    return [np.asarray(x, dtype=float) for x in xs]


def forward(S: object, T: object, r: object, q: object) -> np.ndarray:
    S, T, r, q = _arrays(S, T, r, q)
    return S * np.exp((r - q) * np.maximum(T, 0.0))


def _d1d2(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: np.ndarray, q: np.ndarray,
          sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / sd + 0.5 * sd
    return d1, d1 - sd


def price(kind: object, S: object, K: object, T: object, r: object = 0.0, q: object = 0.0,
          sigma: object = 0.2) -> np.ndarray:
    """Premium per share. `kind` is +1 (call) or -1 (put), scalar or array."""
    kind, S, K, T, r, q, sigma = _arrays(kind, S, K, T, r, q, sigma)
    live = T > 0
    Tl = np.where(live, T, 1.0)
    d1, d2 = _d1d2(S, K, Tl, r, q, np.maximum(sigma, MIN_VOL))
    value = kind * (S * np.exp(-q * Tl) * ndtr(kind * d1) - K * np.exp(-r * Tl) * ndtr(kind * d2))
    return np.where(live, value, np.maximum(kind * (S - K), 0.0))


def delta(kind: object, S: object, K: object, T: object, r: object = 0.0, q: object = 0.0,
          sigma: object = 0.2) -> np.ndarray:
    kind, S, K, T, r, q, sigma = _arrays(kind, S, K, T, r, q, sigma)
    live = T > 0
    Tl = np.where(live, T, 1.0)
    d1, _ = _d1d2(S, K, Tl, r, q, np.maximum(sigma, MIN_VOL))
    value = kind * np.exp(-q * Tl) * ndtr(kind * d1)
    return np.where(live, value, np.where(kind * (S - K) > 0, kind, 0.0))
