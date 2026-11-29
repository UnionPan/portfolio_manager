"""A three-parameter implied-vol smile in standardized moneyness.

    z = ln(K / F) / (atm * sqrt(T))                 # strikes in units of the ATM move
    iv(K) = atm * max(FLOOR, 1 + slope * z + curve * z**2)

`slope` is the skew (negative for equity indices: puts cost more), `curve` the smile's
convexity. Standardizing by atm * sqrt(T) lets one shape serve every expiry and vol level,
which is what the backtest needs: it scales today's fitted shape by an implied-vol index
(VIX for SPY), because the lake holds no option history.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.options import pricing as px

FLOOR = 0.3            # the smile never goes below 30% of the ATM vol
Z_FIT = (-3.0, 2.5)    # the moneyness range a fit uses: beyond it quotes are thin and stale
Z_CLIP = 4.0           # beyond this the smile stays flat


@dataclass(frozen=True)
class Smile:
    atm: float
    slope: float = 0.0
    curve: float = 0.0

    def z(self, K: object, F: object, T: object) -> np.ndarray:
        K, F, T = (np.asarray(x, dtype=float) for x in (K, F, T))
        return np.log(K / F) / (self.atm * np.sqrt(np.maximum(T, 1e-8)))

    def iv(self, K: object, F: object, T: object) -> np.ndarray:
        z = np.clip(self.z(K, F, T), -Z_CLIP, Z_CLIP)
        return self.atm * np.maximum(FLOOR, 1.0 + self.slope * z + self.curve * z ** 2)

    def scaled(self, atm: float) -> Smile:
        """The same shape at another ATM level."""
        return Smile(float(atm), self.slope, self.curve)


def fit(chain: pd.DataFrame, F: float, T: float, *, iterations: int = 4) -> Smile:
    """Least squares on out-of-the-money quotes (puts below the forward, calls above) with an
    implied vol. `chain` needs strike, kind (+1/-1) and iv. Each pass re-standardizes the
    strikes with the latest ATM estimate."""
    otm = chain[((chain["kind"] == px.PUT) & (chain["strike"] <= F))
                | ((chain["kind"] == px.CALL) & (chain["strike"] >= F))]
    otm = otm[np.isfinite(otm["iv"]) & (otm["iv"] > 0)]
    if len(otm) < 5:
        raise ValueError(f"too few out-of-the-money quotes with an implied vol ({len(otm)})")
    K, iv = otm["strike"].to_numpy(dtype=float), otm["iv"].to_numpy(dtype=float)
    atm = float(iv[np.argmin(np.abs(np.log(K / F)))])
    smile = Smile(atm)
    for _ in range(iterations):
        z = smile.z(K, F, T)
        keep = (z >= Z_FIT[0]) & (z <= Z_FIT[1])
        if keep.sum() < 5:
            raise ValueError("too few quotes inside the fitted moneyness range")
        a0, a1, a2 = np.linalg.lstsq(np.column_stack([np.ones(keep.sum()), z[keep], z[keep] ** 2]),
                                     iv[keep], rcond=None)[0]
        smile = Smile(float(a0), float(a1 / a0), float(a2 / a0))
    return smile


def variance_swap_vol(smile: Smile, T: float, r: float = 0.0, q: float = 0.0) -> float:
    """The variance-swap vol the smile implies: sqrt(2 e^{rT} / T * integral of OTM prices / K^2),
    the replication VIX uses. In standardized moneyness it scales with atm, so its ratio to atm
    is a property of the shape alone."""
    F = float(px.forward(1.0, T, r, q))
    K = F * np.exp(np.linspace(-10.0, 8.0, 12001) * smile.atm * np.sqrt(T))
    otm = px.price(np.where(K < F, px.PUT, px.CALL), 1.0, K, T, r, q, smile.iv(K, F, T))
    return float(np.sqrt(2.0 / T * np.exp(r * T) * np.trapezoid(otm / K ** 2, K)))


def strike_for_delta(kind: int, target: float, S: float, T: float, r: float, q: float,
                     smile: Smile) -> float:
    """The strike whose |delta|, priced on the smile, is `target` (0.16 = a 16-delta option)."""
    F = float(px.forward(S, T, r, q))
    z = np.linspace(-6.0, 6.0, 2401)
    K = F * np.exp(z * smile.atm * np.sqrt(T))
    d = np.abs(px.delta(kind, S, K, T, r, q, smile.iv(K, F, T)))
    order = np.argsort(d)                    # |delta| is monotone in the strike, either way
    return float(np.interp(target, d[order], K[order]))
