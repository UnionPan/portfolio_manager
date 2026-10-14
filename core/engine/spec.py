"""What a portfolio decision is made of (docs/portfolio-engine.md, section 7).

    spec = PortfolioSpec(
        universe=Universe(sectors=("Electronic Technology", "Technology Services")),
        horizon=3, vol_model="har_shrunk", corr_model="qis", return_model="implied_book",
        gamma=5.0, constraints=LongShort(gross=1.5, net=(0.0, 1.0), max_weight=0.15))

Weights are fractions of the account's net liquidation value; negative = short.
μ and Σ are per holding horizon (not annualized), so one gamma means the same
trade-off at every horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core import conventions as cv


@dataclass(frozen=True)
class Universe:
    """Which symbols the optimizer may hold, resolved point-in-time at the decision date.

    Start from the catalog's stocks and ETFs, keep `symbols` (if given) and/or
    `sectors` (if given), add currently held names when `include_held`, keep
    only held names when `held_only`, then the `top_n` most liquid by trailing
    dollar volume. Names without enough history at the decision date drop out.
    """

    symbols: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()
    asset_classes: tuple[str, ...] = ("stock", "etf")
    include_held: bool = True
    held_only: bool = False
    top_n: int | None = None
    min_history: int = 63              # sessions of data needed at the decision date


@dataclass(frozen=True)
class LongOnly:
    """W = {w : 1ᵀw = 1, 0 ≤ wᵢ ≤ max_weight} (the conventions doc's example)."""

    max_weight: float = 0.25
    name: str = field(default="long_only", init=False)


@dataclass(frozen=True)
class LongShort:
    """Σ|wᵢ| ≤ gross, net[0] ≤ 1ᵀw ≤ net[1], |wᵢ| ≤ max_weight; cash = 1 - 1ᵀw earns `cash_rate`."""

    gross: float = 1.5
    net: tuple[float, float] = (0.0, 1.0)
    max_weight: float = 0.20
    name: str = field(default="long_short", init=False)


@dataclass(frozen=True)
class PortfolioSpec:
    universe: Universe = field(default_factory=Universe)
    horizon: int = cv.DEFAULT_HORIZON
    vol_model: str = "har_shrunk"
    corr_model: str = "qis"
    return_model: str = "implied_book"
    return_params: dict[str, Any] = field(default_factory=dict)   # e.g. {"views": [...]} for black_litterman
    gamma: float = 5.0
    constraints: LongOnly | LongShort = field(default_factory=LongShort)
    cash_rate: float = 0.04            # annual rate earned by uninvested cash (long/short only)
    borrow: dict[str, float] = field(default_factory=dict)       # annual short-borrow overrides per symbol

    def __post_init__(self) -> None:
        if self.horizon not in cv.HORIZONS:
            raise ValueError(f"horizon must be one of {cv.HORIZONS}")
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")
