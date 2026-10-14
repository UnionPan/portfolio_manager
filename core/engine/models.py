"""Model registries: vol, correlation and return models, chosen by name in a PortfolioSpec.

Every model receives a MarketView (data dated <= t) and returns forecasts for
the holding window: sessions t+1+LAG .. t+LAG+H (docs/portfolio-engine.md).

    VOL_MODELS     forecast(view, symbols, H) -> total variance over the window
    CORR_MODELS    correlation(view, symbols) -> correlation matrix of daily returns
    RETURN_MODELS  expected(view, symbols, H, vol, cov, book, cash) -> return over the window in
                   excess of cash (book: the current weights, for models that start from them)

Models keep caches (HAR fits, features) keyed by what they depend on, so a
backtest that walks forward in time refits only on a fixed grid.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core import black_litterman as bl
from core import conventions as cv
from core import covariance
from core import volmodels as vm
from core.engine import signals
from core.engine.market import MarketView

CORR_WINDOW = 252          # trailing sessions of daily returns for correlations
REFIT_EVERY = 21           # HAR refit grid in a backtest (sessions)


# ---------------------------------------------------------------------- #
# Vol models
# ---------------------------------------------------------------------- #


@dataclass
class HarVol:
    """HAR fitted point-in-time: training rows are those whose holding window had
    ended by the refit date, so no label from after t is used."""

    pooling: str
    refit_every: int = REFIT_EVERY
    _fits: dict[tuple[int, pd.Timestamp], vm.HarFit] = field(default_factory=dict, repr=False)
    _features: dict[int, pd.DataFrame] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return f"har_{self.pooling}"

    def _ds(self, view: MarketView, horizon: int) -> pd.DataFrame:
        # Features at t only use variances <= t; targets are only read through the cutoff below.
        if horizon not in self._features:
            self._features[horizon] = vm.har_features(view.market.variance, horizon, lag=cv.LAG)
        return self._features[horizon]

    def fit_at(self, view: MarketView, horizon: int) -> tuple[vm.HarFit, pd.Timestamp]:
        sessions = view.sessions
        i = len(sessions) - 1
        anchor_i = i - (i % self.refit_every) if self.refit_every > 1 else i
        anchor = pd.Timestamp(sessions[anchor_i])
        key = (horizon, anchor)
        if key not in self._fits:
            cutoff_i = anchor_i - horizon - cv.LAG
            if cutoff_i < 0:
                raise ValueError(f"not enough history before {anchor.date()} to fit HAR")
            ds = self._ds(view, horizon)
            train = ds[ds["date"] <= pd.Timestamp(sessions[cutoff_i])]
            sectors = dict(zip(view.universe["symbol"], view.universe["sector"], strict=False))
            self._fits[key] = vm.fit_har(train, sectors, pooling=self.pooling)
        return self._fits[key], anchor

    def forecast(self, view: MarketView, symbols: list[str], horizon: int) -> pd.Series:
        fit, _ = self.fit_at(view, horizon)
        ds = self._ds(view, horizon)
        today = ds[(ds["date"] == view.t) & ds["symbol"].isin(symbols)].dropna(subset=list(vm.FEATURES))
        pred = fit.predict(today)
        return pd.Series(pred.to_numpy(), index=today["symbol"].to_numpy()).reindex(symbols)

    def describe(self, view: MarketView, horizon: int) -> str:
        _, anchor = self.fit_at(view, horizon)
        return f"{self.name} fit on data to {anchor.date()} (target window t+{1 + cv.LAG}..t+{cv.LAG + horizon})"


@dataclass
class EwmaVol:
    """RiskMetrics EWMA (lambda 0.94) of daily variance, times H."""

    lam: float = 0.94
    _s2: pd.DataFrame | None = field(default=None, repr=False)

    name: str = "ewma"

    def forecast(self, view: MarketView, symbols: list[str], horizon: int) -> pd.Series:
        if self._s2 is None:
            v = view.market.variance
            s2 = v.groupby("symbol")["var"].transform(lambda s: s.ewm(alpha=1 - self.lam, adjust=False).mean())
            self._s2 = v.assign(s2=s2).pivot(index="date", columns="symbol", values="s2")
        row = self._s2.loc[: view.t].iloc[-1] if len(self._s2.loc[: view.t]) else pd.Series(dtype=float)
        return (horizon * row).reindex(symbols)

    def describe(self, view: MarketView, horizon: int) -> str:
        return f"EWMA lambda {self.lam}"


@dataclass
class ChampionVol:
    """The registered champion of vol-har (every horizon), as served by the dashboard backend
    (app/backend/serving.py), which attaches its forecasts for the latest session to the
    market data (MarketData.forecasts). For any other date, or when the champion can't be
    served, HAR with the champion's pooling (sector-shrunk if unknown) is fit here instead,
    and describe() says so."""

    name: str = "champion"
    _fallback: dict[str, HarVol] = field(default_factory=dict, repr=False)

    def _served(self, view: MarketView, horizon: int) -> pd.DataFrame:
        f = view.market.forecasts
        if f is None or f.empty:
            return pd.DataFrame()
        return f[(f["as_of"] == view.t) & (f["horizon"] == horizon) & (f["variant"] != "ewma")]

    def _har(self, view: MarketView, horizon: int) -> HarVol:
        f = view.market.forecasts
        champ = f[(f["horizon"] == horizon) & (f["variant"] != "ewma")] if f is not None and len(f) else f
        pooling = str(champ["variant"].iloc[0]).removeprefix("har_") if champ is not None and len(champ) else "shrunk"
        return self._fallback.setdefault(pooling, HarVol(pooling))

    def forecast(self, view: MarketView, symbols: list[str], horizon: int) -> pd.Series:
        served = self._served(view, horizon)
        if served.empty:
            return self._har(view, horizon).forecast(view, symbols, horizon)
        return served.set_index("symbol")["forecast_var"].reindex(symbols)

    def describe(self, view: MarketView, horizon: int) -> str:
        served = self._served(view, horizon)
        if served.empty:
            har = self._har(view, horizon)
            return f"{har.name} fit here (no served champion for H={horizon} on {view.t.date()}): " \
                   f"{har.describe(view, horizon)}"
        r = served.iloc[0]
        return f"champion {r['model_name']} v{r['model_version']} ({r['variant']}), served"


@dataclass
class TrailingVol:
    """Sample variance of the trailing year of daily total returns, times H: what the
    dashboard's risk numbers used before the engine (Ledoit-Wolf on a year of returns)."""

    window: int = 252
    name: str = "trailing"

    def forecast(self, view: MarketView, symbols: list[str], horizon: int) -> pd.Series:
        return (view.total_returns[symbols].tail(self.window).var() * horizon).reindex(symbols)

    def describe(self, view: MarketView, horizon: int) -> str:
        return f"trailing {self.window}-session sample variance"


VOL_MODELS: dict[str, tuple[Callable[[], Any], str]] = {
    "har_shrunk": (lambda: HarVol("shrunk"), "HAR per stock, shrunk toward its sector (refit monthly)"),
    "har_sector": (lambda: HarVol("sector"), "HAR, one regression per sector (refit monthly)"),
    "har_stock": (lambda: HarVol("stock"), "HAR, one regression per stock (refit monthly)"),
    "ewma": (EwmaVol, "RiskMetrics EWMA, the baseline"),
    "trailing": (TrailingVol, "trailing 1-year sample variance (the pre-engine method)"),
    "champion": (ChampionVol, "the registered champion, as served (HAR with its pooling for past dates)"),
}


# ---------------------------------------------------------------------- #
# Correlation models
# ---------------------------------------------------------------------- #


def returns_window(view: MarketView, symbols: list[str], window: int = CORR_WINDOW) -> np.ndarray:
    """Trailing daily total returns, demeaned per symbol; missing days filled with 0
    (which shrinks a short-history name's correlations toward zero)."""
    tr = view.total_returns[symbols].tail(window)
    return (tr - tr.mean()).fillna(0.0).to_numpy()


@dataclass
class EstimatorCorr:
    name: str
    estimator: Callable[[np.ndarray], np.ndarray]
    window: int = CORR_WINDOW

    def correlation(self, view: MarketView, symbols: list[str]) -> pd.DataFrame:
        c = covariance.to_correlation(self.estimator(returns_window(view, symbols, self.window)))
        return pd.DataFrame(c, index=symbols, columns=symbols)

    def describe(self, view: MarketView) -> str:
        return f"{self.name} on {self.window} sessions to {view.t.date()}"


@dataclass
class SectorFactorCorr:
    window: int = CORR_WINDOW
    name: str = "sector_factor"

    def correlation(self, view: MarketView, symbols: list[str]) -> pd.DataFrame:
        sectors = view.universe.set_index("symbol")["sector"].reindex(symbols).fillna("Other").to_numpy()
        c = covariance.to_correlation(covariance.sector_factor(returns_window(view, symbols, self.window), sectors))
        return pd.DataFrame(c, index=symbols, columns=symbols)

    def describe(self, view: MarketView) -> str:
        return f"market + sector factors on {self.window} sessions to {view.t.date()}"


CORR_MODELS: dict[str, tuple[Callable[[], Any], str]] = {
    "qis": (lambda: EstimatorCorr("qis", covariance.qis), "nonlinear shrinkage (QIS), 1 year"),
    "ledoit_wolf": (lambda: EstimatorCorr("ledoit_wolf", covariance.ledoit_wolf), "Ledoit-Wolf linear shrinkage, 1 year"),
    "sector_factor": (SectorFactorCorr, "market + sector factor model, 1 year"),
    "sample": (lambda: EstimatorCorr("sample", covariance.sample), "sample correlation, 1 year (noisy)"),
}


# ---------------------------------------------------------------------- #
# Return models
# ---------------------------------------------------------------------- #


def zscore(x: pd.Series, clip: float = 3.0) -> pd.Series:
    """Cross-sectional z-score, winsorized at +-clip, re-standardized."""
    x = x.astype(float)
    z = ((x - x.mean()) / x.std()).clip(-clip, clip)
    return (z - z.mean()) / z.std() if z.std() > 0 else z * 0.0


@dataclass
class ZeroReturns:
    name: str = "zero"

    def expected(self, view, symbols, horizon, vol, cov, book=None, cash=0.0) -> pd.Series:
        return pd.Series(0.0, index=symbols)

    def describe(self, view: MarketView, horizon: int) -> str:
        return "zero (pure risk management)"


@dataclass
class ShrunkHistorical:
    """Trailing mean daily return, shrunk toward the cross-sectional mean, times H."""

    window: int = 252
    shrink: float = 0.9
    name: str = "shrunk_hist"

    def expected(self, view, symbols, horizon, vol, cov, book=None, cash=0.0) -> pd.Series:
        m = view.total_returns[symbols].tail(self.window).mean().fillna(0.0)
        return ((1 - self.shrink) * m + self.shrink * m.mean()) * horizon - cash

    def describe(self, view: MarketView, horizon: int) -> str:
        return f"trailing {self.window}-session mean shrunk {self.shrink:.0%} toward the cross-section"


@dataclass
class SignalAlpha:
    """Grinold: alpha = IC x vol over the window x z-score of the signal (core/engine/signals.py).

    With ic=None (the default) the IC is the signal's own track record up to the
    decision date: rank ICs whose holding window had closed, shrunk by their
    t-statistic, and zero until there is evidence (signals.usable_ic).
    """

    name: str
    signal: str                                   # a key of signals.SIGNALS
    ic: float | None = None
    _scores: pd.DataFrame | None = field(default=None, repr=False)
    _ics: dict[int, pd.Series] = field(default_factory=dict, repr=False)

    def scores(self, view: MarketView) -> pd.DataFrame:
        # every row uses data up to its own date, so one panel over all the data serves every t
        if self._scores is None:
            self._scores = signals.panel(self.signal, view.market.total_returns)
        return self._scores

    def ic_at(self, view: MarketView, horizon: int) -> float:
        if self.ic is not None:
            return self.ic
        if horizon not in self._ics:
            self._ics[horizon] = signals.ic_series(self.scores(view), view.market.total_returns, horizon)
        return signals.usable_ic(self._ics[horizon], view.t, view.market.sessions, horizon)

    def expected(self, view, symbols, horizon, vol, cov, book=None, cash=0.0) -> pd.Series:
        today = self.scores(view)
        score = today.loc[view.t].reindex(symbols) if view.t in today.index else pd.Series(np.nan, index=symbols)
        z = zscore(score).fillna(0.0)
        return self.ic_at(view, horizon) * vol.reindex(symbols).fillna(vol.median()) * z

    def describe(self, view: MarketView, horizon: int) -> str:
        how = "fixed" if self.ic is not None else f"measured on windows closed by {view.t.date()}, shrunk"
        return f"{signals.SIGNALS[self.signal][1]} alpha, IC {self.ic_at(view, horizon):.3f} ({how})"


@dataclass
class BlackLittermanReturns:
    """Black-Litterman posterior mean (core.black_litterman) in holding-window units.

    views: list of core.black_litterman.View with view_return per holding window.
    prior: "book" (the returns that make your current book optimal: delta Σ w_book),
           "equal" (equal-weight equilibrium) or "zero".
    With prior "book" and no views this is the implied_book model.
    """

    views: list[bl.View] = field(default_factory=list)
    prior: str = "zero"
    tau: float = 0.05
    delta: float = 2.5
    name: str = "black_litterman"

    def expected(self, view, symbols, horizon, vol, cov, book=None, cash=0.0) -> pd.Series:
        if self.prior == "book":
            w = (book if book is not None else pd.Series(dtype=float)).reindex(symbols).fillna(0.0)
        else:
            w = pd.Series(0.0 if self.prior == "zero" else 1.0 / len(symbols), index=symbols)
        views = [v for v in self.views if all(a in symbols for a in v.assets)]
        res = bl.black_litterman(cov, w, views, risk_aversion=self.delta, tau=self.tau)
        return res.posterior_mean.reindex(symbols)

    def describe(self, view: MarketView, horizon: int) -> str:
        if self.prior == "book" and not self.views:
            return f"implied by your current book (delta {self.delta})"
        return f"Black-Litterman, {len(self.views)} view(s), {self.prior} prior (delta {self.delta})"


RETURN_MODELS: dict[str, tuple[Callable[..., Any], str]] = {
    "implied_book": (lambda delta=5.0: BlackLittermanReturns([], "book", 0.05, delta),
                     "implied by your current book: optimal as it is at gamma 5; lower gamma adds risk, higher trims it"),
    "zero": (ZeroReturns, "zero: pure risk management (tends toward cash)"),
    "shrunk_hist": (ShrunkHistorical, "trailing mean, shrunk toward the cross-section"),
    "momentum": (lambda ic=None: SignalAlpha("momentum", "momentum", ic),
                 "12-1 month momentum alpha (Grinold; IC from its own track record up to the decision date)"),
    "reversal": (lambda ic=None: SignalAlpha("reversal", "reversal", ic),
                 "5-day reversal alpha (Grinold; IC from its own track record up to the decision date)"),
    "black_litterman": (lambda views=(), prior="book", tau=0.05, delta=5.0:
                        BlackLittermanReturns(list(views), prior, tau, delta),
                        "Black-Litterman: your views on top of your current book"),
}


def options() -> dict[str, dict[str, str]]:
    """Registry names and descriptions, for front-ends."""
    return {kind: {k: d for k, (_, d) in reg.items()}
            for kind, reg in (("vol", VOL_MODELS), ("corr", CORR_MODELS), ("returns", RETURN_MODELS))}
