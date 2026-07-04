"""Market signals — canonical technical indicators over a single price series.

The optimizer/online layers reason about *cross-sectional* allocation; this
module is the *time-series, single-name* view a discretionary analyst actually
looks at: trend (moving averages, golden/death cross), momentum (trailing
returns), oscillators (RSI, MACD), mean-reversion bands (Bollinger %B), realized
risk (volatility, drawdown, distance from the 52-week high), and market
sensitivity (beta).

Everything here is a pure function of a date-indexed close-price `pd.Series`.
Risk-flavored pieces (max drawdown, beta) defer to `core.risk` so there is one
implementation of each. `compute_signals` rolls the indicators into a single
latest-value `MarketSignals` snapshot — the JSON-friendly object the research
agent cites, with each number traceable to one of these functions.

Indicators implemented (with the standard parameter conventions):

- SMA (50/200), price-vs-SMA, golden/death cross
- Trailing total return (1/3/6/12-month momentum)
- RSI (Wilder, 14)
- MACD (12/26/9)
- Bollinger %B (20, 2σ)
- Realized volatility (annualized)
- Distance from the trailing high (52-week drawdown proxy)
- Max drawdown, beta vs a market series
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from core import risk

# Trading-day conventions for annualization and trailing-return windows.
TRADING_DAYS_YEAR = 252
TRADING_DAYS_MONTH = 21

# Oscillator thresholds (the textbook RSI bands).
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0


# ---------------------------------------------------------------------- #
# Trend
# ---------------------------------------------------------------------- #


def simple_moving_average(prices: pd.Series, window: int) -> pd.Series:
    """`window`-period simple moving average. NaN until the window fills."""
    return prices.rolling(window).mean()


def trailing_return(prices: pd.Series, lookback: int) -> float | None:
    """Total return over the last `lookback` periods, or None if the series is
    shorter than `lookback + 1` observations."""
    s = prices.dropna()
    if len(s) < lookback + 1:
        return None
    return float(s.iloc[-1] / s.iloc[-1 - lookback] - 1.0)


# ---------------------------------------------------------------------- #
# Oscillators
# ---------------------------------------------------------------------- #


def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index in [0, 100].

    Uses Wilder smoothing (an EMA with α = 1/window) of up- and down-moves:
    RSI = 100 − 100 / (1 + avg_gain / avg_loss). Values above 70 are the classic
    overbought zone, below 30 oversold.
    """
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # All-gains window → avg_loss 0 → RS ∞ → RSI 100 (NaN from 0/0 division).
    out = out.where(avg_loss != 0.0, 100.0)
    out = out.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return out.rename("rsi")


def macd(
    prices: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD line, signal line, and histogram (Appel's 12/26/9 default).

    macd = EMA_fast − EMA_slow; signal = EMA_signal(macd); hist = macd − signal.
    A positive, rising histogram is bullish momentum; a cross of macd above its
    signal line is the classic buy trigger.
    """
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(prices: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """Bollinger bands and %B.

    mid = SMA(window); the bands sit n_std rolling standard deviations away.
    %B = (price − lower) / (upper − lower) places price within the band: 0 at the
    lower band, 1 at the upper, 0.5 at the mean. >1 or <0 means price punched
    through a band — a stretched / mean-reversion candidate.
    """
    mid = prices.rolling(window).mean()
    sd = prices.rolling(window).std(ddof=0)
    upper = mid + n_std * sd
    lower = mid - n_std * sd
    width = (upper - lower).replace(0.0, np.nan)
    pct_b = (prices - lower) / width
    return pd.DataFrame({"lower": lower, "mid": mid, "upper": upper, "pct_b": pct_b})


# ---------------------------------------------------------------------- #
# Risk
# ---------------------------------------------------------------------- #


def realized_vol(
    prices: pd.Series,
    window: int = 20,
    periods_per_year: int = TRADING_DAYS_YEAR,
) -> pd.Series:
    """Rolling annualized realized volatility of daily returns (as a fraction)."""
    rets = prices.pct_change()
    return (rets.rolling(window).std(ddof=0) * np.sqrt(periods_per_year)).rename("vol")


def distance_from_high(prices: pd.Series, window: int = TRADING_DAYS_YEAR) -> float:
    """Latest close relative to the trailing-`window` high, as a fraction ≤ 0.

    0.0 means a fresh high; −0.25 means 25% below the rolling high (the standard
    '% off the 52-week high' read when window ≈ 252)."""
    s = prices.dropna()
    if s.empty:
        return float("nan")
    high = s.tail(window).max()
    return float(s.iloc[-1] / high - 1.0) if high > 0 else float("nan")


# ---------------------------------------------------------------------- #
# Snapshot
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class MarketSignals:
    """Latest-value snapshot of every indicator for one name. The research tool
    serializes this with `to_dict()`; every field is traceable to a function
    above so the agent can cite it honestly."""

    ticker: str
    last_close: float
    # Momentum (trailing total returns; None when history is too short)
    ret_1m: float | None
    ret_3m: float | None
    ret_6m: float | None
    ret_12m: float | None
    # Trend
    sma_50: float | None
    sma_200: float | None
    price_vs_sma50_pct: float | None
    price_vs_sma200_pct: float | None
    golden_cross: bool | None
    trend: str
    # Oscillators
    rsi_14: float | None
    rsi_signal: str
    macd_hist: float | None
    bollinger_pct_b: float | None
    # Risk
    realized_vol_pct: float | None
    dist_from_high_pct: float
    max_drawdown_pct: float
    beta: float | None

    def to_dict(self) -> dict:
        """Rounded, JSON-serializable view (percentages already in % units)."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = None if (np.isnan(v) or np.isinf(v)) else round(v, 4)
        return d


def _last(series: pd.Series) -> float | None:
    s = series.dropna()
    return float(s.iloc[-1]) if not s.empty else None


def _pct_above(price: float, level: float | None) -> float | None:
    if level is None or level == 0:
        return None
    return (price / level - 1.0) * 100.0


def _classify_trend(price: float, sma50: float | None, sma200: float | None) -> str:
    """Stacked-MA trend read: price above a rising MA stack is an uptrend."""
    if sma50 is None or sma200 is None:
        if sma50 is not None:
            return "uptrend" if price > sma50 else "downtrend"
        return "neutral"
    if price > sma50 > sma200:
        return "uptrend"
    if price < sma50 < sma200:
        return "downtrend"
    return "neutral"


def _classify_rsi(value: float | None) -> str:
    if value is None:
        return "neutral"
    if value >= RSI_OVERBOUGHT:
        return "overbought"
    if value <= RSI_OVERSOLD:
        return "oversold"
    return "neutral"


def compute_signals(
    prices: pd.Series,
    market: pd.Series | None = None,
    *,
    rsi_window: int = 14,
    vol_window: int = 20,
    high_window: int = TRADING_DAYS_YEAR,
) -> MarketSignals:
    """Roll every indicator into a single latest-value snapshot.

    `prices` is a date-indexed close series whose `.name` is taken as the ticker.
    Pass a `market` close series (e.g. SPY) to populate beta; otherwise beta is
    None. Fields that need more history than is available come back as None
    rather than raising, so partial series still yield a usable snapshot.
    """
    s = prices.dropna()
    if s.empty:
        raise ValueError("compute_signals needs at least one price observation")
    ticker = str(prices.name) if prices.name is not None else "?"
    price = float(s.iloc[-1])

    sma50 = _last(simple_moving_average(s, 50))
    sma200 = _last(simple_moving_average(s, 200))
    rsi_val = _last(rsi(s, window=rsi_window))
    macd_hist = _last(macd(s)["hist"])
    pct_b = _last(bollinger(s)["pct_b"])
    vol = _last(realized_vol(s, window=vol_window))
    mdd = float(risk.max_drawdown(s.pct_change().dropna())) if len(s) > 1 else float("nan")
    beta = None
    if market is not None:
        b = risk.beta(s.pct_change().dropna(), market.pct_change().dropna())
        beta = float(b) if b == b else None  # drop NaN

    return MarketSignals(
        ticker=ticker,
        last_close=price,
        ret_1m=trailing_return(s, TRADING_DAYS_MONTH),
        ret_3m=trailing_return(s, 3 * TRADING_DAYS_MONTH),
        ret_6m=trailing_return(s, 6 * TRADING_DAYS_MONTH),
        ret_12m=trailing_return(s, TRADING_DAYS_YEAR),
        sma_50=sma50,
        sma_200=sma200,
        price_vs_sma50_pct=_pct_above(price, sma50),
        price_vs_sma200_pct=_pct_above(price, sma200),
        golden_cross=(sma50 > sma200) if (sma50 is not None and sma200 is not None) else None,
        trend=_classify_trend(price, sma50, sma200),
        rsi_14=rsi_val,
        rsi_signal=_classify_rsi(rsi_val),
        macd_hist=macd_hist,
        bollinger_pct_b=pct_b,
        realized_vol_pct=vol * 100.0 if vol is not None else None,
        dist_from_high_pct=distance_from_high(s, window=high_window) * 100.0,
        max_drawdown_pct=mdd * 100.0,
        beta=beta,
    )
