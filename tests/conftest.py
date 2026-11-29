"""Shared test fixtures."""

from __future__ import annotations

import datetime as dt
import os
import sys
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _forget_mlflow_experiment() -> Iterator[None]:
    """mlflow.set_experiment keeps the active experiment in a module global and in
    MLFLOW_EXPERIMENT_ID. Tests that create experiments in a throwaway store would
    otherwise leave the next test pointing at an id its own store does not have
    (its runs and traces then fail to log)."""
    before = os.environ.get("MLFLOW_EXPERIMENT_ID")
    yield
    fluent = sys.modules.get("mlflow.tracking.fluent")
    if fluent is not None:
        fluent._active_experiment_id = None
    if before is None:
        os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
    else:
        os.environ["MLFLOW_EXPERIMENT_ID"] = before


# ---- options (core.options): a synthetic market and option chain ---------------------- #

OPTIONS_QUOTED = dt.datetime(2019, 12, 31, 18, 0, tzinfo=dt.UTC)   # 13:00 in New York


@pytest.fixture(scope="session")
def options_market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four years of synthetic daily bars for SPY, QQQ and ABC (log-AR vol, one vol shock from
    February 2018), VIX and VXN at 1.2 times the true vol, and a 2% T-bill (data.daily and
    data.implied_indices shapes)."""
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2016-01-04", "2019-12-31")
    n = len(days)
    shock = np.zeros(n)
    i0 = int(days.searchsorted(pd.Timestamp("2018-02-01")))
    shock[i0:i0 + 40] = np.r_[np.linspace(0.0, 1.2, 8), np.linspace(1.2, 0.0, 32)]
    common = rng.standard_normal(n)
    bars, implied = [], {"date": days}
    for symbol, s0, vol0, index in (("SPY", 200.0, 0.15, "VIXCLS"), ("QQQ", 100.0, 0.20, "VXNCLS"),
                                    ("ABC", 50.0, 0.30, None)):
        lv = np.full(n, np.log(vol0))
        for t in range(1, n):
            lv[t] = lv[t - 1] + 0.05 * (np.log(vol0) - lv[t - 1]) + 0.05 * rng.standard_normal()
        vol = np.exp(lv + shock)
        z = 0.8 * common + 0.6 * rng.standard_normal(n)
        close = s0 * np.exp(np.cumsum(vol / np.sqrt(252) * z - 0.5 * vol ** 2 / 252 + 0.08 / 252))
        open_ = np.r_[s0, close[:-1]] * np.exp(0.2 * vol / np.sqrt(252) * rng.standard_normal(n))
        wick = np.abs(rng.standard_normal((2, n))) * vol / np.sqrt(252) * 0.6
        bars.append(pd.DataFrame({"symbol": symbol, "date": days, "open": open_,
                                  "high": np.maximum(open_, close) * np.exp(wick[0]),
                                  "low": np.minimum(open_, close) * np.exp(-wick[1]),
                                  "close": close, "volume": 1e6}))
        if index:
            implied[index] = 120 * vol
    implied["DGS3MO"] = np.full(n, 2.0)
    return pd.concat(bars, ignore_index=True), pd.DataFrame(implied)


def options_chain(symbol: str, S: float, smile, *, rate: float = 0.02, q: float = 0.0,
                  expirations: tuple[str, ...] = ("2020-01-24", "2020-01-31"), step: float = 1.0,
                  quoted: dt.datetime = OPTIONS_QUOTED) -> pd.DataFrame:
    """A chain (core.options.chain.COLUMNS) priced by Black-Scholes on `smile`, half-spread
    1 cent plus 1% of the mark, greeks per share (theta per day, vega per vol point)."""
    from core.options import pricing as px

    rows = []
    for expiration in expirations:
        T = (dt.date.fromisoformat(expiration) - quoted.date()).days / 365
        F = float(px.forward(S, T, rate, q))
        for K in np.arange(np.ceil(S * 0.6 / step) * step, S * 1.4, step):
            iv = float(smile.iv(K, F, T))
            for kind in (px.PUT, px.CALL):
                mark = float(px.price(kind, S, K, T, rate, q, iv))
                if mark < 0.02:
                    continue
                half = 0.01 + 0.01 * mark
                d = lambda s, k=kind, K=K, T=T, iv=iv: float(px.delta(k, s, K, T, rate, q, iv))  # noqa: E731
                rows.append({"symbol": symbol, "expiration": expiration, "strike": float(K), "kind": kind,
                             "bid": mark - half, "ask": mark + half, "mark": mark, "iv": iv, "delta": d(S),
                             "gamma": (d(S * 1.0001) - d(S * 0.9999)) / (S * 0.0002),
                             "theta": float(px.price(kind, S, K, T - 1 / 365, rate, q, iv)) - mark,
                             "vega": float(px.price(kind, S, K, T, rate, q, iv + 0.005)
                                           - px.price(kind, S, K, T, rate, q, iv - 0.005)),
                             "open_interest": 100.0, "volume": 10.0, "quote_time": quoted.isoformat(),
                             "spot": S, "spot_time": quoted.isoformat(), "fetched_at": quoted.isoformat()})
    return pd.DataFrame(rows)


@pytest.fixture
def chain_on():
    """chain_on(symbol, S, smile, **kw): options_chain as a fixture."""
    return options_chain
