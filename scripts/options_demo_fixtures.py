"""Synthetic Options-tab data for the static demo build (VITE_DEMO=1), through the real code.

    .venv/bin/python scripts/options_demo_fixtures.py     # writes app/frontend/src/demo/optionsFixtures.json

Simulates ten years of two index-like underlyings (stochastic vol, a vol episode in each named
stress window, a QQQ one under way today, and an implied-vol index above realized), a chain for
today on a skewed smile, and one short put, then runs
core.options.research.compute, screen and positions on them. Deterministic; none of these
numbers come from real markets or a real account.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.options import backtest as bt
from core.options import pricing as px
from core.options import research as rs
from core.options import screen as sc
from core.options import smile as sm

OUT = Path(__file__).resolve().parents[1] / "app" / "frontend" / "src" / "demo" / "optionsFixtures.json"
SYMBOLS = {"SPY": (200.0, 0.16, "VIXCLS"), "QQQ": (105.0, 0.21, "VXNCLS")}
DAYS = pd.bdate_range("2016-01-04", "2026-11-27")
# a vol episode at the start of each stress window but the last: (peak log-vol bump, sessions)
EPISODES = {"2018-01-29": (1.1, 50), "2020-02-20": (1.5, 60), "2022-01-03": (0.6, 200),
            "2024-07-16": (0.8, 30), "2025-03-10": (1.0, 45)}


def simulate(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(DAYS)
    common = rng.standard_t(4, n) / np.sqrt(2)                                # fat-tailed, unit variance
    bars, implied = [], {"date": DAYS}
    shock = np.zeros(n)
    for start, (peak, length) in EPISODES.items():                          # vol episodes on the named windows
        i = int(DAYS.searchsorted(pd.Timestamp(start)))
        shock[i:i + length] += np.r_[np.linspace(0.0, peak, 10), np.linspace(peak, 0.0, length - 10)]
    late = np.zeros(n)
    late[n - 30:] = np.linspace(0.0, 0.6, 30)                                    # one under way today, QQQ only
    for symbol, (s0, vol0, series) in SYMBOLS.items():
        lv = np.empty(n)
        lv[0] = np.log(vol0)
        for t in range(1, n):
            lv[t] = lv[t - 1] + 0.04 * (np.log(vol0) - lv[t - 1]) + 0.045 * rng.standard_normal()
        vol = np.exp(lv + shock + (late if symbol == "QQQ" else 0.0))
        z = 0.8 * common + 0.6 * rng.standard_t(4, n) / np.sqrt(2)
        # each vol episode comes with a sell-off on its way up and a partial recovery after
        r = vol / np.sqrt(252) * z - 0.5 * vol ** 2 / 252 + 0.10 / 252 - 0.15 * np.gradient(shock)
        close = s0 * np.exp(np.cumsum(r))
        gap = np.exp(0.25 * vol / np.sqrt(252) * rng.standard_normal(n))
        open_ = np.r_[s0, close[:-1]] * gap
        wick = np.abs(rng.standard_normal((2, n))) * vol / np.sqrt(252) * 0.6
        high = np.maximum(open_, close) * np.exp(wick[0])
        low = np.minimum(open_, close) * np.exp(-wick[1])
        bars.append(pd.DataFrame({"symbol": symbol, "date": DAYS, "open": open_, "high": high, "low": low,
                                  "close": close, "volume": 1e7}))
        # implied mostly reacts to recent vol and sees a little of the month ahead
        recent = pd.Series(vol).rolling(5, min_periods=1).mean().to_numpy()
        ahead = pd.Series(vol).rolling(21).mean().shift(-21).fillna(pd.Series(vol)).to_numpy()
        implied[series] = 100 * (1.2 * (0.7 * recent + 0.3 * ahead) + 0.004 * rng.standard_normal(n))
    implied["DGS3MO"] = 100 * np.clip(0.02 + np.cumsum(rng.standard_normal(n)) * 0.0004, 0.001, 0.055)
    return pd.concat(bars, ignore_index=True), pd.DataFrame(implied)


def chain(symbol: str, S: float, atm: float, rate: float, quoted: dt.datetime) -> pd.DataFrame:
    shape = sm.Smile(atm, -0.28, 0.01)
    q = bt.DIVIDEND[symbol]
    rows = []
    for expiration in ("2026-12-24", "2026-12-31"):
        T = (dt.date.fromisoformat(expiration) - quoted.date()).days / 365
        F = float(px.forward(S, T, rate, q))
        for K in np.arange(round(S * 0.6 / 5) * 5, S * 1.3, 5.0):
            iv = float(shape.iv(K, F, T))
            for kind in (px.PUT, px.CALL):
                mark = float(px.price(kind, S, K, T, rate, q, iv))
                if mark < 0.05:
                    continue
                half = max(0.01, 0.012 * mark)
                h = 1e-4
                rows.append({"symbol": symbol, "expiration": expiration, "strike": float(K), "kind": kind,
                             "bid": round(mark - half, 2), "ask": round(mark + half, 2), "mark": round(mark, 2), "iv": iv,
                             "delta": float(px.delta(kind, S, K, T, rate, q, iv)),
                             "gamma": float((px.delta(kind, S * (1 + h), K, T, rate, q, iv)
                                             - px.delta(kind, S * (1 - h), K, T, rate, q, iv)) / (2 * S * h)),
                             "theta": float(px.price(kind, S, K, T - 1 / 365, rate, q, iv) - mark),
                             "vega": float((px.price(kind, S, K, T, rate, q, iv + 0.005)
                                            - px.price(kind, S, K, T, rate, q, iv - 0.005)) / 1.0),
                             "open_interest": 1000.0, "volume": 100.0, "quote_time": quoted.isoformat(),
                             "spot": S, "spot_time": quoted.isoformat(), "fetched_at": quoted.isoformat()})
    return pd.DataFrame(rows)


SEED = 4


def main(seed: int = SEED) -> None:
    daily, implied = simulate(np.random.default_rng(seed))
    rate = float(implied["DGS3MO"].iloc[-1]) / 100
    cals = {s: bt.Calibration(sm.Smile(0.18, -0.28, 0.01), 0.85, 0.0, 0.012, "2026-11-27") for s in SYMBOLS}
    research = rs.compute(daily, implied, cals)
    quoted = dt.datetime(2026, 11, 27, 18, 0, tzinfo=dt.UTC)
    screens, contexts = {}, {}
    for symbol, (_, _, series) in SYMBOLS.items():
        ctx = sc.context(daily, implied, symbol)
        contexts[symbol] = ctx
        atm = 0.85 * float(implied[series].iloc[-1]) / 100
        out = sc.screen(chain(symbol, ctx.close, atm, rate, quoted), ctx, rate=rate)
        evidence = {s["name"]: s for s in research["strategies"]}
        for row in out["strategies"]:
            ev = evidence[row["name"]]
            row["backtest"] = {"sharpe": ev["static"]["sharpe"], "sharpe_gated": ev["gated"]["sharpe"],
                               "dd_vol": ev["static"]["dd_vol"], "dd_vol_gated": ev["gated"]["dd_vol"],
                               "win_rate": ev["win_rate"], "gated": ev["gated_by_shock"]}
        screens[symbol] = rs.clean({**out, "backtested": True, "gate": rs.gate_summary(research),
                                    "source": "snapshot 2026-11-27", "live_error": None})
    S, K, T, iv = contexts["QQQ"].close, round(contexts["QQQ"].close * 0.9 / 5) * 5.0, 112 / 365, 0.27
    mark = float(px.price(px.PUT, S, K, T, rate, 0.0, iv))
    held = pd.DataFrame([{"symbol": "QQQ", "expiration": "2027-03-19", "strike": K, "kind": px.PUT, "quantity": -2.0,
                          "multiplier": 100.0, "average_price": round(mark * 0.8, 2), "mark": round(mark, 2), "iv": iv,
                          "delta": float(px.delta(px.PUT, S, K, T, rate, 0.0, iv))}])
    positions = rs.clean({"positions": sc.positions(held, contexts, rate=rate, today=dt.date(2026, 11, 27)),
                          "as_of": quoted.isoformat()})
    OUT.write_text(json.dumps({"symbols": {"symbols": list(SYMBOLS), "indexed": list(SYMBOLS)},
                               "screens": screens, "positions": positions, "research": research},
                              separators=(",", ":")))
    print(f"wrote {OUT.relative_to(OUT.parents[4])} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
