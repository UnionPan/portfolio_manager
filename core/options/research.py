"""The options research, run end to end and written for the dashboard.

    python -m core.options.research          # about ten seconds once the lake cache is warm

1. Forecasts: HAR and HAR-IV walk-forward on SPY and QQQ from 2017, scored (QLIKE overall, on
   shock days, in every stress window).
2. The shock detector: when the CUSUM alarm went off in each stress window, and how often it
   went off outside them.
3. The backtest: every library strategy entered weekly from 2018, as is and with short premium
   paused while the detector is on; and whether the forecast's probability of profit held up.

Writes data/cache/options/research/research.json (RESULT). The calibration needs today's saved
SPY and QQQ chains (python -m core.options.chain SPY QQQ).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.options import backtest as bt
from core.options import chain as ch
from core.options import data
from core.options import forecast as fc
from core.options import strategies as st

RESULT = Path(__file__).resolve().parents[2] / "data" / "cache" / "options" / "research" / "research.json"
FORECAST_START = "2017-03-01"
START = "2018-01-02"
SYMBOLS = tuple(data.IMPLIED)
BACKTEST_DAYS = (14, 45)        # trades are held 21 sessions: the record speaks for expiries 2-6 weeks out


def clean(x: Any) -> Any:
    """JSON-safe: NaN and infinities become null, numpy scalars plain numbers."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def gate_summary(research: dict[str, Any]) -> dict[str, Any] | None:
    """What pausing premium sellers during alarms did in the backtest: the range of the change
    in Sharpe and of the share of the deepest drawdown it removed, over the gated strategies."""
    gated = [s for s in research["strategies"] if s["gated_by_shock"]]
    if not gated:
        return None
    gain = [s["gated"]["sharpe"] - s["static"]["sharpe"] for s in gated]
    cut = [1 - s["gated"]["dd_vol"] / s["static"]["dd_vol"] for s in gated]
    return {"symbols": research["symbols"], "strategies": len(gated),
            "sharpe_gain": [min(gain), max(gain)], "drawdown_cut": [min(cut), max(cut)]}


def with_evidence(screen: dict[str, Any], research: dict[str, Any] | None) -> dict[str, Any]:
    """The screen (core.options.screen.screen) with the backtest's record on each strategy where
    the backtest speaks for it: the indexed underlyings it ran on (it prices past options off a
    vol index), at expiries BACKTEST_DAYS out (it holds trades about a month). Elsewhere every
    record is None and `untested` says why: "research" (none run), "symbol" or "expiry"."""
    if research is None:
        untested = "research"
    elif screen["symbol"] not in research["symbols"]:
        untested = "symbol"
    elif not BACKTEST_DAYS[0] <= screen["days"] <= BACKTEST_DAYS[1]:
        untested = "expiry"
    else:
        untested = None
    evidence = {s["name"]: s for s in research["strategies"]} if untested is None and research else {}
    rows = []
    for row in screen["strategies"]:
        ev = evidence.get(row["name"])
        rows.append({**row, "backtest": None if ev is None else {
            "sharpe": ev["static"]["sharpe"], "sharpe_gated": ev["gated"]["sharpe"],
            "dd_vol": ev["static"]["dd_vol"], "dd_vol_gated": ev["gated"]["dd_vol"],
            "win_rate": ev["win_rate"], "gated": ev["gated_by_shock"]}})
    return {**screen, "strategies": rows, "backtested": untested is None, "untested": untested,
            "backtest_days": list(BACKTEST_DAYS), "gate": gate_summary(research) if research else None}


def detector_timing(shock: pd.DataFrame, panel: pd.DataFrame) -> dict[str, Any]:
    """Per stress window and symbol: the first alarm from 10 sessions before the window on, how
    many sessions after its start that was, and how much of the window's drawdown had happened
    by then. Plus the share of sessions under alarm and the alarms per year that began more
    than a month away from any window."""
    out: dict[str, Any] = {"threshold": fc.SHOCK, "windows": [], "symbols": {}}
    for symbol, g in shock.merge(panel[["symbol", "date", "close"]], on=["symbol", "date"]).groupby("symbol"):
        g = g[g["date"] >= pd.Timestamp(START) - pd.Timedelta(days=60)].reset_index(drop=True)
        alarm = (g["cusum"] >= fc.SHOCK).to_numpy()
        onsets = g.loc[alarm & ~np.r_[False, alarm[:-1]], "date"]
        near = np.zeros(len(onsets), dtype=bool)
        for a, b in fc.STRESS_WINDOWS.values():
            near |= ((onsets >= pd.Timestamp(a) - pd.Timedelta(days=30)) & (onsets <= pd.Timestamp(b) + pd.Timedelta(days=30))).to_numpy()
        years = (g["date"].iloc[-1] - g["date"].iloc[0]).days / 365.25
        out["symbols"][symbol] = {"alarm_share": float(alarm.mean()), "alarms": len(onsets),
                                  "false_alarms_per_year": float((~near).sum() / years)}
    for name, (a, b) in fc.STRESS_WINDOWS.items():
        row: dict[str, Any] = {"window": name, "start": a, "end": b}
        for symbol, g in shock.merge(panel[["symbol", "date", "close"]], on=["symbol", "date"]).groupby("symbol"):
            g = g.reset_index(drop=True)
            i0 = int(np.searchsorted(g["date"].to_numpy(), np.datetime64(a)))
            i1 = int(np.searchsorted(g["date"].to_numpy(), np.datetime64(b), side="right"))
            seg = g.iloc[max(0, i0 - 10):i1]
            # each fall runs from the highest close since a month before the window: a rally inside
            # the window raises that peak, so a fall is never positive
            since = g["close"].iloc[max(0, i0 - 21):i1]
            fall = since / since.cummax() - 1
            hit = seg[seg["cusum"] >= fc.SHOCK]
            first = hit.iloc[0] if len(hit) else None
            row[symbol] = {
                "first_alarm": None if first is None else str(first["date"].date()),
                "sessions_after_start": None if first is None else int(hit.index[0] - i0),
                "drawdown_at_alarm": None if first is None else float(fall[hit.index[0]]),
                "max_drawdown": float(fall.loc[seg.index].min())}
        out["windows"].append(row)
    return out


def run(*, refresh: bool = False) -> dict[str, Any]:
    """The research on the lake's data, calibrated to the latest saved SPY and QQQ chains."""
    daily, implied = data.daily(list(SYMBOLS), refresh=refresh), data.implied_indices(refresh=refresh)
    rate = float(implied.dropna(subset=[data.RATE])[data.RATE].iloc[-1]) / 100
    cals = {}
    for symbol in SYMBOLS:
        chain = ch.latest(symbol)
        if chain is None:
            raise FileNotFoundError(f"no saved {symbol} chain: run python -m core.options.chain {' '.join(SYMBOLS)}")
        cals[symbol] = bt.calibrate(chain, rate=rate, dividend=bt.DIVIDEND[symbol])
    return compute(daily, implied, cals)


def compute(daily: pd.DataFrame, implied: pd.DataFrame, cals: dict[str, bt.Calibration]) -> dict[str, Any]:
    """Every step from the inputs: daily bars and implied-vol indices (data.daily and
    data.implied_indices shapes) and one calibration per underlying in `cals`."""
    symbols = list(cals)
    panel = fc.build_panel(daily[daily["symbol"].isin(symbols)], implied)
    preds = {m: fc.walk_forward(panel, m, FORECAST_START) for m in fc.MODELS}
    scores = fc.scores(preds, panel)
    z = fc.errors(panel, preds["har_iv"])
    shock = fc.shock(panel)
    books = {}
    for symbol in symbols:
        dates = panel.loc[panel["symbol"] == symbol, "date"]
        zq = pd.DataFrame(fc.quantiles(z, dates), index=pd.DatetimeIndex(dates))
        f = preds["har_iv"][preds["har_iv"]["symbol"] == symbol].set_index("date")["forecast"]
        books[symbol] = bt.run(panel, symbol, cals[symbol], f, zq)
    calm = {s: g.set_index("date")["cusum"] < fc.SHOCK for s, g in shock.groupby("symbol")}

    def book(plan) -> pd.Series:      # every underlying, equal weight, from START
        return sum(books[s].daily(plan(s)) for s in symbols).loc[START:] / len(symbols)

    trades = pd.concat([b.trades for b in books.values()]).query("entry >= @START")
    strategies, curves = [], {}
    for name, spec in st.LIBRARY.items():
        sells = spec.collects_premium           # the gate pauses trades that sell premium
        plain = book(lambda s, n=name: bt.static(books[s], n))
        gated = book(lambda s, n=name, g=sells: bt.static(books[s], n, calm[s] if g else None))
        t = trades[trades["strategy"] == name]
        curves[name], curves[f"{name}:gated"] = plain.cumsum(), gated.cumsum()
        strategies.append({
            "name": name, "label": spec.label, "family": spec.family, "view": spec.view, "gated_by_shock": sells,
            "static": bt.stats(plain), "gated": bt.stats(gated), "gap": bt.sharpe_gap(gated, plain) if sells else None,
            "trades": len(t), "win_rate": float((t["ret"] > 0).mean()),
            "pop_forecast": float(t["exp_pop"].mean()), "mean_return": float(t["ret"].mean()),
            "worst_trade": float(t["ret"].min()),
            "tail_5": float(t["ret"].nsmallest(max(1, len(t) // 20)).mean())})
    weekly = pd.DataFrame(curves).resample("W-FRI").last()
    zs = z["z"] - z["z"].mean()
    return clean({
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "data_date": str(panel["date"].max().date()), "start": START, "symbols": symbols,
        "calibration": {s: {"as_of": c.as_of, "atm_over_vs": c.ratio, "slope": c.shape.slope, "curve": c.shape.curve,
                            "half_spread_of_price": c.spread_price, "half_spread_of_spot": c.spread_spot}
                        for s, c in cals.items()},
        "forecast": {"horizon": fc.HORIZON, "start": FORECAST_START,
                     "models": [{"name": m, "label": fc.LABELS[m], "qlike": r["qlike"], "qlike_shock": r["qlike_shock"],
                                 "dm_p": r.get("dm_p"), "windows": {w: r[w] for w in fc.STRESS_WINDOWS}}
                                for m, r in scores.to_dict(orient="index").items()],
                     "errors": {"n": len(z), "sd": float(zs.std()), "skew": float((zs ** 3).mean() / zs.std() ** 3),
                                "kurtosis": float((zs ** 4).mean() / zs.std() ** 4)}},
        "detector": detector_timing(shock, panel),
        "strategies": strategies,
        "curves": {"dates": [d.strftime("%Y-%m-%d") for d in weekly.index],
                   "series": {k: weekly[k].round(4).tolist() for k in weekly.columns}},
    })


def main() -> None:
    result = run()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1))
    print(f"wrote {RESULT.relative_to(RESULT.parents[4])}")
    for m in result["forecast"]["models"]:
        print(f"  {m['label']:32} QLIKE {m['qlike']:.3f}  on shock days {m['qlike_shock']:.3f}")
    print(f"  {'strategy':22} {'Sharpe':>7} {'gated':>7} {'dd/vol':>7} {'gated':>7}")
    for s in result["strategies"]:
        print(f"  {s['name']:22} {s['static']['sharpe']:7.2f} {s['gated']['sharpe']:7.2f} "
              f"{s['static']['dd_vol']:7.2f} {s['gated']['dd_vol']:7.2f}")


if __name__ == "__main__":
    main()
