"""Sampling and quote features with explicit availability and no synthetic depth."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sampled_variance(bars: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes not in (1, 5, 15):
        raise ValueError("supported sampling frequencies are 1, 5, and 15 minutes")
    source = bars.copy().assign(ts=pd.to_datetime(bars.ts, utc=True))
    source["date"] = source.ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    output = []
    for (symbol, date), frame in source.groupby(["symbol", "date"]):
        frame = frame.sort_values("ts").drop_duplicates("ts")
        close = frame.set_index(frame.ts + pd.Timedelta(minutes=1)).close
        origin = pd.Timestamp(date).tz_localize("America/New_York") + pd.Timedelta(
            hours=9, minutes=30
        )
        sampled = close.resample(
            f"{minutes}min", origin=origin, label="right", closed="right"
        ).last()
        # A sampled endpoint must be a real minute endpoint; gaps stay unfilled.
        counts = close.resample(
            f"{minutes}min", origin=origin, label="right", closed="right"
        ).count()
        sampled = sampled.where(counts == minutes)
        endpoints = pd.date_range(
            origin + pd.Timedelta(minutes=minutes),
            origin + pd.Timedelta(minutes=390),
            freq=f"{minutes}min",
        )
        sampled = sampled.reindex(endpoints)
        first_open = frame.open.iloc[0] if frame.ts.iloc[0] == origin else np.nan
        path = pd.concat([pd.Series([first_open], index=[origin]), sampled])
        increments = np.log(path).diff().dropna()
        output.append(
            {
                "symbol": symbol,
                "date": date,
                "rv": float((increments**2).sum()),
                "n_returns": len(increments),
                "minutes": minutes,
                "raw_minutes": len(frame),
            }
        )
    return pd.DataFrame(output)


def quote_panel(quotes: pd.DataFrame, max_age: float = 600.0) -> pd.DataFrame:
    required = {"symbol", "observed_at", "bid", "ask", "bid_ts", "ask_ts"}
    if missing := required - set(quotes):
        raise ValueError(f"quote availability missing: {sorted(missing)}")
    q = quotes.copy()
    for col in ("observed_at", "bid_ts", "ask_ts"):
        q[col] = pd.to_datetime(q[col], utc=True, errors="coerce")
    bid_age = (q.observed_at - q.bid_ts).dt.total_seconds()
    ask_age = (q.observed_at - q.ask_ts).dt.total_seconds()
    valid = (
        (q.bid > 0)
        & (q.ask >= q.bid)
        & bid_age.between(0, max_age)
        & ask_age.between(0, max_age)
        & q.observed_at.notna()
    )
    q = q.loc[valid].copy()
    q["date"] = q.observed_at.dt.ceil("5min")
    q["mid"] = (q.bid + q.ask) / 2
    q["spread"] = (q.ask - q.bid) / q.mid
    q["age"] = np.maximum(bid_age.loc[valid], ask_age.loc[valid])
    q = q.sort_values("observed_at").drop_duplicates(["symbol", "date"], keep="last")
    local = q.date.dt.tz_convert("America/New_York")
    q["session"] = local.dt.date
    q = q[(local.dt.hour * 60 + local.dt.minute).between(575, 960)].sort_values(["symbol", "date"])
    group = q.groupby(["symbol", "session"])
    consecutive = group.date.diff() == pd.Timedelta(minutes=5)
    q["mid_return"] = np.log(q.mid / group.mid.shift()).where(consecutive)
    q["rv_recent"] = (
        q.mid_return.pow(2).groupby([q.symbol, q.session]).transform(lambda s: s.rolling(3).sum())
    )
    q["target"] = group.mid_return.transform(
        lambda s: s.pow(2)[::-1].rolling(3).sum()[::-1].shift(-1)
    )
    q["return_target"] = group.mid.shift(-3) / q.mid - 1
    q["label_end"] = group.date.shift(-3)
    exact = (q.label_end - q.date) == pd.Timedelta(minutes=15)
    q["target"] = q.target.where(exact)
    q["return_target"] = q.return_target.where(exact)
    q.attrs["rejected"] = int((~valid).sum())
    return q.reset_index(drop=True)


def book_features(book: pd.DataFrame) -> pd.DataFrame:
    """Cont-Kukanov-Stoikov best-book OFI in event order; genuine sizes required."""
    required = {"bid", "ask", "bid_size", "ask_size"}
    if missing := required - set(book):
        raise ValueError(f"book prices and sizes required: {sorted(missing)}")
    if (
        not np.isfinite(book[list(required)].to_numpy()).all()
        or (book.bid <= 0).any()
        or (book.ask < book.bid).any()
    ):
        raise ValueError("finite positive uncrossed book prices required")
    if (book[["bid_size", "ask_size"]] <= 0).any().any():
        raise ValueError("positive book sizes required")
    previous = book.shift()
    ofi = (
        (book.bid >= previous.bid) * book.bid_size
        - (book.bid <= previous.bid) * previous.bid_size
        - (book.ask <= previous.ask) * book.ask_size
        + (book.ask >= previous.ask) * previous.ask_size
    )
    depth = book.bid_size + book.ask_size
    return book.copy().assign(
        ofi=ofi,
        queue_imbalance=(book.bid_size - book.ask_size) / depth,
        normalized_ofi=ofi / (depth / 2),
    )
