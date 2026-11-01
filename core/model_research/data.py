"""Calendar-aligned research targets and conservative macro-vintage features."""

from __future__ import annotations

import datetime as dt
import heapq

import numpy as np
import pandas as pd

from core import volmodels as vm

BASE = ("log_var_d", "log_var_w", "log_var_m")
ECONOMIC = ("macro_CPI_yoy", "macro_PAYEMS_yoy")
CONTEXT = ("neg_ret", "neg_week", "abs_overnight", "sector_var", "market_var", "volume_rel")
MOMENTUM = ("ret_5", "ret_21", "ret_63", "ret_126_skip21", "market_ret")
FINANCIAL_IDS = ("VIXCLS", "VXNCLS", "DGS2", "DGS10", "T10Y2Y", "DCOILWTICO")


def daily_panel(daily: pd.DataFrame, universe: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Use t+1 execution and t+2..t+1+H variance, preserving missing sessions."""
    if horizon < 1 or daily.duplicated(["symbol", "date"]).any():
        raise ValueError("positive horizon and unique symbol/session bars required")
    daily = daily.copy().assign(date=pd.to_datetime(daily.date))
    sessions = pd.DatetimeIndex(sorted(daily.date.unique()))
    symbols = sorted(set(daily.symbol) & set(universe.symbol))
    index = pd.MultiIndex.from_product([symbols, sessions], names=["symbol", "date"])
    variance = vm.daily_variance(daily).set_index(["symbol", "date"]).reindex(index).reset_index()
    panel = vm.har_features(variance, horizon, lag=1)
    volume = daily.set_index(["symbol", "date"]).volume.reindex(index).to_numpy()
    panel = panel.assign(volume=volume)
    by_symbol = panel.groupby("symbol", sort=False)
    close = by_symbol.close
    for period in (1, 5, 21, 63, 126):
        panel[f"ret_{period}"] = panel.close / close.shift(period) - 1
    panel["ret_126_skip21"] = close.shift(21) / close.shift(126) - 1
    panel["return_target"] = close.shift(-1 - horizon) / close.shift(-1) - 1
    # Missing intermediate prices invalidate the horizon even if endpoints exist.
    complete = by_symbol.close.transform(
        lambda s: s[::-1].rolling(horizon + 1).count()[::-1].shift(-1)
    )
    panel["return_target"] = panel.return_target.where(complete == horizon + 1)
    ends = pd.Series(sessions, index=sessions).shift(-horizon - 1)
    panel["label_end"] = panel.date.map(ends)
    for suffix in ("d", "w", "m"):
        panel[f"log_var_{suffix}"] = np.log(panel[f"var_{suffix}"].clip(lower=vm.VAR_FLOOR))
    panel["neg_ret"] = np.minimum(panel.ret_1, 0)
    panel["neg_week"] = np.minimum(panel.ret_5, 0)
    panel["abs_overnight"] = panel.overnight_ret.abs()
    average_volume = panel.groupby("symbol").volume.transform(lambda s: s.rolling(22).mean())
    panel["volume_rel"] = np.log((panel.volume / average_volume).clip(lower=0.01))
    catalog = universe.set_index("symbol")
    panel["sector"] = panel.symbol.map(catalog.sector).fillna("Unknown")
    panel["asset_class"] = panel.symbol.map(catalog.asset_class)
    stock_var = panel.var_d.where(panel.asset_class == "stock")
    panel["sector_var"] = np.log(
        stock_var.groupby([panel.date, panel.sector]).transform("mean").clip(lower=vm.VAR_FLOOR)
    )
    market = panel[panel.symbol == "SPY"].set_index("date")
    panel["market_var"] = panel.date.map(market.log_var_w)
    panel["market_ret"] = panel.date.map(market.ret_5)
    panel["ewma"] = vm.ewma_forecast(panel)
    return panel


def _ordinal(value: object) -> int:
    return dt.date.fromisoformat(str(value)[:10]).toordinal()


def macro_asof(records: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Observation date and ALFRED validity must both precede next-morning decisions.

    Only day-level release dates exist, so a release on t enters the decision
    after t. The original release time within t is not inferred.
    """
    dates = pd.DatetimeIndex(sessions).sort_values().unique()
    output = pd.DataFrame({"date": dates})
    for series, rows in records.groupby("series_id", sort=True):
        rows = rows.dropna(subset=["value", "date", "realtime_start", "realtime_end"])
        events = sorted(
            (_ordinal(r.realtime_start), _ordinal(r.date), _ordinal(r.realtime_end), float(r.value))
            for r in rows.itertuples(index=False)
        )
        state, heap, pointer = {}, [], 0
        values, ages, growth = [], [], []
        for date in dates:
            today = date.date().toordinal()
            while pointer < len(events) and events[pointer][0] <= today:
                release, observation, end, value = events[pointer]
                state[observation] = (release, end, value)
                heapq.heappush(heap, (-observation, release, end, value))
                pointer += 1
            future = []
            while heap:
                observation, release, end, value = heap[0]
                observation = -observation
                if state.get(observation) != (release, end, value) or end < today:
                    heapq.heappop(heap)
                elif observation > today:
                    future.append(heapq.heappop(heap))
                else:
                    break
            selected = heap[0] if heap else None
            for item in future:
                heapq.heappush(heap, item)
            if selected is None:
                values.append(np.nan)
                ages.append(np.nan)
                growth.append(np.nan)
                continue
            negative_observation, _, _, value = selected
            observation = -negative_observation
            values.append(value)
            ages.append(today - observation)
            if series in ("CPIAUCSL", "PAYEMS"):
                previous_year = dt.date.fromordinal(observation) - dt.timedelta(days=365)
                candidates = [
                    o
                    for o, (_, end, v) in state.items()
                    if o <= previous_year.toordinal() + 3 and end >= today and v > 0
                ]
                prior = state[max(candidates)][2] if candidates else np.nan
                growth.append(value / prior - 1)
            else:
                growth.append(np.nan)
        output[f"macro_{series}"] = values
        output[f"age_{series}"] = ages
        if series in ("CPIAUCSL", "PAYEMS"):
            name = "CPI" if series == "CPIAUCSL" else "PAYEMS"
            output[f"macro_{name}_yoy"] = growth
    for series in FINANCIAL_IDS:
        col = f"macro_{series}"
        if col in output:
            output[f"change21_{series}"] = output[col].diff(21)
    return output


def mature_training(panel: pd.DataFrame, start: object, years: int = 5) -> pd.DataFrame:
    start = pd.Timestamp(start)
    return panel[
        (panel.label_end < start) & (panel.date >= start - pd.DateOffset(years=years))
    ].copy()


def feature_sets(panel: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    financial = tuple(
        c
        for c in panel
        if c.startswith(("macro_", "change21_", "age_"))
        and any(c.endswith(s) for s in FINANCIAL_IDS)
    )
    economic = tuple(c for c in ECONOMIC if c in panel)
    return {
        "har": BASE,
        "context": BASE + CONTEXT,
        "financial": BASE + CONTEXT + financial,
        "economic": BASE + CONTEXT + financial + economic,
        "return": BASE + CONTEXT + MOMENTUM,
    }
