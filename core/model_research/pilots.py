"""Short-history pilots; frequency features share a common forward target."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.model_research.data import mature_training
from core.model_research.microstructure import quote_panel, sampled_variance
from core.model_research.models import fit_predict
from core.volmodels import VAR_FLOOR, daily_variance, har_features


def frequency_benchmark(minutes, daily, universe):
    all_variance = pd.concat([sampled_variance(minutes, f) for f in (1, 5, 15)], ignore_index=True)
    good = all_variance[
        (all_variance.raw_minutes >= 300)
        & (all_variance.n_returns >= 0.8 * 390 / all_variance.minutes)
    ]
    common = good.groupby(["symbol", "date"]).minutes.nunique()
    common = common[common == 3].index
    good = good.set_index(["symbol", "date"]).loc[common].reset_index()
    overnight = daily_variance(daily)[["symbol", "date", "overnight_ret"]]
    good = good.merge(overnight, on=["symbol", "date"], how="left")
    good["var"] = (good.rv + good.overnight_ret**2).clip(lower=VAR_FLOOR)
    sessions = pd.DatetimeIndex(sorted(all_variance.date.unique()))
    symbols = sorted(good.symbol.unique())
    index = pd.MultiIndex.from_product([symbols, sessions], names=["symbol", "date"])
    catalog = universe.set_index("symbol").sector.to_dict()
    results = []
    for horizon in (1, 3):
        reference = (
            good[good.minutes == 5].set_index(["symbol", "date"]).reindex(index).reset_index()
        )
        labels = har_features(reference, horizon, lag=1)
        ends = pd.Series(sessions, index=sessions).shift(-1 - horizon)
        for frequency in (1, 5, 15):
            source = (
                good[good.minutes == frequency]
                .set_index(["symbol", "date"])
                .reindex(index)
                .reset_index()
            )
            panel = har_features(source, horizon, month=5, lag=1)
            panel["target"] = labels.target
            panel["label_end"] = panel.date.map(ends)
            panel["sector"] = panel.symbol.map(catalog).fillna("Unknown")
            panel["log_var_d"] = np.log(panel.var_d.clip(lower=VAR_FLOOR))
            panel["log_var_w"] = np.log(panel.var_w.clip(lower=VAR_FLOOR))
            panel["abs_overnight"] = panel.overnight_ret.abs()
            panel = panel.dropna(subset=["target", "var_w", "label_end"])
            eligible_dates = sorted(panel.date.unique())
            if len(eligible_dates) < 10:
                continue
            test_dates = eligible_dates[-6:]
            train = mature_training(panel, test_dates[0])
            test = panel[panel.date.isin(test_dates)]
            if len(train) < 20:
                continue
            base = test[["date", "symbol", "sector", "label_end", "target"]].assign(
                task="vol", horizon=horizon
            )
            results.append(
                base.assign(model=f"persistence_{frequency}m", forecast=horizon * test.var_d)
            )
            predicted, _ = fit_predict(
                train, test, ["log_var_d", "log_var_w", "abs_overnight"], "vol", "ridge"
            )
            results.append(base.assign(model=f"ridge_{frequency}m", forecast=predicted))
    if not results:
        raise ValueError("insufficient common-frequency history")
    diagnostics = {
        "sessions": len(sessions),
        "symbols": len(symbols),
        "common_symbol_sessions": len(common),
        "coverage": good.groupby("minutes").n_returns.describe().to_dict(),
        "limits": "35-session retrospective pilot; 5-minute target shared; raw prices within sessions; adjusted daily overnight",
    }
    return pd.concat(results, ignore_index=True), diagnostics


def quote_benchmark(quotes, universe):
    panel = quote_panel(quotes)
    rejected = panel.attrs["rejected"]
    panel["sector"] = panel.symbol.map(universe.set_index("symbol").sector).fillna("Unknown")
    panel["log_var_recent"] = np.log(panel.rv_recent.clip(lower=VAR_FLOOR))
    panel["log_spread"] = np.log(panel.spread.clip(lower=1e-6))
    panel["neg_return"] = np.minimum(panel.mid_return, 0)
    local = panel.date.dt.tz_convert("America/New_York")
    panel["time_open"] = (local.dt.hour * 60 + local.dt.minute - 570) / 390
    panel["time_open2"] = panel.time_open**2
    sessions = sorted(panel.session.unique())
    if len(sessions) < 4:
        raise ValueError("at least four quote sessions required")
    test_start = pd.Timestamp(sessions[-2]).tz_localize("America/New_York")
    train = panel[(panel.label_end < test_start)].dropna(
        subset=["target", "rv_recent", "return_target"]
    )
    test = panel[panel.date >= test_start].dropna(subset=["target", "rv_recent", "return_target"])
    base_features = ["log_var_recent", "neg_return", "mid_return", "time_open", "time_open2"]
    results = []
    for task in ("vol", "return"):
        target = "target" if task == "vol" else "return_target"
        base = test[["date", "symbol", "sector", "label_end"]].assign(
            task=task, horizon=3, target=test[target]
        )
        baseline = test.rv_recent if task == "vol" else 0.0
        results.append(
            base.assign(model="persistence" if task == "vol" else "zero", forecast=baseline)
        )
        for name, features in [
            ("ridge_mid", base_features),
            ("ridge_spread", [*base_features, "log_spread", "age"]),
        ]:
            predicted, _ = fit_predict(train, test, features, task, "ridge")
            results.append(base.assign(model=name, forecast=predicted))
    return pd.concat(results, ignore_index=True), {
        "sessions": len(sessions),
        "train_sessions": train.session.nunique(),
        "test_sessions": test.session.nunique(),
        "rejected_quotes": rejected,
        "input_quotes": len(quotes),
        "usable_training_rows": len(train),
        "test_rows": len(test),
        "median_relative_spread": float(test.spread.median()),
        "limits": "price-only best quotes, no depth or OFI; six-session pilot; forecast interval 15 minutes, no execution simulation",
    }
