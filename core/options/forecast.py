"""Variance over an option's life, the forecast's own errors, and the shock detector.

    panel = build_panel(daily, implied, horizon=21)    # per symbol and session; VIX/VXN for SPY/QQQ
    preds = walk_forward(panel, "har_iv", start="2017-03-01")
    scores({"har": a, "har_iv": b}, panel)             # QLIKE overall, on shock days, in stress windows
    z = errors(panel, preds)                           # realized returns in units of the forecast vol
    quantiles(z, dates)                                # their distribution as known on each date
    shock(panel)                                       # CUSUM of realized-variance surprises

Two models, both log-linear regressions on the target variance with the smearing factor that
undoes the log's bias, fit per symbol (core.volmodels' HAR):

    har      log var_d, var_w, var_m (Corsi 2009): the vol pipeline's model
    har_iv   + log implied variance (VIX or VXN, scaled to the horizon)

HAR only looks back, so it trails every vol shock: in October 2026 its 21-session forecasts for
the chip names rose from 58% to 65% while realized vol went from 57% to 114%. Implied vol moves
first, and adding it is what fixes most of the miss (docs/options.md has the evaluation, and the
regime models that were tested and dropped because they added nothing on top of it).

The shock detector is an upper CUSUM of daily surprises, log(realized variance / its EWMA through
the day before), the EWMA's mean age one quarter (BASELINE sessions, three option lives): it
builds while realized vol keeps running above its quarterly level and decays once vol rolls over.
At or above SHOCK it marks a vol regime on the way up, the time not to sell premium. (A fast
EWMA, mean age 17 sessions, forgives a slow build-up and helped only in 2018-2021.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core import voleval as ve
from core import volmodels as vm
from core.options.data import IMPLIED, RATE

TRADING_DAYS = 252
HORIZON = 21
MODELS = {"har": ("var_d", "var_w", "var_m"), "har_iv": ("var_d", "var_w", "var_m", "iv_var")}
LABELS = {"har": "HAR (the vol pipeline's model)", "har_iv": "HAR + implied vol"}
SHOCK = 4.0
BASELINE = 63                                 # sessions: the shock detector's EWMA mean age
LEVELS = (np.arange(200) + 0.5) / 200          # the quantiles that represent an error distribution
STRESS_WINDOWS = {   # named market stress episodes, for scoring only (never a model input)
    "2018 Volmageddon": ("2018-01-29", "2018-04-06"),
    "2020 Covid crash": ("2020-02-20", "2020-04-30"),
    "2022 bear market": ("2022-01-03", "2022-10-31"),
    "2024 yen unwind": ("2024-07-16", "2024-08-30"),
    "2025 tariff shock": ("2025-03-10", "2025-05-09"),
    "2026 chip crash": ("2026-10-01", "2026-11-27"),
}


def build_panel(daily: pd.DataFrame, implied: pd.DataFrame | None = None, *, horizon: int = HORIZON) -> pd.DataFrame:
    """Per symbol and session: close, the HAR features, the target (variance over the next
    `horizon` sessions), and, for symbols with an implied-vol index (data.IMPLIED), iv and
    iv_var (its variance over the horizon) and the rate. `implied` is data.implied_indices()."""
    imp = implied.set_index("date") if implied is not None else None
    parts = []
    for symbol, bars in daily.groupby("symbol", sort=True):
        ds = vm.har_features(vm.daily_variance(bars), horizon)
        if imp is not None and symbol in IMPLIED:
            iv = imp[IMPLIED[symbol][0]].reindex(ds["date"]).ffill().to_numpy() / 100.0
            rate = imp[RATE].reindex(ds["date"]).ffill().to_numpy() / 100.0
        else:
            iv = rate = np.full(len(ds), np.nan)
        parts.append(ds.assign(iv=iv, iv_var=iv ** 2 * horizon / TRADING_DAYS, rate=rate))
    panel = pd.concat(parts, ignore_index=True)
    panel.attrs = {"horizon": horizon}
    return panel


def _design(df: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    logs = [np.log(np.maximum(df[f].to_numpy(dtype=float), vm.VAR_FLOOR)) for f in features]
    return np.column_stack([np.ones(len(df)), *logs])


def fit(train: pd.DataFrame, model: str) -> tuple[np.ndarray, float]:
    """(beta, smearing factor) of the log-linear regression."""
    x = _design(train, MODELS[model])
    y = np.log(np.maximum(train["target"].to_numpy(dtype=float), vm.VAR_FLOOR))
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return beta, float(np.mean(np.exp(y - x @ beta)))


def predict(beta: np.ndarray, smear: float, df: pd.DataFrame, model: str) -> np.ndarray:
    return np.exp(_design(df, MODELS[model]) @ beta) * smear


def walk_forward(panel: pd.DataFrame, model: str, start: str, *, step: int = 21, min_train: int = 250) -> pd.DataFrame:
    """symbol, date, target, forecast: out-of-sample from `start` on, refit every `step` sessions
    on the rows whose target window ended before the block (the vol models' purge)."""
    horizon = panel.attrs.get("horizon", HORIZON)
    need = ["target", *MODELS[model]]
    out = []
    for _, g in panel.groupby("symbol", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        ok = g[list(MODELS[model])].notna().all(axis=1).to_numpy()
        labeled = g.dropna(subset=need).index.to_numpy()
        first = int(np.searchsorted(g["date"].to_numpy(), np.datetime64(pd.Timestamp(start))))
        for i in range(first, len(g), step):
            test = np.arange(i, min(i + step, len(g)))
            test = test[ok[test]]
            train = labeled[labeled + horizon < i]
            if len(test) == 0 or len(train) < min_train:
                continue
            beta, smear = fit(g.loc[train], model)
            out.append(g.loc[test, ["symbol", "date", "target"]].assign(forecast=predict(beta, smear, g.loc[test], model)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["symbol", "date", "target", "forecast"])


def latest(panel: pd.DataFrame, model: str) -> pd.DataFrame:
    """symbol, date, forecast at each symbol's last session, the model fit on all labeled rows."""
    out = []
    for _, g in panel.groupby("symbol", sort=True):
        train = g.dropna(subset=["target", *MODELS[model]])
        last = g.dropna(subset=list(MODELS[model])).tail(1)
        if len(train) < 250 or last.empty:
            continue
        beta, smear = fit(train, model)
        out.append(last[["symbol", "date"]].assign(forecast=predict(beta, smear, last, model)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["symbol", "date", "forecast"])


def episodes(dates: pd.Series) -> np.ndarray:
    """The named stress window each date falls in, or None."""
    d = pd.to_datetime(pd.Series(dates)).to_numpy()
    label = np.full(len(d), None, dtype=object)
    for name, (a, b) in STRESS_WINDOWS.items():
        label[(d >= np.datetime64(a)) & (d <= np.datetime64(b))] = name
    return label


def scores(preds: dict[str, pd.DataFrame], panel: pd.DataFrame, *, baseline: str = "har") -> pd.DataFrame:
    """QLIKE per model on the rows every model forecast: overall, on vol-shock rows (the next
    window's variance more than double the trailing month's), in each stress window; and the
    Diebold-Mariano p-value that the model beats `baseline`."""
    horizon = panel.attrs.get("horizon", HORIZON)
    key = ["symbol", "date"]
    common = None
    for p in preds.values():
        idx = p.dropna(subset=["forecast", "target"]).set_index(key).index
        common = idx if common is None else common.intersection(idx)
    base = panel.set_index(key).loc[common]
    shock_rows = (base["target"] / (base["var_m"] * horizon) > 2).to_numpy()
    window = episodes(base.index.get_level_values("date"))
    dates = base.index.get_level_values("date")
    loss = {n: ve.qlike_rows(p.set_index(key).loc[common, "target"], p.set_index(key).loc[common, "forecast"])
            for n, p in preds.items()}
    rows = []
    for name, lo in loss.items():
        row = {"model": name, "qlike": lo.mean(), "qlike_shock": lo[shock_rows].mean(), "n": len(lo)}
        if name != baseline:
            row["dm_p"] = ve.diebold_mariano(lo, loss[baseline], dates, horizon=horizon)["p_a_better"]
        for w in STRESS_WINDOWS:
            sel = window == w
            row[w] = lo[sel].mean() if sel.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def errors(panel: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """symbol, date, known, z: the log return over each forecast's window in units of the
    forecast vol, and the session it became known (the window's last). Their distribution is
    what the forecast gets wrong: fat tails and a left skew a lognormal would miss."""
    horizon = panel.attrs.get("horizon", HORIZON)
    out = []
    for _, g in panel.groupby("symbol", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        ahead = np.log(g["close"].shift(-horizon) / g["close"])
        known = g["date"].shift(-horizon)
        f = g[["date"]].assign(ahead=ahead, known=known).merge(preds[preds["symbol"] == g["symbol"].iloc[0]][["date", "forecast"]],
                                                                on="date", how="inner")
        out.append(pd.DataFrame({"symbol": g["symbol"].iloc[0], "date": f["date"], "known": f["known"],
                                 "z": f["ahead"] / np.sqrt(f["forecast"])}).dropna())
    return pd.concat(out, ignore_index=True)


def quantiles(z: pd.DataFrame, dates: pd.DatetimeIndex | pd.Series, *, min_obs: int = 250) -> np.ndarray:
    """(len(dates), len(LEVELS)): the quantiles of every error known before each date (NaN rows
    until `min_obs` are), recentred to mean zero so that only the forecast vol and the shape
    of the errors, not the past drift, enter a strategy's expected P&L."""
    z = z.sort_values("known")
    known, values = z["known"].to_numpy(), z["z"].to_numpy()
    out = np.full((len(dates), len(LEVELS)), np.nan)
    for i, d in enumerate(pd.DatetimeIndex(dates).to_numpy()):
        n = int(np.searchsorted(known, d))
        if n >= min_obs:
            v = values[:n]
            out[i] = np.quantile(v - v.mean(), LEVELS)
    return out


def cusum(surprise: np.ndarray, *, k: float = 0.5, window: int = 252, min_obs: int = 60) -> np.ndarray:
    """Upper CUSUM C_t = max(0, C_{t-1} + z_t - k) of surprises standardized by their trailing
    `window` mean and sd through the day before (causal)."""
    s = np.asarray(surprise, dtype=float)
    out = np.full(len(s), np.nan)
    c = 0.0
    for t in range(len(s)):
        past = s[max(0, t - window):t]
        past = past[~np.isnan(past)]
        if len(past) < min_obs:
            continue
        if not np.isnan(s[t]):
            sd = past.std()
            c = max(0.0, c + ((s[t] - past.mean()) / sd if sd > 0 else 0.0) - k)
        out[t] = c
    return out


def shock(panel: pd.DataFrame) -> pd.DataFrame:
    """symbol, date, cusum: the detector on each symbol's daily variance (SHOCK = alarm)."""
    out = []
    for symbol, g in panel.groupby("symbol", sort=True):
        g = g.sort_values("date")
        ewma = g["var"].ewm(alpha=1 / BASELINE, adjust=False).mean().shift(1)
        surprise = np.log(np.maximum(g["var"], vm.VAR_FLOOR) / ewma).to_numpy()
        out.append(pd.DataFrame({"symbol": symbol, "date": g["date"].to_numpy(), "cusum": cusum(surprise)}))
    return pd.concat(out, ignore_index=True)
