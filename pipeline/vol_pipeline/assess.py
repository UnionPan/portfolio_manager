"""Training-time evaluation of the walk-forward forecasts, and the promotion decision.

    a = assess(wide, panel, models, lag=1, events=earnings_events)
    a.table        # one row per model, averaged over horizons: QLIKE, DM vs EWMA, calibration, sizing, slices
    a.by_horizon   # the same per (horizon, model)
    d = decide(a, winner="har_shrunk", incumbent="har_sector", sanity=[...])
    d.chosen, d.promote, d.reasons
    report_html(a, d, context)   # the run's evaluation.html

`wide` is train.walk_forward_all's output: symbol, date, horizon, target and one
forecast column per model, on the rows where every model has a forecast. One
model serves every horizon, so it is judged on all of them: the average over
horizons decides, and no horizon may be significantly worse than EWMA.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core import voleval as ev

BASELINE = "ewma"


def fmt_p(p: float) -> str:
    """p-values for people: tiny ones read as '< 1e-4' instead of '0'."""
    return "n/a" if p != p else "< 1e-4" if p < 1e-4 else f"{p:.2g}"


@dataclass
class Assessment:
    table: pd.DataFrame                   # index: model; the per-horizon rows averaged, DM on all rows
    by_horizon: pd.DataFrame              # index: (horizon, model)
    dm: dict[tuple[str, str], dict]       # (a, b) -> diebold_mariano(a, b) on all horizons' rows
    by_year: pd.DataFrame                 # index: year, columns: model
    earnings_from: pd.Timestamp | None    # earnings slices cover forecasts from this date
    losses: pd.DataFrame                  # per-row losses, with date and horizon (for further tests)

    @property
    def horizons(self) -> list[int]:
        return sorted(int(h) for h in self.by_horizon.index.get_level_values("horizon").unique())


@dataclass
class Decision:
    chosen: str                           # the configuration to refit and register
    promote: bool
    reasons: list[str] = field(default_factory=list)


def assess(wide: pd.DataFrame, ds: pd.DataFrame, models: list[str], *, lag: int = 0,
           events: pd.DataFrame | None = None) -> Assessment:
    w = wide.reset_index(drop=True)
    if "horizon" not in w.columns:  # a single-horizon backtest
        w = w.assign(horizon=int(ds.attrs.get("horizon", 3)))
    base = ds.drop_duplicates(["symbol", "date"])
    feats = base.set_index(["symbol", "date"])["var_m"]
    first_seen = base.groupby("symbol")["date"].min()
    sessions = np.sort(base["date"].unique())
    reactions, earnings_from = None, None
    if events is not None and len(events):
        reactions = ev.earnings_reaction_sessions(events, sessions)
        earnings_from = pd.Timestamp(events["report_date"].min())

    tables, losses, shares = {}, [], {"regime": [], "young": [], "earn": []}
    for h, part in w.groupby("horizon"):
        part = part.reset_index(drop=True)
        loss = pd.DataFrame({m: ev.qlike_rows(part["target"], part[m]) for m in models})
        dates = part["date"]
        var_m = feats.reindex(pd.MultiIndex.from_frame(part[["symbol", "date"]])).to_numpy()
        regime = ev.regime_labels(dates, pd.Series(var_m)).to_numpy()
        young = ev.young_listing(part["symbol"], dates, first_seen)
        earn = covered = None
        if reactions is not None:
            covered = (dates >= earnings_from).to_numpy()
            earn = np.where(covered, ev.earnings_window(part["symbol"], dates, reactions, sessions, int(h), lag), False)
            shares["earn"].append(earn[covered])
        shares["regime"].append(regime)
        shares["young"].append(young)
        rows = {}
        for m in models:
            row: dict[str, Any] = {"qlike": float(loss[m].mean()), "n": len(part)}
            if m != BASELINE:
                row["dm_p_vs_ewma"] = ev.diebold_mariano(loss[m], loss[BASELINE], dates, horizon=int(h))["p_a_better"]
                row["dm_p_ewma_better"] = ev.diebold_mariano(loss[BASELINE], loss[m], dates, horizon=int(h))["p_a_better"]
            row.update({f"calibration_{k}": v for k, v in ev.mincer_zarnowitz(part["target"], part[m]).items()})
            row.update({f"sizing_{k}": v for k, v in ev.sizing_error(part["target"], part[m]).items()})
            for label in ("calm", "normal", "stressed"):
                row[f"qlike_{label}"] = float(loss.loc[regime == label, m].mean())
            row["qlike_young"] = float(loss.loc[young, m].mean()) if young.any() else np.nan
            if earn is not None:
                row["qlike_earnings"] = float(loss.loc[earn, m].mean()) if earn.any() else np.nan
                row["qlike_no_earnings"] = float(loss.loc[covered & ~earn, m].mean())
                row["earnings_loss_share"] = float(loss.loc[earn, m].sum() / loss.loc[covered, m].sum())
            rows[m] = row
        tables[int(h)] = pd.DataFrame(rows).T
        losses.append(loss.assign(date=dates.to_numpy(), horizon=int(h)))

    by_horizon = pd.concat(tables, names=["horizon", "model"])
    all_losses = pd.concat(losses, ignore_index=True)
    longest = max(tables)
    table = by_horizon.drop(columns=["n", "dm_p_vs_ewma", "dm_p_ewma_better"], errors="ignore").groupby(level="model").mean()
    table = table.loc[models]
    table.insert(1, "n", by_horizon.groupby(level="model")["n"].sum().loc[models])
    dm = {}
    for m in models:
        if m != BASELINE:  # all horizons' rows, averaged per session; HAC lags cover the longest overlap
            dm[(m, BASELINE)] = ev.diebold_mariano(all_losses[m], all_losses[BASELINE], all_losses["date"],
                                                   horizon=longest)
    table["dm_p_vs_ewma"] = [dm[(m, BASELINE)]["p_a_better"] if m != BASELINE else np.nan for m in models]
    table.attrs["shares"] = {
        "calm/normal/stressed": [float(np.mean(np.concatenate(shares["regime"]) == x)) for x in ("calm", "normal", "stressed")],
        "young": float(np.mean(np.concatenate(shares["young"]))),
        "earnings": None if reactions is None else float(np.mean(np.concatenate(shares["earn"])))}
    by_year = all_losses.groupby(pd.to_datetime(all_losses["date"]).dt.year.to_numpy())[models].mean()
    return Assessment(table, by_horizon, dm, by_year, earnings_from, all_losses)


def compare(a: Assessment, first: str, second: str) -> dict:
    """DM test of `first` against `second` on every assessed row (cached)."""
    key = (first, second)
    if key not in a.dm:
        a.dm[key] = ev.diebold_mariano(a.losses[first], a.losses[second], a.losses["date"],
                                       horizon=max(a.horizons))
    return a.dm[key]


def decide(a: Assessment, *, winner: str, incumbent: str | None, sanity: list[str],
           alpha: float = ev.DM_ALPHA) -> Decision:
    """Which configuration to register, and whether it may become champion.

    1. Keep the incumbent configuration unless the winner is significantly
       better (no churn between configurations that differ by noise).
    2. Promote only if the chosen configuration beats EWMA significantly over all horizons,
    3. is not significantly worse than EWMA at any single horizon,
    4. and the refit model passes the sanity checks.
    """
    reasons = []
    chosen = winner
    if incumbent and incumbent != winner and incumbent in a.table.index:
        t = compare(a, winner, incumbent)
        if t["p_a_better"] < alpha:
            reasons.append(f"{winner} beats the incumbent {incumbent} (DM p {fmt_p(t['p_a_better'])})")
        else:
            chosen = incumbent
            reasons.append(f"kept {incumbent}: {winner} is not significantly better (DM p {fmt_p(t['p_a_better'])})")
    p = float(a.table.loc[chosen, "dm_p_vs_ewma"])
    beats = a.table.loc[chosen, "qlike"] < a.table.loc[BASELINE, "qlike"] and p < alpha
    reasons.append(f"{chosen} vs EWMA: QLIKE {a.table.loc[chosen, 'qlike']:.4f} vs "
                   f"{a.table.loc[BASELINE, 'qlike']:.4f}, DM p {fmt_p(p)}"
                   + ("" if beats else f" (needs p < {alpha})"))
    worse = [int(h) for (h, m), p_worse in a.by_horizon["dm_p_ewma_better"].items()
             if m == chosen and p_worse < alpha]
    if worse:
        reasons.append(f"EWMA is significantly better at H = {', '.join(map(str, worse))}")
    reasons += [f"sanity: {s}" for s in sanity]
    return Decision(chosen, bool(beats and not worse and not sanity), reasons)


# ---------------------------------------------------------------------- #
# Report
# ---------------------------------------------------------------------- #

_CSS = """
body{font:14px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#2a2620;background:#f6f0e2;max-width:1000px;margin:24px auto;padding:0 16px}
h1{font:600 22px Georgia,serif} h2{font:600 15px Georgia,serif;color:#a4502b;border-bottom:1px solid #c9b896;padding-bottom:4px;margin-top:28px}
table{border-collapse:collapse;font:12.5px ui-monospace,Menlo,monospace;margin:8px 0}
th,td{padding:4px 9px;border-bottom:1px solid #d9cba9;text-align:right} th:first-child,td:first-child{text-align:left}
th{color:#6f6353;font-weight:600} .good{color:#3f7a3a;font-weight:600} .bad{color:#a23a23;font-weight:600}
.note{color:#6f6353;font-size:12.5px} .box{background:#efe5cf;border-left:3px solid #bb8a23;padding:8px 12px}
"""


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, float | np.floating):
        return f"{v:.{digits}g}" if abs(v) < 1e-3 else f"{v:.{digits}f}"
    return html.escape(str(v))


def _table(df: pd.DataFrame, best_low: set[str] = frozenset(), digits: int = 4, row_best: bool = False) -> str:
    """HTML table; highlights the lowest value per column in `best_low` (or per row)."""
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or "", *df.columns])
    body = []
    for idx, row in df.iterrows():
        cells = []
        for c, v in row.items():
            cls = ""
            best = row.min() if row_best else (df[c].min() if c in best_low else None)
            if best is not None and pd.notna(v) and v == best:
                cls = ' class="good"'
            cells.append(f"<td{cls}>{_fmt(v, digits)}</td>")
        body.append(f"<tr><td>{html.escape(str(idx))}</td>{''.join(cells)}</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def report_html(a: Assessment, d: Decision, context: dict[str, Any]) -> str:
    t = a.table
    main = t[["qlike", "dm_p_vs_ewma", "calibration_slope", "calibration_r2", "calibration_mean_ratio",
              "sizing_rms_log", "sizing_breach_rate"]].rename(columns={
        "qlike": "QLIKE", "dm_p_vs_ewma": "DM p vs EWMA", "calibration_slope": "MZ slope",
        "calibration_r2": "MZ R²", "calibration_mean_ratio": "realized/forecast",
        "sizing_rms_log": "sizing miss (rms log)", "sizing_breach_rate": f"breach ≥{ev.BREACH}x"})
    main.index.name = "model"
    main["DM p vs EWMA"] = [fmt_p(v) if pd.notna(v) else "—" for v in main["DM p vs EWMA"]]
    slice_cols = [c for c in ["qlike_calm", "qlike_normal", "qlike_stressed", "qlike_young",
                              "qlike_earnings", "qlike_no_earnings", "earnings_loss_share"] if c in t]
    slices = t[slice_cols].rename(columns=lambda c: c.removeprefix("qlike_").replace("_", " "))
    slices.index.name = "model"
    years = a.by_year.copy()
    years.index.name = "year"
    per_h = a.by_horizon["qlike"].unstack("model")[list(t.index)]
    per_h.index = [f"H = {h}" for h in per_h.index]
    per_h.index.name = "horizon"
    dm_h = a.by_horizon["dm_p_vs_ewma"].dropna().unstack("model")
    dm_h.index = [f"H = {h}" for h in dm_h.index]
    dm_h.index.name = "horizon"
    dm_h = dm_h.map(fmt_p)
    shares = t.attrs.get("shares", {})
    verdict = ("<span class='good'>promoted to @champion</span>" if d.promote
               else "<span class='bad'>not promoted</span>")
    ctx = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in context.items())
    earn_note = (f"Earnings slices cover forecasts from {a.earnings_from.date()} (the earnings calendar's start); "
                 f"{shares.get('earnings', 0):.1%} of those windows contain an earnings reaction."
                 if a.earnings_from is not None else "No earnings calendar was available.")
    regime_share = ", ".join(f"{x:.0%}" for x in shares.get("calm/normal/stressed", []))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Vol model evaluation</title>
<style>{_CSS}</style></head><body>
<h1>Vol model evaluation · H = {html.escape(", ".join(map(str, a.horizons)))} sessions · {html.escape(str(context.get("data_end", "")))}</h1>
<div class="box"><b>Decision:</b> register <b>{html.escape(d.chosen)}</b>, {verdict}.<ul>
{''.join(f"<li>{html.escape(r)}</li>" for r in d.reasons)}</ul></div>
<table>{ctx}</table>
<h2>Out-of-sample scores, averaged over horizons (purged walk-forward, identical rows)</h2>
{_table(main, best_low={"QLIKE", "sizing miss (rms log)", f"breach ≥{ev.BREACH}x"})}
<p class="note">QLIKE: 0 is perfect, lower is better. DM p: one-sided Diebold-Mariano p-value that the model
beats EWMA (all horizons' losses averaged per session, Newey-West errors for targets overlapping up to {max(a.horizons)} sessions). MZ: regression of
log realized on log forecast; slope 1 is calibrated. realized/forecast: 1 means unbiased in variance.
Sizing miss: typical log gap between realized and forecast vol if positions were sized to the forecast;
breach: share of windows whose realized vol exceeded the forecast by {ev.BREACH}x or more.</p>
<h2>QLIKE per horizon</h2>
{_table(per_h, row_best=True)}
<p class="note">DM p vs EWMA per horizon (one-sided, the model better):</p>
{_table(dm_h)}
<h2>Where the loss comes from</h2>
{_table(slices, best_low=set(slices.columns) - {"earnings loss share"})}
<p class="note">Regimes are terciles of the market-wide monthly vol level at forecast time
(calm / normal / stressed shares of rows: {regime_share}). Young: symbols with under a year of history
({shares.get("young", 0):.1%} of rows). {earn_note}</p>
<h2>QLIKE by year</h2>
{_table(years, row_best=True)}
</body></html>"""
