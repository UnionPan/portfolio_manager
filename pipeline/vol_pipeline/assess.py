"""Training-time evaluation of the walk-forward forecasts, and the promotion decision.

    a = assess(wide, ds, models, horizon=3, events=earnings_events)
    a.table        # one row per model: QLIKE, DM vs EWMA, calibration, sizing, slices
    d = decide(a, winner="har_shrunk", incumbent="har_sector", sanity=[...])
    d.chosen, d.promote, d.reasons
    report_html(a, d, context)   # the run's evaluation.html

`wide` is train.walk_forward_all's output: symbol, date, target and one
forecast column per model, on the rows where every model has a forecast.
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
    table: pd.DataFrame                   # index: model
    dm: dict[tuple[str, str], dict]       # (a, b) -> diebold_mariano(a, b)
    by_year: pd.DataFrame                 # index: year, columns: model
    earnings_from: pd.Timestamp | None    # earnings slices cover forecasts from this date
    losses: pd.DataFrame                  # per-row losses (for further tests)


@dataclass
class Decision:
    chosen: str                           # the configuration to refit and register
    promote: bool
    reasons: list[str] = field(default_factory=list)


def assess(wide: pd.DataFrame, ds: pd.DataFrame, models: list[str], *, horizon: int = 3, lag: int = 0,
           events: pd.DataFrame | None = None) -> Assessment:
    w = wide.reset_index(drop=True)
    losses = pd.DataFrame({m: ev.qlike_rows(w["target"], w[m]) for m in models})
    dates = w["date"]

    feats = ds.set_index(["symbol", "date"])["var_m"]
    var_m = feats.reindex(pd.MultiIndex.from_frame(w[["symbol", "date"]])).to_numpy()
    regime = ev.regime_labels(dates, pd.Series(var_m)).to_numpy()
    young = ev.young_listing(w["symbol"], dates, ds.groupby("symbol")["date"].min())
    earn, earnings_from = None, None
    if events is not None and len(events):
        sessions = np.sort(ds["date"].unique())
        reactions = ev.earnings_reaction_sessions(events, sessions)
        earnings_from = pd.Timestamp(events["report_date"].min())
        covered = (dates >= earnings_from).to_numpy()
        earn = np.where(covered, ev.earnings_window(w["symbol"], dates, reactions, sessions, horizon, lag), False)

    rows, dm = {}, {}
    for m in models:
        row: dict[str, Any] = {"qlike": float(losses[m].mean()), "n": len(w)}
        if m != BASELINE:
            dm[(m, BASELINE)] = ev.diebold_mariano(losses[m], losses[BASELINE], dates, horizon=horizon)
            row["dm_p_vs_ewma"] = dm[(m, BASELINE)]["p_a_better"]
        row.update({f"calibration_{k}": v for k, v in ev.mincer_zarnowitz(w["target"], w[m]).items()})
        row.update({f"sizing_{k}": v for k, v in ev.sizing_error(w["target"], w[m]).items()})
        for label in ("calm", "normal", "stressed"):
            row[f"qlike_{label}"] = float(losses.loc[regime == label, m].mean())
        row["qlike_young"] = float(losses.loc[young, m].mean()) if young.any() else np.nan
        if earn is not None:
            covered = (dates >= earnings_from).to_numpy()
            row["qlike_earnings"] = float(losses.loc[earn, m].mean()) if earn.any() else np.nan
            row["qlike_no_earnings"] = float(losses.loc[covered & ~earn, m].mean())
            row["earnings_loss_share"] = float(losses.loc[earn, m].sum() / losses.loc[covered, m].sum())
        rows[m] = row
    table = pd.DataFrame(rows).T
    table.attrs["shares"] = {"calm/normal/stressed": [float(np.mean(regime == x)) for x in ("calm", "normal", "stressed")],
                             "young": float(np.mean(young)),
                             "earnings": None if earn is None else float(earn[(dates >= earnings_from).to_numpy()].mean())}
    by_year = losses.groupby(dates.dt.year.to_numpy()).mean()
    return Assessment(table, dm, by_year, earnings_from, losses.assign(date=dates.to_numpy()))


def compare(a: Assessment, first: str, second: str, horizon: int = 3) -> dict:
    """DM test of `first` against `second` on the assessed rows (cached)."""
    key = (first, second)
    if key not in a.dm:
        a.dm[key] = ev.diebold_mariano(a.losses[first], a.losses[second], a.losses["date"], horizon=horizon)
    return a.dm[key]


def decide(a: Assessment, *, winner: str, incumbent: str | None, sanity: list[str],
           alpha: float = ev.DM_ALPHA) -> Decision:
    """Which configuration to register, and whether it may become champion.

    1. Keep the incumbent configuration unless the winner is significantly
       better (no churn between configurations that differ by noise).
    2. Promote only if the chosen configuration beats EWMA significantly...
    3. ...and the refit model passes the sanity checks.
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
    reasons += [f"sanity: {s}" for s in sanity]
    return Decision(chosen, bool(beats and not sanity), reasons)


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
<h1>Vol model evaluation · H = {html.escape(str(context.get("horizon", "?")))} sessions · {html.escape(str(context.get("data_end", "")))}</h1>
<div class="box"><b>Decision:</b> register <b>{html.escape(d.chosen)}</b>, {verdict}.<ul>
{''.join(f"<li>{html.escape(r)}</li>" for r in d.reasons)}</ul></div>
<table>{ctx}</table>
<h2>Out-of-sample scores (purged walk-forward, identical rows)</h2>
{_table(main, best_low={"QLIKE", "sizing miss (rms log)", f"breach ≥{ev.BREACH}x"})}
<p class="note">QLIKE: 0 is perfect, lower is better. DM p: one-sided Diebold-Mariano p-value that the model
beats EWMA (per-session averages, Newey-West errors for the overlapping {context.get("horizon", "multi")}-session targets). MZ: regression of
log realized on log forecast; slope 1 is calibrated. realized/forecast: 1 means unbiased in variance.
Sizing miss: typical log gap between realized and forecast vol if positions were sized to the forecast;
breach: share of windows whose realized vol exceeded the forecast by {ev.BREACH}x or more.</p>
<h2>Where the loss comes from</h2>
{_table(slices, best_low=set(slices.columns) - {"earnings loss share"})}
<p class="note">Regimes are terciles of the market-wide monthly vol level at forecast time
(calm / normal / stressed shares of rows: {regime_share}). Young: symbols with under a year of history
({shares.get("young", 0):.1%} of rows). {earn_note}</p>
<h2>QLIKE by year</h2>
{_table(years, row_best=True)}
</body></html>"""
