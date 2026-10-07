"""Plain-language reasons for every name in a decision (docs/portfolio-engine.md, success criterion 2).

Buying a little of name i at the current weights w⁻ changes the objective by

    gain_i = μ_i - gamma (Σ w⁻)_i        per unit of weight

(its expected return in excess of cash, minus the risk it adds), before the
half-spread s_i it costs to trade. A trade in the direction of its own gain that
beats the spread is explained by that gain, and by which side drives it: the
view (μ) or risk. A trade against its own gain is forced by a limit (a per-name
cap, the budget, gross or net exposure) or by the other trades: the risk term
at the target, gamma (Σ w)_i, differs from its value at w⁻: selling a name whose
risk the other trades raised offsets them, buying one whose risk they lowered
diversifies the book.
"""

from __future__ import annotations

import pandas as pd

TOL = 5e-4          # trades smaller than 0.05% of the account count as no trade


def _pct(x: float) -> str:
    """A signed return, e.g. +0.24%."""
    return f"{x * 100:+.2f}%"


def _size(x: float) -> str:
    """An unsigned amount (risk, cost), e.g. 0.12%."""
    return f"{abs(x) * 100:.2f}%"


def _forced(limits: list[str], prev: float, target: float) -> str | None:
    """A portfolio-level limit that explains a trade against its own gain, in words."""
    if any(b.startswith("fully") for b in limits):
        return "keeps the book fully invested after the other trades"
    gross = next((b for b in limits if b.startswith("gross")), None)
    if gross and abs(target) < abs(prev):                 # only cutting exposure frees gross
        return f"makes room under the {gross.removeprefix('gross <= ')} gross limit"
    net = next((b for b in limits if b.startswith("net")), None)
    if net:
        return f"keeps net exposure at its limit ({net.removeprefix('net ')})"
    return None


def _blocked(limits: list[str]) -> str:
    if any(b.startswith("fully") for b in limits):
        return "the book must stay fully invested"
    gross = next((b for b in limits if b.startswith("gross")), None)
    if gross:
        return f"gross is at its {gross.removeprefix('gross <= ')} limit"
    net = next((b for b in limits if b.startswith("net")), None)
    return f"net exposure is at its limit ({net.removeprefix('net ')})" if net else "the limits leave no room"


def _verb(prev: float, target: float) -> str:
    if abs(prev) < TOL:
        return "open long" if target > 0 else "open short"
    if abs(target) < TOL:
        return "close long" if prev > 0 else "cover short"
    if prev * target < 0:
        return "flip to long" if target > 0 else "flip to short"
    if prev > 0:
        return "add" if target > prev else "trim"
    return "add to short" if target < prev else "reduce short"


def _driver(mu: float, risk_prev: float, trade: float, horizon: int, zero_view: bool) -> str:
    """Why the gain points the way it does: view, risk, or both."""
    window = f"over {horizon} session{'' if horizon == 1 else 's'}"
    risk_part = -risk_prev                       # the risk term's contribution to the gain
    if zero_view or abs(mu) < 0.1 * abs(risk_part):
        return "lowers portfolio risk"
    if (mu > 0) == (trade > 0) and (risk_part > 0) == (trade > 0):
        return f"expected return ({_pct(mu)} {window}) and lower risk both favor it"
    if (mu > 0) == (trade > 0):
        return f"expected return ({_pct(mu)} {window}) outweighs the risk it adds ({_size(risk_part)})"
    return f"lowers risk ({_size(risk_part)}) by more than the expected return it gives up ({_size(mu)})"


def reasons(table: pd.DataFrame, *, cap: float, binding: list[str], horizon: int,
            zero_view: bool = False, dropped: dict[str, list[str]] | None = None) -> pd.Series:
    """One sentence per row of Decision.table() (needs prev, target, trade, frozen, mu,
    risk, risk_prev, gain, spread, borrow_rate). `dropped` (Inputs.dropped: reason -> symbols)
    says why a frozen name could not be optimized; otherwise it was outside the universe."""
    why_dropped = {sym: why for why, syms in (dropped or {}).items() for sym in syms}
    limits = [b for b in binding if b.startswith(("gross", "net", "fully"))]
    out = {}
    for name, r in table.iterrows():
        prev, target, trade = float(r["prev"]), float(r["target"]), float(r["trade"])
        if bool(r.get("frozen", False)):
            out[name] = f"kept as is: {why_dropped.get(name, 'outside the chosen universe')}"
            continue
        if pd.isna(r.get("gain")):
            out[name] = ""
            continue
        mu, risk_prev, gain = float(r["mu"]), float(r["risk_prev"]), float(r["gain"])
        # cost per unit of weight of moving the way the gain points: the spread, plus borrow when shorting
        shorting = gain < 0 and target <= TOL
        hurdle = float(r["spread"]) + (float(r["borrow_rate"]) * horizon / 252 if shorting else 0.0)
        at_cap = abs(target) >= cap - TOL
        if abs(trade) < TOL:
            if at_cap:
                out[name] = f"held at the {cap:.0%} limit"
            elif abs(gain) <= max(hurdle, 1e-6):
                out[name] = ("hold: already where the model wants it" if abs(gain) < 1e-6 else
                             f"hold: the gain from trading ({_size(gain)}) does not cover the cost ({_size(hurdle)})")
            else:
                want = "buy" if gain > 0 else "sell"
                out[name] = f"hold: would {want} ({_size(gain)} gain), but {_blocked(limits)}"
            continue
        verb = _verb(prev, target)
        own = (gain > 0) == (trade > 0) and abs(gain) > hurdle
        stop = f", stopping at the {cap:.0%} limit" if at_cap else ""
        shift = float(r["risk"]) - risk_prev            # what the other trades did to this name's risk term
        if at_cap and prev * target > 0 and abs(prev) > cap + TOL:
            out[name] = f"{verb} to the {cap:.0%} limit"
        elif own:
            out[name] = f"{verb}: {_driver(mu, risk_prev, trade, horizon, zero_view)}{stop}"
        elif (forced := _forced(limits, prev, target)) is not None:
            out[name] = f"{verb}: {forced}{stop}"
        elif trade < 0 < shift:
            out[name] = f"{verb}: offsets the risk the other trades add{stop}"
        elif trade > 0 > shift:
            out[name] = f"{verb}: diversifies the book after the other trades{stop}"
        else:
            out[name] = f"{verb}: rebalances risk after the other trades{stop}"
    return pd.Series(out, dtype=object, name="reason")
