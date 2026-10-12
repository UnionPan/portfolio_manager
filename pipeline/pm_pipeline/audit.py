"""What changed in bars_1d between two nightly rewrites.

bars_1d is rewritten every morning so that splits stay applied to the whole history.
Comparing the new table with the one it replaces sorts every difference into a kind:

    added      rows that are new (normally just the latest session)
    removed    rows that disappeared
    adjusted   a symbol's history rescaled by one factor: a split, expected
    revised    other changes within the newest REVISION_WINDOW sessions: late corrections
    restated   other changes to older history: unexpected, and a backtest that already
               read the old values would no longer reproduce

Only `removed` and `restated` call for a person (daily_history raises after saving).
Standard library and pyarrow only, like the rest of the Lambda code.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

PRICES = ("open", "high", "low", "close")
REL_TOL = 1e-9            # differences below this are float noise from re-adjusting
SPLIT_TOL = 1e-6          # one factor across a symbol's rows, to this relative spread
REVISION_WINDOW = 3       # sessions at the end of history where corrections are routine
MAX_LISTED = 20           # symbols named in a summary


def _changed(a: pa.Array, b: pa.Array) -> pa.Array:
    """True where two numeric columns differ by more than float noise (nulls compare equal)."""
    a, b = pc.cast(a, pa.float64()), pc.cast(b, pa.float64())
    diff = pc.abs(pc.subtract(a, b))
    scale = pc.max_element_wise(pc.abs(a), pc.abs(b), pa.scalar(1e-12))
    differs = pc.greater(pc.divide(diff, scale), REL_TOL)
    one_null = pc.xor(pc.is_null(a), pc.is_null(b))
    return pc.or_(pc.fill_null(differs, False), one_null)


def diff_daily(prev: pa.Table, new: pa.Table) -> dict[str, Any]:
    """Classify every difference between two versions of bars_1d (see the module docstring)."""
    key = ["symbol", "date"]
    cols = [*key, *PRICES, "volume"]
    old, cur = prev.select(cols), new.select(cols)
    both = old.join(cur, keys=key, join_type="inner", left_suffix="_o", right_suffix="_n")
    removed = old.join(cur.select(key), keys=key, join_type="left anti")
    added = cur.join(old.select(key), keys=key, join_type="left anti")

    mask = pa.array([False] * both.num_rows, pa.bool_())
    for c in (*PRICES, "volume"):
        mask = pc.or_(mask, _changed(both[f"{c}_o"], both[f"{c}_n"]))
    changed = both.filter(mask).to_pylist()

    sessions = sorted(set(cur.column("date").to_pylist()))
    recent = set(sessions[-REVISION_WINDOW:])
    by_symbol: dict[str, list[dict]] = defaultdict(list)
    for r in changed:
        by_symbol[r["symbol"]].append(r)

    adjusted: dict[str, float] = {}
    revised: dict[str, list[date]] = {}
    restated: dict[str, list[date]] = {}
    for sym, rows in by_symbol.items():
        factor = _one_factor(rows)
        if factor is not None:
            adjusted[sym] = factor
            continue
        for r in rows:
            (revised if r["date"] in recent else restated).setdefault(sym, []).append(r["date"])

    removed_by_symbol: dict[str, int] = defaultdict(int)
    for s in removed.column("symbol").to_pylist():
        removed_by_symbol[s] += 1
    return {
        "rows_before": prev.num_rows, "rows_after": new.num_rows,
        "added": added.num_rows,
        "removed": dict(sorted(removed_by_symbol.items())),
        "adjusted": {s: round(f, 8) for s, f in sorted(adjusted.items())},
        "revised": {s: [d.isoformat() for d in sorted(ds)] for s, ds in sorted(revised.items())},
        "restated": {s: [d.isoformat() for d in sorted(ds)] for s, ds in sorted(restated.items())},
    }


def _one_factor(rows: list[dict]) -> float | None:
    """The single factor every changed price of a symbol was multiplied by (a split), or None."""
    ratios = []
    for r in rows:
        for c in PRICES:
            o, n = r[f"{c}_o"], r[f"{c}_n"]
            if not o or n is None:
                return None
            ratios.append(n / o)
    lo, hi = min(ratios), max(ratios)
    if abs(hi - lo) > SPLIT_TOL * abs(lo) or abs(lo - 1) <= SPLIT_TOL:
        return None
    return (lo + hi) / 2


def needs_attention(diff: dict[str, Any]) -> bool:
    return bool(diff["removed"] or diff["restated"])


def summary(diff: dict[str, Any]) -> str:
    """One line for logs and the alarm."""
    def names(d: dict) -> str:
        items = list(d)[:MAX_LISTED]
        more = f" and {len(d) - len(items)} more" if len(d) > len(items) else ""
        return ", ".join(items) + more

    parts = [f"{diff['added']} rows added"]
    if diff["adjusted"]:
        parts.append(f"split-adjusted: {', '.join(f'{s} x{f:g}' for s, f in diff['adjusted'].items())}")
    if diff["revised"]:
        parts.append(f"recent bars revised: {names(diff['revised'])}")
    if diff["restated"]:
        rows = sum(len(v) for v in diff["restated"].values())
        first = min(d for v in diff["restated"].values() for d in v)
        parts.append(f"HISTORY RESTATED: {rows} rows from {first} in {names(diff['restated'])}")
    if diff["removed"]:
        parts.append(f"ROWS REMOVED: {sum(diff['removed'].values())} in {names(diff['removed'])}")
    return "; ".join(parts)
