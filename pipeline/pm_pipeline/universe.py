"""The collection universe: `pipeline/universe.csv`, versioned in git.

Columns: symbol, name, asset_class (stock | etf | index), sector, industry, theme, reason, history_start.
sector and industry are FactSet's classification as Robinhood reports it (20 sectors, about
130 industries), filled in by scripts/classify_universe.py, never typed by hand; funds are
"Miscellaneous / Investment Trusts Or Mutual Funds", indexes have none.
theme is the curated grouping the dashboard shows (docs/themes.md: one per stock, each defined
by where most of the company's revenue comes from); ETFs are "ETFs", indexes have none.
history_start (YYYY-MM-DD, usually blank) is the first session the symbol traded as the
company it is today; earlier bars are ignored by the models. It is set for SPACs: before
the merger the ticker was a cash trust pinned near $10, not the company.
Rule of thumb: add names freely, but do not delete a name you have collected;
set it aside in your research instead, so its history keeps no gaps.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ASSET_CLASSES = ("stock", "etf", "index")
# Bundled at the root of the Lambda asset, next to the pm_pipeline package.
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "universe.csv"


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    asset_class: str
    sector: str
    reason: str
    history_start: date | None = None
    industry: str = ""
    theme: str = ""


def load_universe(path: str | Path = DEFAULT_PATH) -> list[Instrument]:
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("symbol", "").strip()]
    out: list[Instrument] = []
    seen: set[str] = set()
    for r in rows:
        inst = Instrument(
            symbol=r["symbol"].strip().upper(),
            name=r.get("name", "").strip(),
            asset_class=r["asset_class"].strip().lower(),
            sector=r.get("sector", "").strip(),
            industry=(r.get("industry") or "").strip(),
            theme=(r.get("theme") or "").strip(),
            reason=r.get("reason", "").strip(),
            history_start=date.fromisoformat(r["history_start"].strip()) if (r.get("history_start") or "").strip()
            else None,
        )
        if inst.asset_class not in ASSET_CLASSES:
            raise ValueError(f"{inst.symbol}: asset_class must be one of {ASSET_CLASSES}")
        if inst.symbol in seen:
            raise ValueError(f"duplicate symbol in universe: {inst.symbol}")
        seen.add(inst.symbol)
        out.append(inst)
    return out


def tradable_symbols(universe: list[Instrument]) -> list[str]:
    """Stocks and ETFs (anything with quotes and equity bars)."""
    return [i.symbol for i in universe if i.asset_class in ("stock", "etf")]


def index_symbols(universe: list[Instrument]) -> list[str]:
    return [i.symbol for i in universe if i.asset_class == "index"]
