"""The collection universe: `pipeline/universe.csv`, versioned in git.

Columns: symbol, name, asset_class (stock | etf | index), sector, reason.
Rule of thumb: add names freely, but do not delete a name you have collected;
set it aside in your research instead, so its history keeps no gaps.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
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
            reason=r.get("reason", "").strip(),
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
