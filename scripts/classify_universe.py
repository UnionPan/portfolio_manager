"""Fill pipeline/universe.csv's sector and industry from Robinhood (FactSet's classification).

    python scripts/classify_universe.py            # rewrite the two columns, print what changed
    python scripts/classify_universe.py --dry-run  # only print what would change

Run it after adding names to the universe, and give each new stock a theme by hand
(docs/themes.md). It uses the data pipeline's Robinhood session (SSM /pm/robinhood/oauth,
kept alive by the token keeper), so it needs `aws login`, not a browser login. Read-only on Robinhood's side. Indexes have no classification and stay blank;
a symbol Robinhood doesn't return keeps its current values and is reported.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from pm_pipeline import collectors  # noqa: E402
from pm_pipeline.universe import DEFAULT_PATH  # noqa: E402

COLUMNS = ["symbol", "name", "asset_class", "sector", "industry", "theme", "reason", "history_start"]
BATCH = 10  # get_equity_fundamentals: max 10 symbols per call


def fetch(symbols: list[str]) -> dict[str, tuple[str, str]]:
    """symbol -> (sector, industry) from Robinhood's fundamentals."""
    import boto3
    from pm_pipeline.robinhood import McpClient, TokenStore

    state = TokenStore("/pm/robinhood/oauth", boto3.client("ssm", region_name="us-east-1")).load()
    client = McpClient(state.access_token)
    client.initialize()
    out = {}
    for batch in collectors.chunks(symbols, BATCH):
        for r in client.call_tool("get_equity_fundamentals", {"symbols": batch})["data"].get("results", []):
            if r.get("sector"):
                out[r["symbol"].upper()] = (r["sector"], r.get("industry") or "")
    return out


def classify(rows: list[dict[str, str]], found: dict[str, tuple[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    """The rows with sector and industry from `found` (indexes blank); and the symbols not found."""
    out, missing = [], []
    for r in rows:
        r = {c: r.get(c, "") or "" for c in COLUMNS}
        if r["asset_class"] == "index":
            r["sector"] = r["industry"] = ""
        elif r["symbol"] in found:
            r["sector"], r["industry"] = found[r["symbol"]]
        else:
            missing.append(r["symbol"])
        out.append(r)
    return out, missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    with open(DEFAULT_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    found = fetch([r["symbol"] for r in rows if r["asset_class"] != "index"])
    new, missing = classify(rows, found)
    changed = [(o["symbol"], o.get("sector", ""), n["sector"], n["industry"]) for o, n in zip(rows, new, strict=True)
               if (o.get("sector", ""), o.get("industry", "")) != (n["sector"], n["industry"])]
    for sym, old, sector, industry in changed:
        print(f"{sym:6} {old or '-':28} -> {sector} / {industry}")
    print(f"\n{len(changed)} of {len(rows)} rows change; sectors: "
          + ", ".join(f"{s} {n}" for s, n in Counter(r["sector"] for r in new if r["sector"]).most_common()))
    if missing:
        print(f"not returned by Robinhood (kept as they were): {', '.join(missing)}")
    if not args.dry_run and changed:
        with open(DEFAULT_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(new)
        print(f"wrote {DEFAULT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
