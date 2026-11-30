"""Refresh positions.csv from your Robinhood account.

Usage:
    python scripts/refresh_positions.py            # write to default path
    python scripts/refresh_positions.py --dry-run  # show what would change, don't write
    python scripts/refresh_positions.py --backup   # save the old csv to .bak first
    python scripts/refresh_positions.py --force    # ignore cached token, re-auth

Prerequisites:
    - RH_USERNAME and RH_PASSWORD set in .env
    - First run will prompt for MFA. Subsequent runs reuse the cached token.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

# Make `core` importable when running as a script from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.broker import RobinhoodClient


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh positions.csv from Robinhood")
    parser.add_argument("--path", type=Path, default=None,
                        help="Output path (default: data/positions/positions.csv)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print holdings, don't write the CSV")
    parser.add_argument("--backup", action="store_true",
                        help="Save existing positions.csv to positions.csv.bak before overwriting")
    parser.add_argument("--force", action="store_true",
                        help="Wipe cached auth token and re-authenticate from scratch")
    args = parser.parse_args()

    client = RobinhoodClient()
    client.login(force=args.force)

    holdings = client.get_holdings()
    cash = client.reconciled_cash()
    options = client.option_holdings()
    profile_cash = client.get_cash()

    shares = options["quantity"] * options["multiplier"]
    print(f"\n  {len(holdings)} positions, ${cash:,.2f} cash, {len(options)} options: "
          f"${(shares * options['mark']).sum():,.2f} at Robinhood's marks, moving like "
          f"${(shares * options['delta'] * options['price']).sum():,.2f} of stock")
    if abs(cash - profile_cash) >= 0.01:
        print(f"  (the account profile's cash is ${profile_cash:,.2f}: it leaves out unsettled sales and short-sale "
              f"proceeds. positions.csv uses ${cash:,.2f}, Robinhood's own split, so that positions + options + cash "
              f"equal the account value)")
    unknown = holdings.loc[holdings["cost_basis"].isna(), "ticker"].tolist() if len(holdings) else []
    if unknown:
        print(f"  No cost basis for {', '.join(unknown)}: Robinhood reports none for shorts and the order history "
              f"doesn't account for every share (a transfer or split?), so their unrealized P&L shows as -")
    print()
    if not holdings.empty:
        with_pct = holdings.copy()
        with_pct["equity_pct"] = with_pct["equity_pct"].map(lambda x: f"{x:.2f}%")
        with_pct["unrealized_pnl_pct"] = with_pct["unrealized_pnl_pct"].map(lambda x: "-" if pd.isna(x) else f"{x:+.2%}")
        with_pct["cost_basis"] = with_pct["cost_basis"].map(lambda x: "-" if pd.isna(x) else f"${x:,.2f}")
        with_pct["last_price"] = with_pct["last_price"].map(lambda x: f"${x:,.2f}")
        with_pct["market_value"] = with_pct["market_value"].map(lambda x: f"${x:,.2f}")
        with_pct["unrealized_pnl"] = with_pct["unrealized_pnl"].map(lambda x: "-" if pd.isna(x) else f"${x:+,.2f}")
        print(with_pct.to_string(index=False))
        print()

    if args.dry_run:
        print("(dry-run: nothing written)")
        return 0

    target = args.path or (
        Path(__file__).resolve().parent.parent / "data" / "positions" / "positions.csv"
    )
    if args.backup and target.exists():
        bak = target.with_suffix(target.suffix + ".bak")
        shutil.copy2(target, bak)
        print(f"  backup: {bak}")

    written = client.refresh_positions_csv(path=target)
    print(f"  wrote: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
