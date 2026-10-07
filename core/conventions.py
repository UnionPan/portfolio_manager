"""The portfolio engine's conventions (docs/portfolio-engine.md), in one place.

A decision uses data through session t (available ~09:00 ET on t+1), trades
at the close of t+1 and holds H sessions: returns run from the close of t+1
to the close of t+1+H, so variance targets cover sessions t+2 .. t+1+H,
i.e. t+1+LAG .. t+LAG+H.
"""

from __future__ import annotations

HORIZONS = (1, 3, 5, 10, 21)   # supported holding horizons, in sessions
DEFAULT_HORIZON = 3            # the book's usual rebalancing rhythm
LAG = 1                        # sessions between the last bar and the trade (next close)
TRADING_DAYS = 252
