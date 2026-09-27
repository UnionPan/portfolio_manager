"""US equity market time helpers (regular session only).

Holidays and half-days are not hard-coded: the collectors detect a closed
market from the data itself (no trades, no bars) and write nothing.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
_FRACTION = re.compile(r"\.(\d+)")


def now_et(now: datetime | None = None) -> datetime:
    return (now or datetime.now(UTC)).astimezone(ET)


def session_window_utc(day: date) -> tuple[datetime, datetime]:
    """[open, close) of the regular session on `day`, as UTC datetimes."""
    open_et = datetime.combine(day, REGULAR_OPEN, tzinfo=ET)
    close_et = datetime.combine(day, REGULAR_CLOSE, tzinfo=ET)
    return open_et.astimezone(UTC), close_et.astimezone(UTC)


def is_regular_session(ts: datetime) -> bool:
    """True on a weekday between 09:30 and 16:00 ET inclusive (the 16:00
    snapshot captures the closing quote)."""
    t = now_et(ts)
    return t.weekday() < 5 and REGULAR_OPEN <= t.time() <= REGULAR_CLOSE


def weekdays_back(end: date, n: int) -> list[date]:
    """The `n` weekdays ending at `end` (inclusive if a weekday), oldest first."""
    out: list[date] = []
    d = end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def rfc3339(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(value: str | None) -> datetime | None:
    """Parse Robinhood timestamps, which may carry nanoseconds and 'Z'."""
    if not value:
        return None
    s = value.replace("Z", "+00:00")
    # trim fractional seconds to microseconds, keeping any UTC offset after them
    s = _FRACTION.sub(lambda m: "." + m.group(1)[:6].ljust(6, "0"), s, count=1)
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
