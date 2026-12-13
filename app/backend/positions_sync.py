"""Keep positions.csv in step with the Robinhood account (read-only).

Every tab, the agents and the notebooks read data/positions/positions.csv, so a sync
rewrites that file (the previous one is kept as positions.csv.bak) and the open options in
options.csv next to it, and nothing else changes. Two triggers:

- automatic: before an API request, when the last sync is older than
  PM_POSITIONS_SYNC_HOURS (default 5); on only if PM_POSITIONS_AUTO_SYNC=1, so a
  hand-made or demo positions.csv is never replaced by surprise
- the Overview's Refresh button (POST /api/positions/sync), always

The backend reuses the login a terminal run of scripts/refresh_positions.py saved
(core.broker.RobinhoodClient.login_from_saved_session) and never waits on an MFA
prompt; when that login has expired, the status says how to renew it.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

RETRY_AFTER_FAILURE_S = 15 * 60  # an automatic sync that failed waits this long before trying again


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds") if ts else None


def _default_client() -> Any:
    from core.broker import RobinhoodClient

    client = RobinhoodClient()
    client.login_from_saved_session()
    return client


class PositionsSync:
    def __init__(self, path: str | Path, *, auto: bool | None = None, max_age_hours: float | None = None,
                 client_factory: Callable[[], Any] = _default_client,
                 clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path)
        self.state_path = self.path.with_name(".positions_sync.json")
        self.auto = os.getenv("PM_POSITIONS_AUTO_SYNC", "") == "1" if auto is None else auto
        self.max_age_s = 3600 * (float(os.getenv("PM_POSITIONS_SYNC_HOURS", "5")) if max_age_hours is None
                                 else max_age_hours)
        self._client_factory = client_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._error: str | None = None
        self._failed_at: float | None = None

    def _synced_at(self) -> float | None:
        try:
            return float(json.loads(self.state_path.read_text())["synced_at"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def live_quotes(self, tickers: list[str]) -> dict[str, Any]:
        """The latest Robinhood quotes (after hours included) for the dashboard's account value,
        through the same saved login as the sync; raises when it has expired (the holdings then
        fall back to the close)."""
        return self._client_factory().latest_quotes(tickers)

    def status(self) -> dict[str, Any]:
        synced = self._synced_at()
        modified = self.path.stat().st_mtime if self.path.exists() else None
        return {
            "auto": self.auto,
            "max_age_hours": self.max_age_s / 3600,
            "synced_at": _iso(synced),
            # the file was written by something else after the last sync (a hand edit, a demo file)
            "edited_since_sync": bool(modified and (synced is None or modified > synced + 5)),
            "file_modified": _iso(modified),
            "next_sync": _iso((synced or self._clock()) + self.max_age_s) if self.auto else None,
            "error": self._error,
        }

    def _due(self) -> bool:
        now = self._clock()
        if self._failed_at is not None and now - self._failed_at < RETRY_AFTER_FAILURE_S:
            return False
        synced = self._synced_at()
        return synced is None or now - synced >= self.max_age_s

    def ensure_fresh(self) -> None:
        """Sync if automatic syncing is on and the last sync is too old. Never raises."""
        if not self.auto or not self._due():
            return
        with self._lock:
            if self._due():  # another request may have synced while this one waited
                self._sync()

    def sync(self) -> dict[str, Any]:
        """Sync now (the Refresh button). Returns the status; its `error` says what failed."""
        with self._lock:
            self._sync()
        return self.status()

    def _sync(self) -> None:
        try:
            client = self._client_factory()
            if self.path.exists():
                shutil.copy2(self.path, self.path.with_name(self.path.name + ".bak"))
            client.refresh_positions_csv(path=self.path)
        except Exception as exc:  # report it in the status; the dashboard keeps the current file
            self._error = str(exc) or type(exc).__name__
            self._failed_at = self._clock()
            logger.warning(f"positions sync failed: {self._error}")
            return
        self.state_path.write_text(json.dumps({"synced_at": self._clock(), "source": "robinhood"}))
        self._error, self._failed_at = None, None
        logger.info(f"positions synced from Robinhood to {self.path}")
