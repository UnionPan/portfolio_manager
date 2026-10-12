"""positions.csv kept in step with Robinhood (app/backend/positions_sync.py), offline: a fake
client stands in for core.broker.RobinhoodClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.positions_sync import RETRY_AFTER_FAILURE_S, PositionsSync
from core.broker import RobinhoodSessionError

HOUR = 3600.0


class Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class FakeBroker:
    """Counts syncs; each one writes a positions.csv with that sync's number of AAPL shares."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.syncs = 0
        self.fail = fail

    def factory(self) -> FakeBroker:
        if self.fail:
            raise self.fail
        return self

    def refresh_positions_csv(self, path: Path) -> Path:
        self.syncs += 1
        path.write_text(f"ticker,shares,cost_basis,acquired,cash,as_of\nAAPL,{self.syncs},170.0,,1000.00,2026-10-11\n")
        return path


def _sync(tmp_path: Path, broker: FakeBroker, clock: Clock, auto: bool = True) -> PositionsSync:
    return PositionsSync(tmp_path / "positions.csv", auto=auto, max_age_hours=5,
                         client_factory=broker.factory, clock=clock)


def test_automatic_sync_runs_when_the_last_one_is_older_than_five_hours(tmp_path: Path) -> None:
    broker, clock = FakeBroker(), Clock()
    sync = _sync(tmp_path, broker, clock)
    sync.ensure_fresh()                       # never synced
    assert broker.syncs == 1
    clock.t += 4.9 * HOUR
    sync.ensure_fresh()
    assert broker.syncs == 1
    clock.t += 0.2 * HOUR
    sync.ensure_fresh()
    assert broker.syncs == 2
    status = sync.status()
    assert status["synced_at"] is not None and status["error"] is None and status["next_sync"] is not None


def test_automatic_sync_is_off_unless_turned_on(tmp_path: Path) -> None:
    broker = FakeBroker()
    sync = _sync(tmp_path, broker, Clock(), auto=False)
    sync.ensure_fresh()
    assert broker.syncs == 0 and sync.status()["next_sync"] is None
    sync.sync()                               # the button works either way
    assert broker.syncs == 1


def test_a_sync_keeps_the_previous_file_as_bak(tmp_path: Path) -> None:
    path = tmp_path / "positions.csv"
    path.write_text("ticker,shares,cost_basis,acquired,cash,as_of\nDEMO,1,1.0,,0.00,2026-10-08\n")
    _sync(tmp_path, FakeBroker(), Clock()).sync()
    assert "DEMO" in (tmp_path / "positions.csv.bak").read_text()
    assert "AAPL" in path.read_text()


def test_a_failed_sync_keeps_the_file_reports_why_and_backs_off(tmp_path: Path) -> None:
    path = tmp_path / "positions.csv"
    path.write_text("ticker,shares,cost_basis,acquired,cash,as_of\nDEMO,1,1.0,,0.00,2026-10-08\n")
    broker, clock = FakeBroker(fail=RobinhoodSessionError("The saved Robinhood login expired; log in again.")), Clock()
    sync = _sync(tmp_path, broker, clock)
    sync.ensure_fresh()
    assert "expired" in sync.status()["error"] and "DEMO" in path.read_text()

    broker.fail = None
    clock.t += RETRY_AFTER_FAILURE_S - 1
    sync.ensure_fresh()                       # still backing off: no request on every page load
    assert broker.syncs == 0
    clock.t += 2
    sync.ensure_fresh()
    assert broker.syncs == 1 and sync.status()["error"] is None


def test_status_flags_a_file_written_after_the_last_sync(tmp_path: Path) -> None:
    path = tmp_path / "positions.csv"
    path.write_text("ticker,shares,cost_basis,acquired,cash,as_of\nDEMO,1,1.0,,0.00,2026-10-08\n")
    sync = PositionsSync(path, auto=False, client_factory=FakeBroker().factory)
    assert sync.status()["edited_since_sync"] is True and sync.status()["synced_at"] is None
    sync.sync()
    assert sync.status()["edited_since_sync"] is False


# ---- through the API ------------------------------------------------ #


def _api(tmp_path: Path, broker: FakeBroker, auto: bool) -> TestClient:
    sync = _sync(tmp_path, broker, Clock(), auto=auto)
    return TestClient(create_app(positions_path=tmp_path / "positions.csv", memo_dir=tmp_path,
                                 proposal_dir=tmp_path, positions_sync=sync))


def test_api_requests_trigger_the_automatic_sync(tmp_path: Path) -> None:
    broker = FakeBroker()
    api = _api(tmp_path, broker, auto=True)
    assert api.get("/api/health").status_code == 200
    assert broker.syncs == 1
    api.get("/api/health")
    assert broker.syncs == 1
    assert api.get("/api/positions/sync").json()["synced_at"] is not None


def test_refresh_button_endpoint(tmp_path: Path) -> None:
    broker = FakeBroker()
    api = _api(tmp_path, broker, auto=False)
    r = api.post("/api/positions/sync")
    assert r.status_code == 200 and r.json()["error"] is None and broker.syncs == 1

    broker.fail = RobinhoodSessionError("The saved Robinhood login expired; log in again.")
    r = api.post("/api/positions/sync")
    assert r.status_code == 503 and "expired" in r.json()["detail"]
    assert api.get("/api/positions/sync").json()["error"] is not None


def test_status_endpoint_does_not_trigger_a_sync(tmp_path: Path) -> None:
    broker = FakeBroker()
    _api(tmp_path, broker, auto=True).get("/api/positions/sync")
    assert broker.syncs == 0
