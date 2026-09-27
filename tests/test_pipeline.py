"""Offline tests for the data pipeline's Lambda code (pipeline/pm_pipeline).

Robinhood is replaced by a fake tool caller; S3 and SSM by moto.
"""

from __future__ import annotations

import base64
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from pm_pipeline import collectors, fred, handlers, lake, market  # noqa: E402
from pm_pipeline.robinhood import (  # noqa: E402
    McpClient,
    RobinhoodAuthError,
    RobinhoodError,
    RobinhoodToolError,
    TokenState,
    TokenStore,
    _parse_rpc_body,
    jwt_expiry,
    refresh,
)
from pm_pipeline.universe import Instrument, load_universe  # noqa: E402

BUCKET = "pm-test-bucket"


def _jwt(exp: float) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()  # noqa: E731
    return f"{enc({'alg': 'none'})}.{enc({'exp': exp})}.sig"


def _state(exp: float, refresh_token: str = "r1") -> TokenState:
    return TokenState("client", "https://token.example/", {
        "access_token": _jwt(exp), "refresh_token": refresh_token, "expires_in": 100,
    }, obtained_at=exp - 100)


# ---------------------------------------------------------------------- #
# robinhood.py
# ---------------------------------------------------------------------- #


def test_jwt_expiry_and_seconds_left() -> None:
    st = _state(2_000_000_000)
    assert jwt_expiry(st.access_token) == 2_000_000_000
    assert st.seconds_left(now=1_999_999_000) == pytest.approx(1000)
    assert jwt_expiry("not-a-jwt") is None


def test_token_state_roundtrip() -> None:
    st = _state(2_000_000_000)
    again = TokenState.from_json(st.to_json())
    assert again == st


def test_refresh_rotates_and_keeps_token_when_not_rotated() -> None:
    def rotating(method, url, headers, body):
        assert b"grant_type=refresh_token" in body and b"refresh_token=r1" in body
        return 200, {}, json.dumps({"access_token": "a2", "refresh_token": "r2"}).encode()

    assert refresh(_state(1), rotating).refresh_token == "r2"

    def not_rotating(method, url, headers, body):
        return 200, {}, json.dumps({"access_token": "a2"}).encode()

    assert refresh(_state(1), not_rotating).refresh_token == "r1"


def test_refresh_rejected_is_auth_error() -> None:
    with pytest.raises(RobinhoodAuthError):
        refresh(_state(1), lambda *a: (400, {}, b'{"error":"invalid_grant"}'))


def test_parse_rpc_body_sse_and_json() -> None:
    sse = b'event: message\ndata: {"jsonrpc":"2.0","id":7,"result":{"ok":1}}\n\n'
    assert _parse_rpc_body({"content-type": "text/event-stream"}, sse, 7)["result"] == {"ok": 1}
    js = b'{"jsonrpc":"2.0","id":3,"result":{"ok":2}}'
    assert _parse_rpc_body({"content-type": "application/json"}, js, 3)["result"] == {"ok": 2}


class ScriptedTransport:
    """Returns queued responses (or raises queued exceptions) in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def __call__(self, method, url, headers, body):
        self.requests.append({"headers": headers, "body": json.loads(body) if body else None})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _rpc_ok(rid: int, result: dict, session: str | None = None):
    headers = {"content-type": "application/json"}
    if session:
        headers["mcp-session-id"] = session
    return 200, headers, json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}).encode()


def _tool_ok(rid: int, payload: dict):
    return _rpc_ok(rid, {"content": [{"type": "text", "text": json.dumps(payload)}]})


def test_mcp_client_session_and_retries() -> None:
    t = ScriptedTransport(
        _rpc_ok(1, {"serverInfo": {}}, session="sess-1"),   # initialize
        (202, {}, b""),                                       # notifications/initialized
        (429, {}, b"slow down"),                              # first try of tools/call
        TimeoutError("read timed out"),                       # second try
        _tool_ok(2, {"data": {"x": 1}}),                      # third try
    )
    c = McpClient("tok", transport=t, backoff_s=0)
    assert c.call_tool("get_equity_quotes", {"symbols": ["SPY"]}) == {"data": {"x": 1}}
    assert t.requests[-1]["headers"]["Mcp-Session-Id"] == "sess-1"
    assert t.requests[-1]["headers"]["Authorization"] == "Bearer tok"


def test_mcp_client_errors() -> None:
    init = [_rpc_ok(1, {}), (202, {}, b"")]
    c = McpClient("tok", transport=ScriptedTransport(*init, (401, {}, b"")), backoff_s=0)
    with pytest.raises(RobinhoodAuthError):
        c.call_tool("x", {})
    err = _rpc_ok(2, {"isError": True, "content": [{"type": "text", "text": "bad symbol"}]})
    c = McpClient("tok", transport=ScriptedTransport(*init, err), backoff_s=0)
    with pytest.raises(RobinhoodToolError, match="bad symbol"):
        c.call_tool("x", {})
    c = McpClient("tok", transport=ScriptedTransport(*init, *[TimeoutError()] * 2),
                  retries=1, backoff_s=0)
    with pytest.raises(RobinhoodError, match="after 2 tries"):
        c.call_tool("x", {})


def test_mcp_client_backs_off_on_rate_limit() -> None:
    limited = _rpc_ok(2, {"isError": True, "content": [
        {"type": "text", "text": "error: RATE_LIMITED: too many requests"}]})
    sleeps: list[float] = []
    t = ScriptedTransport(_rpc_ok(1, {}), (202, {}, b""), limited,
                          _rpc_ok(3, {"isError": True, "content": [
                              {"type": "text", "text": "error: RATE_LIMITED"}]}),
                          _tool_ok(4, {"data": {"ok": True}}))
    c = McpClient("tok", transport=t, sleep=sleeps.append, rate_limit_backoff_s=5)
    assert c.call_tool("get_equity_historicals", {}) == {"data": {"ok": True}}
    assert sleeps == [5, 10] and c.rate_limited == 2

    t = ScriptedTransport(_rpc_ok(1, {}), (202, {}, b""), *[limited] * 3)
    c = McpClient("tok", transport=t, sleep=lambda s: None, rate_limit_retries=2)
    with pytest.raises(RobinhoodToolError, match="RATE_LIMITED"):
        c.call_tool("get_equity_historicals", {})


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x",
                 "AWS_DEFAULT_REGION": "us-east-1"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with moto.mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket=BUCKET)
        yield {"s3": s3, "ssm": boto3.client("ssm")}


def test_token_store_roundtrip(aws) -> None:
    store = TokenStore("/pm/test/oauth", aws["ssm"])
    with pytest.raises(RobinhoodAuthError, match="login"):
        store.load()
    st = _state(2_000_000_000)
    store.save(st)
    assert store.load() == st
    param = aws["ssm"].describe_parameters()["Parameters"][0]
    assert param["Type"] == "SecureString"


# ---------------------------------------------------------------------- #
# market.py / universe.py
# ---------------------------------------------------------------------- #


def test_session_window_handles_dst() -> None:
    summer_open, summer_close = market.session_window_utc(date(2026, 7, 1))
    winter_open, _ = market.session_window_utc(date(2026, 12, 1))
    assert (summer_open.hour, summer_open.minute) == (13, 30)
    assert summer_close.hour == 20
    assert (winter_open.hour, winter_open.minute) == (14, 30)


def test_is_regular_session_boundaries() -> None:
    et = market.ET
    assert market.is_regular_session(datetime(2026, 9, 28, 9, 30, tzinfo=et))
    assert market.is_regular_session(datetime(2026, 9, 28, 16, 0, tzinfo=et))
    assert not market.is_regular_session(datetime(2026, 9, 28, 9, 25, tzinfo=et))
    assert not market.is_regular_session(datetime(2026, 9, 26, 11, 0, tzinfo=et))  # Saturday


def test_weekdays_back_and_parse_ts() -> None:
    assert market.weekdays_back(date(2026, 9, 28), 3) == [
        date(2026, 9, 24), date(2026, 9, 25), date(2026, 9, 28)]
    ts = market.parse_ts("2026-09-25T23:21:09.102339387-04:00")
    assert ts.microsecond == 102339 and ts.utcoffset() == timedelta(hours=-4)
    assert market.parse_ts("2026-09-25T19:55:00Z") == datetime(2026, 9, 25, 19, 55, tzinfo=UTC)
    assert market.parse_ts(None) is None


def test_universe_file_is_valid() -> None:
    u = {i.symbol: i for i in load_universe()}
    assert 150 <= len(u) <= 220
    assert u["F"].sector == "Autos & Mobility"
    assert u["LULU"].sector == "Apparel & Footwear"
    assert u["VIX"].asset_class == "index"
    assert {"holding", "traded", "sector peer", "benchmark", "mag7"} >= {i.reason for i in u.values()}


def test_universe_rejects_duplicates(tmp_path: Path) -> None:
    p = tmp_path / "u.csv"
    p.write_text("symbol,name,asset_class,sector,reason\nAAA,a,stock,x,y\naaa,b,stock,x,y\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_universe(p)


# ---------------------------------------------------------------------- #
# collectors.py
# ---------------------------------------------------------------------- #

DAY = date(2026, 9, 25)          # a Friday, EDT: session 13:30-20:00 UTC


def _bar(ts: str, px: float, *, index: bool = False, interpolated: bool = False) -> dict:
    sfx = "_value" if index else "_price"
    b = {"begins_at": ts, **{f"{k}{sfx}": str(px) for k in ("open", "high", "low", "close")}}
    if not index:
        b.update(volume=100, session="reg")
    if interpolated:
        b["interpolated"] = True
    return b


class FakeRobinhood:
    """Canned MCP tool responses keyed by tool name."""

    def __init__(self, quotes_trade_time: str = "2026-09-28T14:59:30Z") -> None:
        self.calls = 0
        self.initialized = False
        self.trade_time = quotes_trade_time

    def initialize(self):
        self.initialized = True

    def call_tool(self, name, args):
        self.calls += 1
        if name == "get_equity_historicals":
            return {"data": {"results": [{"symbol": s, "bars": [
                _bar("2026-09-25T13:29:00Z", 1.0),                      # before the open
                _bar("2026-09-25T13:30:00Z", 10.0),
                _bar("2026-09-25T13:31:00Z", 11.0, interpolated=True),  # gap fill
                _bar("2026-09-25T13:32:00Z", 12.0),
            ]} for s in args["symbols"] if s != "GONE"]}}
        if name == "get_indexes":
            return {"data": {"indexes": [{"symbol": "VIX", "id": "vix-id"}]}}
        if name == "get_index_historicals":
            return {"data": {"results": [{"instrument_id": "vix-id", "symbol": "VIX", "bars": [
                _bar("2026-09-25T13:31:00Z", 15.5, index=True)]}]}}
        if name == "get_equity_quotes":
            return {"data": {"results": [{"quote": {
                "symbol": s, "bid_price": "9.9", "ask_price": "10.1", "last_trade_price": "10",
                "venue_last_trade_time": self.trade_time,
                "venue_bid_time": self.trade_time, "venue_ask_time": self.trade_time,
                "previous_close": "9.5", "previous_close_date": "2026-09-25", "state": "active",
            }} for s in args["symbols"]]}}
        raise AssertionError(f"unexpected tool {name}")


def test_fetch_equity_bars_drops_gap_fill_and_out_of_session() -> None:
    rows, empty = collectors.fetch_equity_bars(FakeRobinhood(), ["AAA", "GONE"], DAY)
    assert [r["close"] for r in rows] == [10.0, 12.0]
    assert empty == ["GONE"]
    assert rows[0]["ts"] == datetime(2026, 9, 25, 13, 30, tzinfo=UTC)


def test_fetch_index_bars_reads_value_fields() -> None:
    rows, missing = collectors.fetch_index_bars(FakeRobinhood(), ["VIX", "RUT"], DAY)
    assert missing == ["RUT"]
    assert rows[0]["symbol"] == "VIX" and rows[0]["close"] == 15.5 and rows[0]["volume"] == 0
    assert rows[0]["asset_class"] == "index"


def test_fetch_quotes_and_market_is_live() -> None:
    now = datetime(2026, 9, 28, 15, 0, tzinfo=UTC)
    rows, missing = collectors.fetch_quotes(FakeRobinhood(), ["AAA", "BBB"], now)
    assert missing == [] and rows[0]["bid"] == 9.9 and rows[0]["snapshot_ts"] == now
    assert collectors.market_is_live(rows, now)
    assert not collectors.market_is_live(rows, now + timedelta(hours=1))


# ---------------------------------------------------------------------- #
# fred.py
# ---------------------------------------------------------------------- #


def _fred_transport(vintages: list[str], windows: dict[str, list[dict]], page: int = 10**9):
    """Route FRED calls: vintagedates, then observations keyed by realtime_start."""
    seen: list[str] = []

    def transport(method, url, headers, body):
        seen.append(url)
        q = {k: v[0] for k, v in __import__("urllib.parse").parse.parse_qs(url.split("?")[1]).items()}
        if "vintagedates" in url:
            return 200, {}, json.dumps({"count": len(vintages), "vintage_dates": vintages}).encode()
        obs = windows[q["realtime_start"]]
        off = int(q.get("offset", 0))
        return 200, {}, json.dumps({"count": len(obs), "observations": obs[off:off + page]}).encode()

    return transport, seen


def _obs(d, v, s, e):
    return {"date": d, "value": v, "realtime_start": s, "realtime_end": e}


def test_fred_maps_missing_values_and_paginates() -> None:
    transport, seen = _fred_transport(["2026-01-02"], {"2026-01-02": [
        _obs("2026-01-01", "1.5", "2026-01-02", "9999-12-31"),
        _obs("2026-01-02", ".", "2026-01-03", "9999-12-31"),
        _obs("2026-01-05", "2", "2026-01-06", "2026-02-01"),
    ]}, page=2)
    rows = fred.fetch_series("DGS10", "k", transport=transport)
    assert [r["value"] for r in rows] == [1.5, None, 2.0]
    assert rows[2]["realtime_end"] == date(2026, 2, 1)
    assert any("offset=2" in u for u in seen)


def test_fred_windows_stay_under_vintage_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fred, "MAX_VINTAGES", 2)
    vintages = ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    # One observation, unchanged since first published: each window returns a
    # clipped copy, which must come back as one row. A revision stays separate.
    transport, seen = _fred_transport(vintages, {
        "2026-01-02": [_obs("2026-01-01", "1", "2026-01-02", "2026-01-05")],
        "2026-01-06": [_obs("2026-01-01", "1", "2026-01-06", "2026-01-07")],
        "2026-01-08": [_obs("2026-01-01", "1", "2026-01-08", "2026-01-08"),
                       _obs("2026-01-01", "1.1", "2026-01-09", "9999-12-31")],
    })
    rows = fred.fetch_series("VIXCLS", "k", transport=transport)
    assert [(r["value"], r["realtime_start"], r["realtime_end"]) for r in rows] == [
        (1.0, date(2026, 1, 2), date(2026, 1, 8)),
        (1.1, date(2026, 1, 9), date(9999, 12, 31)),
    ]
    windows = sorted(u.split("realtime_start=")[1].split("&")[0] for u in seen if "observations" in u)
    assert windows == ["2026-01-02", "2026-01-06", "2026-01-08"]


def test_fred_error_never_leaks_key() -> None:
    with pytest.raises(fred.FredError) as e:
        fred.fetch_series("X", "secret-key", transport=lambda *a: (400, {}, b"bad series"))
    assert "secret-key" not in str(e.value)


# ---------------------------------------------------------------------- #
# handlers.py (moto S3 + SSM, fake Robinhood)
# ---------------------------------------------------------------------- #

UNIVERSE = [
    Instrument("AAA", "Aaa", "stock", "Tech", "holding"),
    Instrument("BBB", "Bbb", "etf", "Benchmark ETF", "benchmark"),
    Instrument("VIX", "Vix", "index", "Index", "benchmark"),
]


@pytest.fixture
def pipeline(aws, monkeypatch: pytest.MonkeyPatch):
    """Wire the handlers to moto + a fake Robinhood and a settable clock."""
    now = {"t": datetime(2026, 9, 28, 15, 0, tzinfo=UTC)}  # Monday 11:00 ET
    fake = FakeRobinhood()
    store = TokenStore("/pm/test/oauth", aws["ssm"])
    store.save(_state(now["t"].timestamp() + 5 * 86400))
    aws["ssm"].put_parameter(Name="/pm/test/fred", Value="fred-key", Type="SecureString")
    refreshed = []

    def fake_refresh(state):
        refreshed.append(state.refresh_token)
        return _state(now["t"].timestamp() + 10 * 86400, refresh_token="r-new")

    deps = handlers.Deps(
        lake=lake.Lake(BUCKET, aws["s3"]),
        tokens=store,
        mcp_factory=lambda token: fake,
        fred_key=lambda: "fred-key",
        universe=UNIVERSE,
        clock=lambda: now["t"],
        refresh_below_s=2 * 86400,
        refresh_fn=fake_refresh,
    )
    monkeypatch.setattr(handlers, "deps_factory", lambda: deps)
    return {"deps": deps, "now": now, "fake": fake, "refreshed": refreshed, **aws}


def test_end_of_day_writes_bars_and_universe(pipeline) -> None:
    out = handlers.end_of_day({"dates": ["2026-09-25"]})
    assert out["days"]["2026-09-25"]["bars"] == 5  # 2 bars x 2 tradables + 1 VIX bar
    lk = pipeline["deps"].lake
    bars = lk.get("bars_1m/dt=2026-09-25/bars.parquet")
    assert bars.schema.equals(lake.BARS_SCHEMA)
    assert sorted(set(bars.column("symbol").to_pylist())) == ["AAA", "BBB", "VIX"]
    uni = lk.get("universe/universe.parquet")
    assert uni.column("symbol").to_pylist() == ["AAA", "BBB", "VIX"]


def test_end_of_day_skips_empty_session(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collectors, "fetch_equity_bars", lambda *a, **k: ([], ["AAA"]))
    monkeypatch.setattr(collectors, "fetch_index_bars", lambda *a, **k: ([], ["VIX"]))
    out = handlers.end_of_day({"dates": ["2026-09-26"]})
    assert "no session" in out["days"]["2026-09-26"]["note"]
    assert pipeline["deps"].lake.keys("bars_1m/") == []


def test_end_of_day_ignores_index_only_holiday(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collectors, "fetch_equity_bars", lambda *a, **k: ([], ["AAA", "BBB"]))
    out = handlers.end_of_day({"dates": ["2026-09-07"]})  # Labor Day: VIX prints, stocks don't
    assert out["days"]["2026-09-07"]["bars"] == 0
    assert pipeline["deps"].lake.keys("bars_1m/") == []


def test_collect_quotes_writes_snapshot(pipeline) -> None:
    out = handlers.collect_quotes({})
    assert out["key"] == "quotes/dt=2026-09-28/1100.parquet"
    t = pipeline["deps"].lake.get(out["key"])
    assert t.num_rows == 2 and t.schema.equals(lake.QUOTES_SCHEMA)


def test_collect_quotes_gates(pipeline) -> None:
    pipeline["now"]["t"] = datetime(2026, 9, 28, 12, 0, tzinfo=UTC)  # 08:00 ET
    assert "outside" in handlers.collect_quotes({})["skipped"]
    pipeline["now"]["t"] = datetime(2026, 9, 28, 16, 0, tzinfo=UTC)  # 12:00 ET, stale trades
    assert "market closed" in handlers.collect_quotes({})["skipped"]
    out = handlers.collect_quotes({"force": True, "dry_run": True})
    assert out["dry_run"] and pipeline["deps"].lake.keys("quotes/") == []


def test_compact_quotes_merges_and_deduplicates(pipeline) -> None:
    for minute in (0, 5):
        pipeline["now"]["t"] = datetime(2026, 9, 28, 15, minute, tzinfo=UTC)
        pipeline["fake"].trade_time = f"2026-09-28T15:0{minute}:00Z"
        handlers.collect_quotes({})
    handlers.collect_quotes({})  # same minute again: duplicate rows
    lk = pipeline["deps"].lake
    assert handlers.compact_quotes(lk, date(2026, 9, 28)) == 2
    assert lk.keys("quotes/dt=2026-09-28/") == ["quotes/dt=2026-09-28/quotes.parquet"]
    merged = lk.get("quotes/dt=2026-09-28/quotes.parquet")
    assert merged.num_rows == 4  # 2 snapshots x 2 symbols, duplicates removed
    assert handlers.compact_quotes(lk, date(2026, 9, 28)) == 0  # idempotent


def _before_open_monday(pipeline) -> None:
    """08:00 ET Monday: SPY last traded at Friday's close."""
    pipeline["now"]["t"] = datetime(2026, 9, 28, 12, 0, tzinfo=UTC)
    pipeline["fake"].trade_time = "2026-09-25T19:59:59.99Z"


def test_token_keeper_leaves_fresh_token_alone(pipeline) -> None:
    _before_open_monday(pipeline)
    out = handlers.token_keeper({})
    assert out["refreshed"] is False and pipeline["refreshed"] == []
    assert out["last_session"] == "2026-09-25"


def test_token_keeper_refreshes_and_saves_before_use(pipeline) -> None:
    _before_open_monday(pipeline)
    pipeline["now"]["t"] += timedelta(days=4)  # about one day left
    out = handlers.token_keeper({})
    assert out["refreshed"] is True and pipeline["refreshed"] == ["r1"]
    assert pipeline["deps"].tokens.load().refresh_token == "r-new"


def test_token_keeper_flags_missing_partition(pipeline) -> None:
    _before_open_monday(pipeline)
    lk = pipeline["deps"].lake
    lk.put("bars_1m/dt=2026-09-24/bars.parquet", pa.table({"x": [1]}))
    with pytest.raises(handlers.DataFreshnessError, match="bars_1m has no partition for 2026-09-25"):
        handlers.token_keeper({})
    lk.put("bars_1m/dt=2026-09-25/bars.parquet", pa.table({"x": [1]}))
    assert handlers.token_keeper({})["freshness_problems"] == []


def test_token_keeper_during_session_checks_previous_day(pipeline) -> None:
    # 11:00 ET Monday, SPY trading now: the last *completed* session is Friday
    assert handlers.token_keeper({})["last_session"] == "2026-09-25"


def test_expired_token_fails_loudly(pipeline) -> None:
    pipeline["now"]["t"] += timedelta(days=6)
    with pytest.raises(RobinhoodAuthError, match="login"):
        handlers.end_of_day({})


def test_macro_writes_series_and_reports_failures(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(series_id, key, ingested_at=None, **kw):
        if series_id == "BAD":
            raise fred.FredError("BAD: HTTP 400")
        return [{"series_id": series_id, "date": date(2026, 1, 1), "value": 1.0,
                 "realtime_start": date(2026, 1, 2), "realtime_end": date(9999, 12, 31),
                 "ingested_at": ingested_at}]

    monkeypatch.setattr(fred, "fetch_series", fake_fetch)
    assert handlers.macro({"series": ["VIXCLS"]})["written"] == {"VIXCLS": 1}
    with pytest.raises(RuntimeError, match="BAD"):
        handlers.macro({"series": ["DGS10", "BAD"]})
    assert "macro_daily/DGS10.parquet" in pipeline["deps"].lake.keys("macro_daily/")
