"""Offline tests for the data pipeline's Lambda code (pipeline/pm_pipeline).

Robinhood is replaced by a fake tool caller; S3 and SSM by moto.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import sys
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from pm_pipeline import audit, collectors, fred, handlers, lake, market, net  # noqa: E402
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
    # FactSet's classification (scripts/classify_universe.py), never hand-named
    assert (u["UBER"].sector, u["UBER"].industry) == ("Transportation", "Other Transportation")
    assert (u["NVDA"].sector, u["NVDA"].industry) == ("Electronic Technology", "Semiconductors")
    assert all(i.sector and i.industry for i in u.values() if i.asset_class != "index")
    assert u["VIX"].asset_class == "index" and u["VIX"].sector == ""
    # curated themes (docs/themes.md): one per stock, each with enough names to pool over
    stocks = [i for i in u.values() if i.asset_class == "stock"]
    assert all(i.theme for i in stocks) and all(i.theme == "ETFs" for i in u.values() if i.asset_class == "etf")
    sizes = Counter(i.theme for i in stocks)
    assert min(sizes.values()) >= 3, {t: n for t, n in sizes.items() if n < 3}
    assert (u["UBER"].theme, u["MU"].theme) == ("Ride-hailing, Delivery & Travel", "Memory & Storage")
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


def _day(d: str, px: float, *, index: bool = False) -> dict:
    sfx = "_value" if index else "_price"
    b = {"begins_at": f"{d}T00:00:00Z", **{f"{k}{sfx}": str(px) for k in ("open", "high", "low", "close")}}
    if not index:
        b.update(volume=1000, session="reg")
    return b


def _earning(sym: str, q: int, d: str, est: str | None, act: str | None, *, verified: bool) -> dict:
    return {"symbol": sym, "year": 2026, "quarter": q, "eps": {"estimate": est, "actual": act},
            "report": {"date": d, "timing": "pm", "verified": verified}}


class FakeRobinhood:
    """Canned MCP tool responses keyed by tool name."""

    def __init__(self, quotes_trade_time: str = "2026-09-28T14:59:30Z") -> None:
        self.calls = 0
        self.tools: list[str] = []
        self.initialized = False
        self.trade_time = quotes_trade_time

    def initialize(self):
        self.initialized = True

    def call_tool(self, name, args):
        self.calls += 1
        self.tools.append(name)
        if name == "get_accounts":                      # made-up numbers: only the last 4 may be kept
            return {"data": {"accounts": [{"account_number": "111122223333", "type": "cash", "is_default": False},
                                          {"account_number": "9876543210", "type": "margin", "is_default": True}]}}
        if name == "get_portfolio":
            assert args == {"account_number": "9876543210"}
            return {"data": {"cash": "-500.00", "total_value": "1000.00", "equity_value": "1500.00",
                             "buying_power": {"buying_power": "31.47", "display_currency": "USD"}}}
        if name == "get_equity_positions":
            return {"data": {"positions": [
                {"symbol": "aaa", "quantity": "10.500000", "average_buy_price": "100.0", "type": "long"},
                {"symbol": "SOLD", "quantity": "0.000000", "average_buy_price": "5.0", "type": "long"},
                {"symbol": "CCC", "quantity": "2", "average_buy_price": "50", "type": "short"}]}}
        if name == "get_equity_historicals" and args.get("interval") == "day":
            return {"data": {"results": [{"symbol": s, "bars": [
                _day("2026-09-24", 10.0), _day("2026-09-25", 11.0),
            ]} for s in args["symbols"] if s != "GONE"]}}
        if name == "get_index_historicals" and args.get("interval") == "day":
            in_window = args["start_time"][:10] <= "2026-09-25" <= args["end_time"][:10]
            return {"data": {"results": [{"instrument_id": "vix-id", "symbol": "VIX", "bars": [
                _day("2026-09-25", 15.5, index=True)] if in_window else []}]}}
        if name == "get_earnings_calendar":
            if args["days"] < 0:
                return {"data": {"results": []}}
            return {"data": {"results": [
                _earning("AAA", 3, "2026-10-20", "1.0", None, verified=False),
                _earning("AAA", 3, "2026-10-20", "1.1", None, verified=True),  # listed twice
                _earning("ZZZ", 3, "2026-10-21", "2.0", None, verified=True),  # not ours
            ]}}
        if name == "get_earnings_results":
            return {"data": {"results": [
                _earning(args["symbol"], 2, "2026-07-20", "0.9", "1.0", verified=True)]}}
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
    table = fred.fetch_series("DGS10", "k", transport=transport)
    assert table.schema.equals(lake.MACRO_SCHEMA)
    rows = table.to_pylist()
    assert [r["value"] for r in rows] == [1.5, None, 2.0]
    assert {r["series_id"] for r in rows} == {"DGS10"}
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
    rows = fred.fetch_series("VIXCLS", "k", transport=transport).to_pylist()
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


def test_fred_retries_bad_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(fred, "_sleep", sleeps.append)
    ok, _ = _fred_transport(["2026-01-02"], {"2026-01-02": [
        _obs("2026-01-01", "1", "2026-01-02", "9999-12-31")]})
    flaky = iter([(502, {}, b"Bad Gateway"), TimeoutError("read timed out")])

    def transport(method, url, headers, body):
        nxt = next(flaky, None)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt if nxt else ok(method, url, headers, body)

    assert fred.fetch_series("VXNCLS", "k", transport=transport).num_rows == 1
    assert sleeps == [2, 4]

    monkeypatch.setattr(fred, "RETRIES", 2)
    with pytest.raises(fred.FredError, match="HTTP 502 after 3 tries"):
        fred.fetch_series("VXNCLS", "k", transport=lambda *a: (502, {}, b"Bad Gateway"))


def test_fred_rows_share_date_objects() -> None:
    # 400k-row weekly indexes: parsed dates are cached so repeated vintages share objects
    assert fred._date("2026-01-02") is fred._date("2026-01-02")


# ---------------------------------------------------------------------- #
# handlers.py (moto S3 + SSM, fake Robinhood)
# ---------------------------------------------------------------------- #

UNIVERSE = [
    Instrument("AAA", "Aaa", "stock", "Tech", "holding"),
    Instrument("SPY", "Spy", "etf", "Benchmark ETF", "benchmark"),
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
    assert sorted(set(bars.column("symbol").to_pylist())) == ["AAA", "SPY", "VIX"]
    uni = lk.get("universe/universe.parquet")
    assert uni.column("symbol").to_pylist() == ["AAA", "SPY", "VIX"]


def test_end_of_day_skips_empty_session(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collectors, "fetch_equity_bars", lambda *a, **k: ([], ["AAA"]))
    monkeypatch.setattr(collectors, "fetch_index_bars", lambda *a, **k: ([], ["VIX"]))
    out = handlers.end_of_day({"dates": ["2026-09-26"]})
    assert "no session" in out["days"]["2026-09-26"]["note"]
    assert pipeline["deps"].lake.keys("bars_1m/") == []


def test_end_of_day_ignores_index_only_holiday(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collectors, "fetch_equity_bars", lambda *a, **k: ([], ["AAA", "SPY"]))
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


def test_fetch_quotes_records_when_each_batch_arrived() -> None:
    clock = iter([datetime(2026, 9, 28, 15, 0, 41, tzinfo=UTC), datetime(2026, 9, 28, 15, 0, 42, tzinfo=UTC)])
    symbols = [f"S{i:02d}" for i in range(25)]  # two batches of <= 20
    slot = datetime(2026, 9, 28, 15, 0, tzinfo=UTC)
    rows, _ = collectors.fetch_quotes(FakeRobinhood(), symbols, slot, now=lambda: next(clock))
    assert {r["snapshot_ts"] for r in rows} == {slot}
    assert [r["observed_at"].second for r in rows] == [41] * 20 + [42] * 5


def test_compact_quotes_accepts_files_from_before_observed_at(pipeline) -> None:
    lk = pipeline["deps"].lake
    handlers.collect_quotes({})  # new schema, with observed_at
    old_schema = lake.QUOTES_SCHEMA.remove(lake.QUOTES_SCHEMA.get_field_index("observed_at"))
    old = lk.get("quotes/dt=2026-09-28/1100.parquet").drop_columns(["observed_at"]).cast(old_schema)
    old = old.set_column(0, "snapshot_ts", pa.array(
        [datetime(2026, 9, 28, 14, 55, tzinfo=UTC)] * old.num_rows, lake.TS))
    lk.put("quotes/dt=2026-09-28/1055.parquet", old)
    assert handlers.compact_quotes(lk, date(2026, 9, 28)) == 2
    merged = lk.get("quotes/dt=2026-09-28/quotes.parquet")
    assert merged.schema.equals(lake.QUOTES_SCHEMA)
    obs = merged.column("observed_at").to_pylist()
    assert obs.count(None) == 2 and sum(o is not None for o in obs) == 2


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


def _minute_bars(symbols: list[str], day: date, per_symbol: int) -> pa.Table:
    start = datetime(day.year, day.month, day.day, 13, 30, tzinfo=UTC)
    rows = [{"symbol": s, "ts": start + timedelta(minutes=i), "open": 1.0, "high": 1.0,
             "low": 1.0, "close": 1.0, "volume": 1, "session": "reg", "asset_class": "stock",
             "source": "t", "ingested_at": start} for s in symbols for i in range(per_symbol)]
    return lake.to_table(rows, lake.BARS_SCHEMA)


def test_token_keeper_flags_missing_partition(pipeline) -> None:
    _before_open_monday(pipeline)
    lk = pipeline["deps"].lake
    lk.put("bars_1m/dt=2026-09-24/bars.parquet", _minute_bars(["AAA", "SPY"], date(2026, 9, 24), 390))
    with pytest.raises(handlers.DataFreshnessError, match="bars_1m has no partition for 2026-09-25"):
        handlers.token_keeper({})
    lk.put("bars_1m/dt=2026-09-25/bars.parquet", _minute_bars(["AAA", "SPY"], date(2026, 9, 25), 390))
    assert handlers.token_keeper({})["freshness_problems"] == []


def test_data_problems_catches_incomplete_session(pipeline) -> None:
    lk = pipeline["deps"].lake
    s1, s2 = date(2026, 9, 24), date(2026, 9, 25)
    tradable = [f"S{i:02d}" for i in range(19)] + ["SPY"]
    lk.put(lake.partition_prefix(lake.BARS, s1) + "bars.parquet", _minute_bars(tradable, s1, 1))
    # the session itself: 5 of 20 symbols, and SPY stopped after 100 minutes
    lk.put(lake.partition_prefix(lake.BARS, s2) + "bars.parquet",
           pa.concat_tables([
               _minute_bars(tradable[:4], s2, 1), _minute_bars(["SPY"], s2, 100)]))
    snap = lambda day, hhmm: lake.to_table([{  # noqa: E731
        "snapshot_ts": datetime(day.year, day.month, day.day, 14, 0, tzinfo=UTC)
        + timedelta(minutes=hhmm), "symbol": "SPY", "bid": 1.0, "ask": 1.0,
        "last_trade_price": 1.0, "last_trade_ts": None, "bid_ts": None, "ask_ts": None,
        "previous_close": None, "previous_close_date": None, "state": "active", "source": "t"}],
        lake.QUOTES_SCHEMA)
    lk.put(lake.partition_prefix(lake.QUOTES, s1) + "1000.parquet", snap(s1, 0))
    for m in (0, 5, 10):
        lk.put(lake.partition_prefix(lake.QUOTES, s2) + f"10{m:02d}.parquet", snap(s2, m))
    lk.put(lake.DAILY_FILE, lake.to_table([{
        "symbol": s, "date": s1, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1,
        "asset_class": "stock", "adjustment": "split", "source": "t", "ingested_at": None}
        for s in tradable], lake.DAILY_SCHEMA))
    lk.put(lake.partition_prefix(lake.EARNINGS, s1) + "earnings.parquet",
           lake.to_table([], lake.EARNINGS_SCHEMA))

    problems = handlers._data_problems(lk, s2, tradable)
    assert any("bars_1m 2026-09-25: only 5/20 symbols" in p for p in problems)
    assert any("SPY has only 100 minute bars" in p for p in problems)
    assert any("quotes 2026-09-25: only 3 of ~20 snapshots" in p for p in problems)
    assert any("bars_1d 2026-09-25: only 0/20 symbols" in p for p in problems)
    assert any("earnings: newest snapshot is 2026-09-24" in p for p in problems)
    assert len(problems) == 5


def test_fetch_daily_bars_and_dedupe_earnings() -> None:
    rows, empty = collectors.fetch_daily_bars(FakeRobinhood(), ["AAA", "GONE"],
                                              date(2016, 1, 1), date(2026, 9, 25))
    assert [(r["date"], r["close"], r["volume"]) for r in rows] == [
        (date(2026, 9, 24), 10.0, 1000), (date(2026, 9, 25), 11.0, 1000)]
    assert empty == ["GONE"] and rows[0]["adjustment"] == "split"
    cal = collectors.fetch_earnings_calendar(FakeRobinhood(), {"AAA"}, date(2026, 9, 28))
    assert [(r["symbol"], r["eps_estimate"], r["verified"]) for r in cal] == [("AAA", 1.1, True)]


def test_index_daily_bars_walk_in_windows() -> None:
    fake = FakeRobinhood()
    seen = []
    orig = fake.call_tool

    def spy(name, args):
        if name == "get_index_historicals":
            seen.append((args["start_time"][:10], args["end_time"][:10]))
        return orig(name, args)

    fake.call_tool = spy
    collectors.fetch_index_daily_bars(fake, ["VIX"], date(2016, 1, 1), date(2019, 12, 31))
    assert seen == [("2016-01-01", "2017-12-30"), ("2017-12-31", "2019-12-30"),
                    ("2019-12-31", "2019-12-31")]


def test_daily_history_writes_bars_and_earnings(pipeline) -> None:
    out = handlers.daily_history({})
    lk, fake = pipeline["deps"].lake, pipeline["fake"]
    daily = lk.get(lake.DAILY_FILE)
    assert daily.schema.equals(lake.DAILY_SCHEMA)
    assert out["daily_rows"] == daily.num_rows == 5  # 2 days x AAA, SPY + 1 VIX day
    assert out["earnings_history"] is True           # first run pulls history
    assert fake.tools.count("get_earnings_results") == 1   # stocks only (SPY is an ETF)
    e = lk.get(out["earnings_key"]).to_pylist()
    assert [(r["fiscal_quarter"], r["source"]) for r in e] == [(2, "history"), (3, "calendar")]

    fake.tools.clear()
    assert handlers.daily_history({})["earnings_history"] is False
    assert "get_earnings_results" not in fake.tools


def test_daily_history_flags_unpublished_bar(pipeline) -> None:
    # Tuesday 07:00 ET, SPY last traded Monday: Monday's daily bar is required
    pipeline["now"]["t"] = datetime(2026, 9, 29, 11, 0, tzinfo=UTC)
    pipeline["fake"].trade_time = "2026-09-28T19:59:59Z"
    with pytest.raises(handlers.DailyBarsNotPublishedError, match="2026-09-28 not published"):
        handlers.daily_history({})
    # everything else was still saved
    assert pipeline["deps"].lake.get(lake.DAILY_FILE).num_rows == 5
    assert pipeline["deps"].lake.keys("earnings/dt=2026-09-29/")


def test_daily_history_drops_in_progress_session(pipeline) -> None:
    # Friday 11:00 ET with the market open: Friday's bar is still forming
    pipeline["now"]["t"] = datetime(2026, 9, 25, 15, 0, tzinfo=UTC)
    pipeline["fake"].trade_time = "2026-09-25T14:59:00Z"
    out = handlers.daily_history({})
    assert out["last_session"] == out["latest_daily_bar"] == "2026-09-24"
    dates = set(pipeline["deps"].lake.get(lake.DAILY_FILE).column("date").to_pylist())
    assert dates == {date(2026, 9, 24)}


def test_daily_history_refuses_to_shrink(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    handlers.daily_history({})
    monkeypatch.setattr(collectors, "fetch_daily_bars", lambda *a, **k: ([], ["AAA"]))
    with pytest.raises(RuntimeError, match="would shrink"):
        handlers.daily_history({})
    assert pipeline["deps"].lake.get(lake.DAILY_FILE).num_rows == 5


# ---- versions: snapshots of the tables rewritten in place, and what each rewrite changed ---- #


def _bars(rows: list[tuple]) -> pa.Table:
    """bars_1d rows from (symbol, date, open, high, low, close, volume)."""
    return lake.to_table([{"symbol": s, "date": d, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                           "asset_class": "stock", "adjustment": "split", "source": "t", "ingested_at": None}
                          for s, d, o, h, lo, c, v in rows], lake.DAILY_SCHEMA)


def test_diff_daily_sorts_changes_by_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    days = [date(2026, 9, d) for d in (21, 22, 23, 24, 25)]
    base = [(s, d, 10.0, 11.0, 9.0, 10.5, 1000) for s in ("AAA", "BBB", "CCC", "DDD") for d in days[:4]]
    prev = _bars(base)
    new = []
    for s, d, o, h, lo, c, v in base:
        if s == "AAA":                         # 2-for-1 split: every price halves, volume doubles
            new.append((s, d, o / 2, h / 2, lo / 2, c / 2, v * 2))
        elif s == "BBB" and d == days[1]:      # an old close changed: history restated
            new.append((s, d, o, h, lo, c + 0.25, v))
        elif s == "CCC" and d == days[3]:      # the newest bar's volume corrected: routine
            new.append((s, d, o, h, lo, c, v + 7))
        elif s == "DDD" and d == days[0]:      # a row vanished
            continue
        else:
            new.append((s, d, o, h, lo, c, v))
    new += [(s, days[4], 10.0, 11.0, 9.0, 10.5, 1000) for s in ("AAA", "BBB", "CCC", "DDD")]

    diff = audit.diff_daily(prev, _bars(new))
    assert diff["added"] == 4
    assert diff["adjusted"] == {"AAA": 0.5}
    assert diff["restated"] == {"BBB": ["2026-09-22"]}
    assert diff["revised"] == {"CCC": ["2026-09-24"]}
    assert diff["removed"] == {"DDD": 1}
    assert audit.needs_attention(diff)
    text = audit.summary(diff)
    assert "AAA x0.5" in text and "HISTORY RESTATED: 1 rows from 2026-09-22 in BBB" in text and "ROWS REMOVED: 1 in DDD" in text

    quiet = audit.diff_daily(prev, _bars([*base, ("AAA", days[4], 1.0, 1.0, 1.0, 1.0, 1)]))
    assert not audit.needs_attention(quiet) and quiet["added"] == 1


def test_existing_rows_changed_ignores_added_rows_order_and_ingest_time() -> None:
    days = [date(2026, 9, d) for d in (21, 22, 23)]
    base = [("AAA", d, 10.0, 11.0, 9.0, 10.5, 1000) for d in days[:2]]
    key = lake.HISTORY_TABLES[lake.DAILY]
    prev = _bars(base)
    assert not lake.existing_rows_changed(prev, _bars([*base, ("AAA", days[2], 1.0, 1.0, 1.0, 1.0, 1)]), key)
    assert not lake.existing_rows_changed(prev, _bars(base[::-1]), key)
    assert lake.existing_rows_changed(prev, _bars([base[0], ("AAA", days[1], 10.0, 11.0, 9.0, 10.6, 1000)]), key)
    assert lake.existing_rows_changed(prev, _bars(base[:1]), key)


def test_daily_history_keeps_nothing_on_a_normal_day(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    lk = pipeline["deps"].lake
    assert handlers.daily_history({})["history_kept"] is None       # first run: nothing to replace
    pipeline["now"]["t"] += timedelta(hours=1)                       # same bars, new ingested_at, other row order
    original = collectors.fetch_daily_bars
    monkeypatch.setattr(collectors, "fetch_daily_bars", lambda *a, **k: (lambda r: (r[0][::-1], r[1]))(original(*a, **k)))
    out = handlers.daily_history({})
    assert out["history_kept"] is None and out["changes"] == "0 rows added"
    assert lk.history_versions(lake.DAILY) == [] and not lk.keys("audit/")


def test_daily_history_keeps_the_replaced_table_and_alarms_when_old_bars_change(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    lk = pipeline["deps"].lake
    handlers.daily_history({})
    before = lk.get(lake.DAILY_FILE)
    original = collectors.fetch_daily_bars

    def restated(*a, **k):
        rows, empty = original(*a, **k)
        for r in rows:
            if r["date"] == date(2026, 9, 24):
                r["close"] += 0.5
        return rows, empty

    monkeypatch.setattr(collectors, "fetch_daily_bars", restated)
    monkeypatch.setattr(audit, "REVISION_WINDOW", 1)    # the fake has two sessions: make 09-24 "old"
    pipeline["now"]["t"] += timedelta(hours=1)
    with pytest.raises(handlers.HistoryChangedError, match="HISTORY RESTATED: 2 rows from 2026-09-24"):
        handlers.daily_history({})
    (kept,) = lk.history_versions(lake.DAILY)
    assert kept == "2026-09-28T160000Z"                              # named by when it was replaced
    assert lk.get(lake.history_key(lake.DAILY, kept)).equals(before)  # the old table, byte for byte
    def closes(t: pa.Table) -> dict[str, float]:
        return {r["symbol"]: r["close"] for r in t.to_pylist() if r["date"] == date(2026, 9, 24)}

    old_close, new_close = closes(before), closes(lk.get(lake.DAILY_FILE))
    assert new_close == {s: c + 0.5 for s, c in old_close.items()}        # the new values are live
    report = json.loads(lk.s3.get_object(Bucket=BUCKET, Key=f"audit/bars_1d/{kept}.json")["Body"].read())
    assert set(report["restated"]) == {"AAA", "SPY"}


def test_universe_and_dividends_keep_the_replaced_table_only_when_rows_change(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:

    lk = pipeline["deps"].lake
    handlers.end_of_day({"dates": ["2026-09-25"]})
    pipeline["now"]["t"] += timedelta(days=1)            # a new snapshot_date, same members
    handlers.end_of_day({"dates": ["2026-09-25"]})
    assert lk.history_versions(lake.UNIVERSE) == []

    monkeypatch.setattr(net, "_sleep", lambda s: None)
    paid = [("2026-06-20", 1.8)]
    pipeline["deps"].http = lambda method, url, headers, body: (200, {}, _yahoo(paid))
    handlers.dividends({})
    paid.append(("2026-09-19", 1.9))                     # a new ex-date: only added
    pipeline["now"]["t"] += timedelta(days=1)
    handlers.dividends({})
    assert lk.history_versions(lake.DIVIDENDS) == []
    paid[0] = ("2026-06-20", 1.85)                       # a past amount corrected
    pipeline["now"]["t"] += timedelta(days=1)
    handlers.dividends({})
    assert len(lk.history_versions(lake.DIVIDENDS)) == 1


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
        return lake.to_table([{"series_id": series_id, "date": date(2026, 1, 1), "value": 1.0,
                               "realtime_start": date(2026, 1, 2),
                               "realtime_end": date(9999, 12, 31), "ingested_at": ingested_at}],
                             lake.MACRO_SCHEMA)

    monkeypatch.setattr(fred, "fetch_series", fake_fetch)
    assert handlers.macro({"series": ["VIXCLS"]})["written"] == {"VIXCLS": 1}
    with pytest.raises(RuntimeError, match="BAD"):                       # never fetched: alarms at once
        handlers.macro({"series": ["DGS10", "BAD"]})
    assert "macro_daily/DGS10.parquet" in pipeline["deps"].lake.keys("macro_daily/")


def test_macro_alarms_only_once_a_series_is_stale(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fetched Monday; FRED down Tuesday and Wednesday (no alarm, the file stays); the third
    missed weekday run, Thursday, alarms. Weekends don't count."""
    down = {"on": False}

    def fake_fetch(series_id, key, ingested_at=None, **kw):
        if down["on"]:
            raise fred.FredError(f"{series_id}: HTTP error after 4 tries")
        return lake.to_table([{"series_id": series_id, "date": date(2026, 1, 1), "value": 1.0,
                               "realtime_start": date(2026, 1, 2), "realtime_end": date(9999, 12, 31),
                               "ingested_at": ingested_at}], lake.MACRO_SCHEMA)

    monkeypatch.setattr(fred, "fetch_series", fake_fetch)
    handlers.macro({"series": ["VIXCLS"]})                                # Monday 2026-09-28
    down["on"] = True
    for _ in ("Tuesday", "Wednesday"):
        pipeline["now"]["t"] += timedelta(days=1)
        out = handlers.macro({"series": ["VIXCLS"]})
        assert list(out["failed"]) == ["VIXCLS"] and out["stale"] == {}
    pipeline["now"]["t"] += timedelta(days=1)                              # Thursday
    with pytest.raises(RuntimeError, match=r"not updated in 3 runs.*2026-09-28"):
        handlers.macro({"series": ["VIXCLS"]})
    assert handlers._weekdays_since(date(2026, 10, 30), date(2026, 11, 3)) == 2    # Fri -> Tue: Mon, Tue


def test_account_snapshot_overwrites_one_small_file(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def instruments(method, url, headers, body):         # Robinhood's public instrument data
        symbol = url.rsplit("=", 1)[1]
        asked.append(symbol)
        rows = [{"symbol": symbol, "maintenance_ratio": "0.4500"}] if symbol == "AAA" else []
        return 200, {}, json.dumps({"results": rows}).encode()

    monkeypatch.setattr(handlers, "deps_factory", lambda: dataclasses.replace(pipeline["deps"], http=instruments))
    out = handlers.account_snapshot({})
    assert out == {"positions": 2, "key": "account/latest.json", "calls": 3}
    raw = pipeline["s3"].get_object(Bucket=BUCKET, Key="account/latest.json")["Body"].read().decode()
    snap = json.loads(raw)
    assert snap["account"] == "3210" and "9876543210" not in raw
    assert (snap["type"], snap["cash"], snap["total_value"], snap["buying_power"]) == ("margin", -500.0, 1000.0, 31.47)
    assert snap["positions"] == [                        # closed positions dropped, shorts negative
        {"symbol": "AAA", "quantity": 10.5, "average_buy_price": 100.0, "maintenance_ratio": 0.45},
        {"symbol": "CCC", "quantity": -2.0, "average_buy_price": 50.0, "maintenance_ratio": None}]
    assert asked == ["AAA", "CCC"] and snap["as_of"].startswith("2026-09-28T15:00")
    handlers.account_snapshot({})                        # a rerun overwrites it: no history
    assert pipeline["deps"].lake.keys("account/") == ["account/latest.json"]


def test_account_snapshot_fails_rather_than_guess_a_ratio(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(method, url, headers, body):
        return 403, {}, b"forbidden"

    monkeypatch.setattr(handlers, "deps_factory", lambda: dataclasses.replace(pipeline["deps"], http=refused))
    with pytest.raises(net.HttpError):
        handlers.account_snapshot({})
    assert pipeline["deps"].lake.keys("account/") == []


# ---------------------------------------------------------------------- #
# dividends (Yahoo chart API)
# ---------------------------------------------------------------------- #


def _yahoo(divs: list[tuple[str, float]]) -> bytes:
    """A chart response: ex-dates at 09:30 New York time, as Yahoo stamps them."""
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    events = {}
    for day, amount in divs:
        ts = int(datetime.fromisoformat(f"{day}T09:30").replace(tzinfo=et).timestamp())
        events[str(ts)] = {"amount": amount, "date": ts}
    return json.dumps({"chart": {"result": [{"meta": {}, "events": {"dividends": events}}],
                                 "error": None}}).encode()


def test_dividends_fetch_parses_ex_dates_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    from pm_pipeline import dividends as divs

    calls = []

    def transport(method, url, headers, body):
        calls.append(url)
        if len(calls) == 1:
            return 429, {}, b"slow down"
        return 200, {}, _yahoo([("2024-02-09", 0.95), ("2015-11-10", 0.73)])

    monkeypatch.setattr(net, "_sleep", lambda s: None)
    now = datetime(2026, 10, 6, 12, tzinfo=UTC)
    rows = divs.fetch_dividends("BRK.B", date(2016, 1, 1), date(2026, 10, 6), now, transport=transport)
    assert "/chart/BRK-B?" in calls[0] and len(calls) == 2           # dash for share classes; one retry
    assert rows == [{"symbol": "BRK.B", "ex_date": date(2024, 2, 9), "amount": 0.95,
                     "source": "yahoo", "ingested_at": now}]          # 2015 is outside the window
    with pytest.raises(divs.DividendsError, match="404"):
        divs.fetch_dividends("ZZZZ", date(2016, 1, 1), date(2026, 10, 6), now,
                             transport=lambda *a: (404, {}, b"not found"))


def test_dividends_handler_writes_and_carries_over_failures(pipeline, monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(net, "_sleep", lambda s: None)
    state = {"fail": set()}

    def transport(method, url, headers, body):
        sym = url.split("/chart/")[1].split("?")[0]
        if sym in state["fail"]:
            return 404, {}, b"gone"
        return 200, {}, _yahoo([("2026-03-05", 0.25)] if sym == "AAA" else [("2026-06-20", 1.8), ("2026-09-19", 1.9)])

    pipeline["deps"].http = transport
    out = handlers.dividends({})
    assert out["rows"] == 3 and out["symbols"] == 2 and out["failed"] == {}
    table = pipeline["deps"].lake.get(lake.DIVIDENDS_FILE)
    assert table.schema.equals(lake.DIVIDENDS_SCHEMA)

    # one symbol failing (of a larger list) keeps its previous rows
    state["fail"] = {"SPY"}
    many = ["AAA", "SPY"] + [f"X{i}" for i in range(18)]
    out = handlers.dividends({"symbols": many})
    assert out["carried_over"] == 2 and "SPY" in out["failed"]
    rows = pipeline["deps"].lake.get(lake.DIVIDENDS_FILE).to_pylist()
    assert sorted(r["ex_date"] for r in rows if r["symbol"] == "SPY") == [date(2026, 6, 20), date(2026, 9, 19)]

    # a systematic block writes nothing and fails loudly
    state["fail"] = {"AAA", "SPY"}
    with pytest.raises(RuntimeError, match="kept the previous table"):
        handlers.dividends({})
    assert pipeline["deps"].lake.get(lake.DIVIDENDS_FILE).num_rows == len(rows)


def test_universe_history_start() -> None:
    from pm_pipeline.universe import load_universe

    u = {i.symbol: i for i in load_universe()}
    assert u["OKLO"].history_start == date(2024, 5, 10) and u["LCID"].history_start == date(2021, 7, 26)
    assert u["NVDA"].history_start is None
