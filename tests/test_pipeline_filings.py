"""Offline tests for the filing and alt-data collectors (pipeline/pm_pipeline: sec, finra, net,
the analyst-ratings fetcher and their handlers). HTTP is a fake transport routing by URL;
S3 and SSM are moto; Robinhood is a fake tool caller."""

from __future__ import annotations

import base64
import io
import json
import sys
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from pm_pipeline import collectors, finra, handlers, lake, net, sec  # noqa: E402
from pm_pipeline.robinhood import TokenState, TokenStore  # noqa: E402
from pm_pipeline.universe import Instrument  # noqa: E402

BUCKET = "pm-test-filings"
NOW = datetime(2026, 10, 14, 12, 0, tzinfo=UTC)   # Wednesday 08:00 ET
AAA_CIK = "0000001234"
UNIVERSE = [
    Instrument("AAA", "Aaa", "stock", "Tech", "holding"),
    Instrument("BRK.B", "Berkshire", "stock", "Financials", "peer"),
    Instrument("SPY", "Spy", "etf", "Benchmark ETF", "benchmark"),
    Instrument("VIX", "Vix", "index", "Index", "benchmark"),
]


def _fact(val: float, accn: str, filed: str, end: str, start: str | None = None, **kw) -> dict:
    e = {"val": val, "accn": accn, "filed": filed, "end": end, "fy": 2026, "fp": "Q2", "form": "10-Q", **kw}
    return {**e, "start": start} if start else e


def _facts(*extra: dict) -> dict:
    return {"cik": 1234, "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            _fact(100.0, "0001-26-000001", "2026-08-01", "2026-06-30", "2026-04-01", frame="CY2026Q2"),
            _fact(100.0, "0001-26-000001", "2026-08-01", "2026-06-30", "2026-04-01"),   # listed twice
            *extra]}},
        "Assets": {"units": {"USD": [_fact(900.0, "0001-26-000001", "2026-08-01", "2026-06-30")]}},
    }, "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        _fact(50.0, "0001-26-000001", "2026-08-01", "2026-07-25")]}}}}}


FORM4 = b"""<?xml version="1.0"?>
<ownershipDocument>
  <documentType>4</documentType>
  <issuer><issuerCik>0000001234</issuerCik><issuerTradingSymbol>AAA</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0000000011</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>1</isOfficer>
      <officerTitle>CEO</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0000000012</rptOwnerCik><rptOwnerName>Doe Trust</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isTenPercentOwner>true</isTenPercentOwner></reportingOwnerRelationship>
  </reportingOwner>
  <aff10b5One>0</aff10b5One>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-10-09</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>1000</value></transactionShares>
        <transactionPricePerShare><value>12.5</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
      <postTransactionAmounts><sharesOwnedFollowingTransaction><value>5000</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
    <nonDerivativeHolding><securityTitle><value>Common Stock</value></securityTitle></nonDerivativeHolding>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-10-10-05:00</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>200</value></transactionShares>
        <transactionPricePerShare><value></value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode></transactionAmounts>
      <postTransactionAmounts><sharesOwnedFollowingTransaction><value>4800</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>I</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""


def _submissions(*filings: tuple[str, str, str]) -> dict:
    """(accession, form, filing date) newest first, as SEC lists them."""
    return {"cik": "1234", "filings": {"recent": {
        "accessionNumber": [f[0] for f in filings], "form": [f[1] for f in filings],
        "filingDate": [f[2] for f in filings],
        "primaryDocument": [f"xslF345X06/doc-{f[0]}.xml" for f in filings]}}}


def _tsv(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("\t".join(r) for r in [header, *rows]) + "\n"


def _dataset() -> bytes:
    """A quarter's bulk file: one AAA Form 4 with two transactions (listed out of order),
    a Form 3 and another issuer's Form 4 that must be skipped."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", _tsv(
            ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL", "AFF10B5ONE"],
            [["A-1", "31-JAN-2024", "4", AAA_CIK, "AAA", "1"],
             ["A-2", "01-FEB-2024", "3", AAA_CIK, "AAA", ""],
             ["B-1", "01-FEB-2024", "4", "0000009999", "ZZZ", "0"]]))
        z.writestr("REPORTINGOWNER.tsv", _tsv(
            ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"],
            [["A-1", "0000000011", "Doe Jane", "Director,Officer", "CEO"]]))
        z.writestr("NONDERIV_TRANS.tsv", _tsv(
            ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
             "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS", "DIRECT_INDIRECT_OWNERSHIP"],
            [["A-1", "11", "Common", "29-JAN-2024", "S", "50", "20.0", "D", "950", "D"],
             ["A-1", "10", "Common", "29-JAN-2024", "M", "100", "", "A", "1000", "D"],
             ["B-1", "12", "Common", "29-JAN-2024", "P", "1", "1", "A", "1", "D"]]))
    return buf.getvalue()


class FakeWeb:
    """Canned SEC and FINRA responses by URL; `facts` and `submissions` can change between runs."""

    def __init__(self) -> None:
        self.facts = _facts()
        self.submissions = _submissions(("0001-26-000100", "4", "2026-10-13"), ("0001-26-000050", "10-Q", "2026-10-12"),
                                        ("0001-26-000040", "4", "2026-09-01"))
        self.short: list[dict] = [_short("AAA", "2026-09-15", 1000), _short("SPY", "2026-09-15", 5000)]
        self.urls: list[str] = []

    def __call__(self, method: str, url: str, headers: dict, body: bytes | None):
        self.urls.append(url)
        if url == sec.TICKERS_URL:
            assert "portfolio-manager" in headers["User-Agent"]
            return 200, {}, json.dumps({"0": {"cik_str": 1234, "ticker": "AAA", "title": "Aaa"}}).encode()
        if url == sec.facts_url(AAA_CIK):
            return 200, {}, json.dumps(self.facts).encode()
        if url == sec.submissions_url(AAA_CIK):
            return 200, {}, json.dumps(self.submissions).encode()
        if url.startswith("https://www.sec.gov/Archives/edgar/data/1234/"):
            return 200, {}, FORM4
        if url == sec.dataset_url("2024q1"):
            return 200, {}, _dataset()
        if url == finra.URL:
            query = json.loads(body)
            rows = [r for r in self.short if r["symbolCode"] in query["domainFilters"][0]["values"]
                    and query["dateRangeFilters"][0]["startDate"] <= r["settlementDate"]]
            return (200, {}, json.dumps(rows).encode()) if rows else (204, {}, b"")
        return 404, {}, b"not found"


def _short(symbol: str, day: str, shares: int, revision: str | None = None) -> dict:
    return {"symbolCode": symbol, "settlementDate": day, "currentShortPositionQuantity": shares,
            "previousShortPositionQuantity": shares - 10, "averageDailyVolumeQuantity": 400,
            "daysToCoverQuantity": 2.5, "changePercent": 1.0, "revisionFlag": revision, "stockSplitFlag": None}


class FakeRatings:
    calls = 0

    def initialize(self) -> None:
        pass

    def call_tool(self, name: str, args: dict) -> dict:
        assert name == "get_equity_analyst_ratings"
        self.calls += 1
        return {"data": {"results": [
            {"symbol": s, "ratings": None if s == "BRK.B" else {
                "num_buy_ratings": 10, "num_hold_ratings": 2, "num_sell_ratings": 1, "high_price_target": "30.0",
                "low_price_target": "10.0", "mean_price_target": "20.5", "updated_at": "2026-10-13T01:50:56Z"}}
            for s in args["symbols"]]}}


def _token(exp: float) -> TokenState:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()  # noqa: E731
    return TokenState("client", "https://token.example/", {"access_token": f"{enc({})}.{enc({'exp': exp})}.sig",
                                                           "refresh_token": "r", "expires_in": 100}, obtained_at=exp - 100)


@pytest.fixture
def web() -> FakeWeb:
    return FakeWeb()


@pytest.fixture
def deps(web: FakeWeb, monkeypatch: pytest.MonkeyPatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x", "AWS_DEFAULT_REGION": "us-east-1"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(net, "_sleep", lambda s: None)
    clock = {"t": NOW}
    with moto.mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket=BUCKET)
        tokens = TokenStore("/pm/test/oauth", boto3.client("ssm"))
        tokens.save(_token(NOW.timestamp() + 5 * 86400))
        d = handlers.Deps(lake=lake.Lake(BUCKET, s3), tokens=tokens, mcp_factory=lambda token: FakeRatings(),
                          fred_key=lambda: "", universe=UNIVERSE, clock=lambda: clock["t"], refresh_below_s=0,
                          http=web, sec_contact="ops@example.com")
        monkeypatch.setattr(handlers, "deps_factory", lambda: d)
        yield d


# ---------------------------------------------------------------------- #
# net.py
# ---------------------------------------------------------------------- #


def test_fetch_retries_transient_failures_and_accepts_any_success(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(net, "_sleep", waits.append)
    replies = iter([(503, {}, b"busy"), (204, {}, b"")])
    assert net.fetch("https://x/", transport=lambda *a: next(replies)) == b""
    assert waits == [2.0]
    with pytest.raises(net.HttpError, match="HTTP 404 from https://x/"):
        net.fetch("https://x/?key=secret", transport=lambda *a: (404, {}, b"nope"))


# ---------------------------------------------------------------------- #
# sec.py
# ---------------------------------------------------------------------- #


def test_facts_table_keeps_one_row_per_fact_and_filing() -> None:
    t = sec.facts_table("AAA", AAA_CIK, _facts(), NOW)
    rows = {(r["taxonomy"], r["concept"]): r for r in t.to_pylist()}
    assert t.num_rows == 3 and t.schema == lake.FUNDAMENTALS_SCHEMA
    rev = rows[("us-gaap", "Revenues")]
    assert (rev["period_start"], rev["period_end"], rev["filed"]) == (date(2026, 4, 1), date(2026, 6, 30), date(2026, 8, 1))
    assert rev["frame"] == "CY2026Q2" and rev["fiscal_period"] == "Q2"
    assert rows[("us-gaap", "Assets")]["period_start"] is None          # a balance: an instant
    assert rows[("dei", "EntityCommonStockSharesOutstanding")]["unit"] == "shares"


def test_recent_form4s_picks_insider_filings_and_points_at_the_raw_xml() -> None:
    subs = _submissions(("0001-26-000100", "4", "2026-10-13"), ("0001-26-000099", "4/A", "2026-10-08"),
                        ("0001-26-000050", "10-Q", "2026-10-12"), ("0001-26-000040", "4", "2026-09-01"))
    got = sec.recent_form4s(subs, date(2026, 10, 7))
    assert [(f.accession, f.form) for f in got] == [("0001-26-000100", "4"), ("0001-26-000099", "4/A")]
    assert got[0].url == "https://www.sec.gov/Archives/edgar/data/1234/000126000100/doc-0001-26-000100.xml"


def test_form4_rows_read_every_transaction_and_owner() -> None:
    f = sec.Filing(AAA_CIK, "0001-26-000100", "4", date(2026, 10, 13), "https://x")
    rows = sec.form4_rows(FORM4, "AAA", f, NOW)
    assert [r["line"] for r in rows] == [1, 2]            # the holding in between is not a transaction
    buy, sale = rows
    assert (buy["transaction_code"], buy["shares"], buy["price"], buy["acquired_disposed"]) == ("P", 1000.0, 12.5, "A")
    assert buy["owner_name"] == "Doe Jane; Doe Trust" and buy["owner_cik"] == "0000000011"
    assert (buy["owner_relationship"], buy["officer_title"]) == ("Director,Officer", "CEO")
    assert buy["aff10b5one"] is False and buy["filing_date"] == date(2026, 10, 13)
    assert sale["price"] is None and sale["ownership"] == "I" and sale["transaction_date"] == date(2026, 10, 10)
    assert lake.to_table(rows, lake.INSIDER_SCHEMA).num_rows == 2


def test_dataset_rows_match_the_form4_rows() -> None:
    rows = sec.dataset_rows(_dataset(), {AAA_CIK: "AAA"}, NOW)
    assert [(r["accession"], r["line"], r["transaction_code"]) for r in rows] == [("A-1", 1, "M"), ("A-1", 2, "S")]
    m = rows[0]
    assert m["filing_date"] == date(2024, 1, 31) and m["transaction_date"] == date(2024, 1, 29)
    assert m["price"] is None and m["aff10b5one"] is True and m["source"] == "sec-dataset"
    assert set(rows[0]) == set(lake.INSIDER_SCHEMA.names)


# ---------------------------------------------------------------------- #
# finra.py, analyst ratings
# ---------------------------------------------------------------------- #


def test_short_interest_pages_through_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(finra, "PAGE", 2)
    pages = [[_short("AAA", "2026-08-29", 1), _short("AAA", "2026-09-15", 2)], [_short("AAA", "2026-09-30", 3)]]
    offsets = []

    def transport(method, url, headers, body):
        offsets.append(json.loads(body)["offset"])
        return 200, {}, json.dumps(pages[len(offsets) - 1]).encode()

    rows = finra.fetch_short_interest(["AAA"], date(2026, 8, 1), date(2026, 10, 1), NOW, transport=transport)
    assert offsets == [0, 2] and [r["short_shares"] for r in rows] == [1, 2, 3]
    assert finra.fetch_short_interest(["ZZZ"], date(2026, 8, 1), date(2026, 10, 1), NOW,
                                      transport=lambda *a: (204, {}, b"")) == []


def test_short_interest_asks_in_windows() -> None:
    windows = []

    def transport(method, url, headers, body):
        r = json.loads(body)["dateRangeFilters"][0]
        windows.append((r["startDate"], r["endDate"]))
        return 204, {}, b""

    finra.fetch_short_interest(["AAA"], date(2025, 1, 1), date(2025, 12, 31), NOW, transport=transport)
    assert windows == [("2025-01-01", "2025-06-29"), ("2025-06-30", "2025-12-26"), ("2025-12-27", "2025-12-31")]


def test_analyst_ratings_skip_symbols_without_coverage() -> None:
    rows = collectors.fetch_analyst_ratings(FakeRatings(), ["AAA", "BRK.B"], date(2026, 10, 14), NOW)
    assert [r["symbol"] for r in rows] == ["AAA"]
    assert (rows[0]["buy"], rows[0]["target_mean"]) == (10, 20.5)
    assert rows[0]["updated_at"] == datetime(2026, 10, 13, 1, 50, 56, tzinfo=UTC)


# ---------------------------------------------------------------------- #
# handlers
# ---------------------------------------------------------------------- #


def test_fundamentals_only_ever_add_filings(deps, web: FakeWeb) -> None:
    out = handlers.fundamentals({})
    assert out["rows"] == 3 and out["filings_added"] == 1 and out["not_on_edgar"] == ["BRK.B"]
    first = deps.lake.get(lake.FUNDAMENTALS_FILE)
    # a 10-Q/A restates revenue: a new filing, added next to the original, which stays as it was
    web.facts = _facts(_fact(95.0, "0001-26-000002", "2026-09-10", "2026-06-30", "2026-04-01", form="10-Q/A"))
    out = handlers.fundamentals({})
    t = deps.lake.get(lake.FUNDAMENTALS_FILE)
    assert out["filings_added"] == 1 and t.num_rows == 4
    assert t.slice(0, 3).equals(first)
    revenue = sorted((r["filed"], r["value"]) for r in t.to_pylist() if r["concept"] == "Revenues")
    assert revenue == [(date(2026, 8, 1), 100.0), (date(2026, 9, 10), 95.0)]
    assert handlers.fundamentals({})["filings_added"] == 0


def test_fundamentals_fail_without_writing_when_sec_refuses(deps, web: FakeWeb, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web, "facts", None)
    monkeypatch.setattr(sec, "facts_table", lambda *a: (_ for _ in ()).throw(RuntimeError("HTTP 403")))
    with pytest.raises(RuntimeError, match="1 of 1 symbols failed"):
        handlers.fundamentals({})
    assert not deps.lake.exists(lake.FUNDAMENTALS_FILE)


def test_insider_trades_add_new_filings_from_the_past_week(deps, web: FakeWeb) -> None:
    out = handlers.insider_trades({})
    assert out["filings_added"] == 1 and out["rows"] == 2      # the 10-Q and the September filing are skipped
    xml_requests = [u for u in web.urls if "/Archives/" in u]
    assert len(xml_requests) == 1
    handlers.insider_trades({})                                # nothing new: the filing isn't fetched again
    assert [u for u in web.urls if "/Archives/" in u] == xml_requests
    out = handlers.insider_trades({"quarters": ["2024q1"]})    # history from the bulk file
    t = deps.lake.get(lake.INSIDER_FILE).to_pylist()
    assert out["filings_added"] == 1 and len(t) == 4
    assert {r["source"] for r in t} == {"sec-form4", "sec-dataset"}


def test_short_interest_keeps_the_replaced_table_when_finra_revises(deps, web: FakeWeb) -> None:
    out = handlers.short_interest({})
    assert out["rows"] == 2 and out["history_kept"] is None and out["start"] == "2026-06-16"
    assert handlers.short_interest({})["history_kept"] is None          # same figures: nothing kept
    web.short = [_short("AAA", "2026-09-15", 1100, revision="R"), _short("SPY", "2026-09-15", 5000),
                 _short("AAA", "2026-09-30", 1200)]
    out = handlers.short_interest({})
    assert out["rows"] == 3 and out["history_kept"] is not None
    kept = deps.lake.get(lake.history_key(lake.SHORT_INTEREST, out["history_kept"]))
    assert 1000 in kept.column("short_shares").to_pylist()


def test_analyst_ratings_write_a_dated_snapshot(deps) -> None:
    out = handlers.analyst_ratings({})
    assert out["rows"] == 1 and out["key"] == "analyst_ratings/dt=2026-10-14/analyst_ratings.parquet"
    t = deps.lake.get(out["key"])
    assert t.column("snapshot_date").to_pylist() == [date(2026, 10, 14)] and t.schema == lake.ANALYST_SCHEMA


def test_append_new_filings_never_touches_stored_rows() -> None:
    old = pa.table({"accession": ["a", "a", "b"], "v": [1, 2, 3]})
    new = pa.table({"accession": ["a", "b", "c", "c"], "v": [9, 9, 4, 5]})
    table, added = lake.append_new_filings(old, new)
    assert added == 1 and table.to_pydict() == {"accession": ["a", "a", "b", "c", "c"], "v": [1, 2, 3, 4, 5]}
