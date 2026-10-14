"""SEC EDGAR: company fundamentals (XBRL facts) and insider trades (Form 4), free and point-in-time.

    ciks = ticker_ciks(headers)                                    # symbol -> 10-digit CIK
    facts_table("NVDA", cik, fetch_json(facts_url(cik), headers), now)
    filings = recent_form4s(fetch_json(submissions_url(cik), headers), since)
    form4_rows(fetch(f.url, headers), "NVDA", f, now)              # one filing, as published
    dataset_rows(zip_bytes, {cik: "NVDA"}, now)                    # a quarter's bulk file

Every value carries the day its filing became public (`filed`, `filing_date`), which
is what makes a backtest point-in-time: on day t only filings made public by t count.
SEC asks for a User-Agent naming a contact and at most 10 requests a second
(https://www.sec.gov/os/accessing-edgar-data); `REQUEST_PAUSE_S` keeps under that.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from xml.etree import ElementTree

import pyarrow as pa

from pm_pipeline import lake, net
from pm_pipeline.robinhood import Transport, urllib_transport

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
DATASET_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{quarter}_form345.zip"
REQUEST_PAUSE_S = 0.12
INSIDER_FORMS = ("4", "4/A")


def headers(contact: str) -> dict[str, str]:
    return {"User-Agent": f"portfolio-manager data pipeline {contact}", "Accept-Encoding": "identity"}


def fetch(url: str, hdrs: dict[str, str], transport: Transport = urllib_transport) -> bytes:
    """One polite request: pauses first, so a loop of calls stays under SEC's rate limit."""
    net.pause(REQUEST_PAUSE_S)
    return net.fetch(url, headers=hdrs, transport=transport)


def fetch_json(url: str, hdrs: dict[str, str], transport: Transport = urllib_transport) -> Any:
    return json.loads(fetch(url, hdrs, transport))


def ticker_ciks(hdrs: dict[str, str], transport: Transport = urllib_transport) -> dict[str, str]:
    """Today's ticker -> CIK map (BRK.B written as in the universe). The CIK identifies the
    company, so its whole filing history follows it through ticker changes."""
    data = fetch_json(TICKERS_URL, hdrs, transport)
    return {row["ticker"].replace("-", "."): f"{int(row['cik_str']):010d}" for row in data.values()}


def facts_url(cik: str) -> str:
    return FACTS_URL.format(cik=cik)


def submissions_url(cik: str) -> str:
    return SUBMISSIONS_URL.format(cik=cik)


# ---------------------------------------------------------------------- #
# Fundamentals
# ---------------------------------------------------------------------- #


def _day(text: str | None) -> date | None:
    """A date, ignoring a timezone suffix some filers add (2026-05-13-05:00)."""
    return date.fromisoformat(text[:10]) if text else None


def facts_table(symbol: str, cik: str, facts: dict[str, Any], ingested_at: datetime) -> pa.Table:
    """Every fact in a companyfacts document, one row per fact and filing. A number repeated in
    later filings (last year's revenue in this year's 10-K) appears once per filing, so the first
    filing that reported a value is the one to use as of a past day."""
    cols: dict[str, list[Any]] = {name: [] for name in lake.FUNDAMENTALS_SCHEMA.names}
    seen: set[tuple] = set()
    for taxonomy, concepts in (facts.get("facts") or {}).items():
        for concept, body in concepts.items():
            for unit, entries in (body.get("units") or {}).items():
                for e in entries:
                    key = (e["accn"], taxonomy, concept, unit, e.get("start"), e["end"])
                    if key in seen:  # the same fact listed twice (e.g. under two frames)
                        continue
                    seen.add(key)
                    for name, value in (("symbol", symbol), ("cik", cik), ("taxonomy", taxonomy),
                                        ("concept", concept), ("unit", unit),
                                        ("period_start", _day(e.get("start"))), ("period_end", _day(e["end"])),
                                        ("value", float(e["val"])), ("fiscal_year", e.get("fy")),
                                        ("fiscal_period", e.get("fp")), ("form", e.get("form")),
                                        ("filed", _day(e["filed"])), ("accession", e["accn"]),
                                        ("frame", e.get("frame")), ("ingested_at", ingested_at)):
                        cols[name].append(value)
    return pa.table(cols, schema=lake.FUNDAMENTALS_SCHEMA)


# ---------------------------------------------------------------------- #
# Insider trades: one filing at a time (recent days)
# ---------------------------------------------------------------------- #


@dataclass(frozen=True)
class Filing:
    cik: str
    accession: str
    form: str
    filing_date: date
    url: str


def recent_form4s(submissions: dict[str, Any], since: date) -> list[Filing]:
    """Form 4 filings about this issuer made public on or after `since` (the submissions
    document lists the latest ~1,000 filings, far more than a week of them)."""
    cik = f"{int(submissions['cik']):010d}"
    recent = submissions["filings"]["recent"]
    out = []
    for accession, form, filed, doc in zip(recent["accessionNumber"], recent["form"], recent["filingDate"],
                                           recent["primaryDocument"], strict=True):
        if form in INSIDER_FORMS and date.fromisoformat(filed) >= since:
            # the primary document is the XSL-rendered page; the raw XML sits next to it
            url = ARCHIVE_URL.format(cik=int(cik), accession=accession.replace("-", ""),
                                     document=doc.rsplit("/", 1)[-1])
            out.append(Filing(cik, accession, form, date.fromisoformat(filed), url))
    return out


def _text(node: ElementTree.Element | None, path: str) -> str | None:
    found = node.find(path) if node is not None else None
    text = found.text.strip() if found is not None and found.text else ""
    return text or None


def _number(text: str | None) -> float | None:
    return float(text) if text not in (None, "") else None


def _flag(text: str | None) -> bool | None:
    """SEC writes booleans as 1/0 or true/false; blank means not reported."""
    if text is None or text == "":
        return None
    return text.lower() in ("1", "true")


def _relationship(rel: ElementTree.Element | None) -> str | None:
    names = [name for tag, name in (("isDirector", "Director"), ("isOfficer", "Officer"),
                                    ("isTenPercentOwner", "TenPercentOwner"), ("isOther", "Other"))
             if _flag(_text(rel, tag))]
    return ",".join(names) or None


def form4_rows(xml: bytes, symbol: str, filing: Filing, ingested_at: datetime) -> list[dict[str, Any]]:
    """The non-derivative transactions of one Form 4, in filing order."""
    doc = ElementTree.fromstring(xml)
    owners = doc.findall("reportingOwner")
    first = owners[0] if owners else None
    rel = first.find("reportingOwnerRelationship") if first is not None else None
    common = {
        "symbol": symbol, "issuer_cik": filing.cik, "accession": filing.accession, "form": filing.form,
        "filing_date": filing.filing_date,
        "owner_cik": _text(first, "reportingOwnerId/rptOwnerCik"),
        "owner_name": "; ".join(n for o in owners if (n := _text(o, "reportingOwnerId/rptOwnerName"))) or None,
        "owner_relationship": _relationship(rel), "officer_title": _text(rel, "officerTitle"),
        "aff10b5one": _flag(_text(doc, "aff10b5One")), "source": "sec-form4", "ingested_at": ingested_at,
    }
    rows = []
    for line, t in enumerate(doc.findall("nonDerivativeTable/nonDerivativeTransaction"), start=1):
        rows.append({**common, "line": line,
                     "security_title": _text(t, "securityTitle/value"),
                     "transaction_date": _day(_text(t, "transactionDate/value")),
                     "transaction_code": _text(t, "transactionCoding/transactionCode"),
                     "shares": _number(_text(t, "transactionAmounts/transactionShares/value")),
                     "price": _number(_text(t, "transactionAmounts/transactionPricePerShare/value")),
                     "acquired_disposed": _text(t, "transactionAmounts/transactionAcquiredDisposedCode/value"),
                     "shares_after": _number(_text(t, "postTransactionAmounts/sharesOwnedFollowingTransaction/value")),
                     "ownership": _text(t, "ownershipNature/directOrIndirectOwnership/value")})
    return rows


# ---------------------------------------------------------------------- #
# Insider trades: a quarter's bulk file (history)
# ---------------------------------------------------------------------- #


def dataset_url(quarter: str) -> str:
    """quarter like '2016q1'."""
    return DATASET_URL.format(quarter=quarter)


def _dataset_day(text: str) -> date | None:
    """The bulk files write dates as 31-JAN-2024."""
    return datetime.strptime(text, "%d-%b-%Y").date() if text else None


def _tsv(z: zipfile.ZipFile, name: str) -> csv.DictReader:
    return csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8"), delimiter="\t",
                          quoting=csv.QUOTE_NONE)


def dataset_rows(zip_bytes: bytes, symbols_by_cik: dict[str, str], ingested_at: datetime) -> list[dict[str, Any]]:
    """The Form 4 non-derivative transactions of the issuers in `symbols_by_cik`, from one
    quarter's SEC insider-transactions data set, in the same rows form4_rows makes."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    filings = {r["ACCESSION_NUMBER"]: r for r in _tsv(z, "SUBMISSION.tsv")
               if r["DOCUMENT_TYPE"] in INSIDER_FORMS and r["ISSUERCIK"] in symbols_by_cik}
    owners: dict[str, list[dict[str, str]]] = {}
    for r in _tsv(z, "REPORTINGOWNER.tsv"):
        if r["ACCESSION_NUMBER"] in filings:
            owners.setdefault(r["ACCESSION_NUMBER"], []).append(r)
    lines: dict[str, list[dict[str, str]]] = {}
    for r in _tsv(z, "NONDERIV_TRANS.tsv"):
        if r["ACCESSION_NUMBER"] in filings:
            lines.setdefault(r["ACCESSION_NUMBER"], []).append(r)
    rows = []
    for accession, trans in lines.items():
        f = filings[accession]
        own = owners.get(accession, [])
        first = own[0] if own else {}
        common = {
            "symbol": symbols_by_cik[f["ISSUERCIK"]], "issuer_cik": f["ISSUERCIK"], "accession": accession,
            "form": f["DOCUMENT_TYPE"], "filing_date": _dataset_day(f["FILING_DATE"]),
            "owner_cik": first.get("RPTOWNERCIK") or None,
            "owner_name": "; ".join(o["RPTOWNERNAME"] for o in own if o["RPTOWNERNAME"]) or None,
            "owner_relationship": first.get("RPTOWNER_RELATIONSHIP") or None,
            "officer_title": first.get("RPTOWNER_TITLE") or None,
            "aff10b5one": _flag(f.get("AFF10B5ONE")), "source": "sec-dataset", "ingested_at": ingested_at,
        }
        # the surrogate key follows the order of the transactions in the filing
        for line, t in enumerate(sorted(trans, key=lambda r: int(r["NONDERIV_TRANS_SK"])), start=1):
            rows.append({**common, "line": line,
                         "security_title": t["SECURITY_TITLE"] or None,
                         "transaction_date": _dataset_day(t["TRANS_DATE"]),
                         "transaction_code": t["TRANS_CODE"] or None,
                         "shares": _number(t["TRANS_SHARES"]),
                         "price": _number(t["TRANS_PRICEPERSHARE"]),
                         "acquired_disposed": t["TRANS_ACQUIRED_DISP_CD"] or None,
                         "shares_after": _number(t["SHRS_OWND_FOLWNG_TRANS"]),
                         "ownership": t["DIRECT_INDIRECT_OWNERSHIP"] or None})
    return rows
