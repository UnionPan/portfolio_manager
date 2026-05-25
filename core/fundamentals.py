"""Fundamentals from SEC XBRL.

We pull structured financial concepts from SEC's XBRL *companyfacts* API
(`data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json`) rather than scraping 10-K
HTML. The companyfacts endpoint returns every us-gaap / dei concept the company
has ever tagged, with values across all periods and filings — far more reliable
than parsing prose, and already machine-readable.

The hard parts, and how we handle them:

- **Tag drift.** Companies change which us-gaap tag they use over time (e.g.
  `Revenues` → `RevenueFromContractWithCustomerExcludingAssessedTax` after
  ASC 606). Each line item maps to a *list* of candidate tags; we take the
  first that has data.
- **Duration vs instant concepts.** Income-statement and cash-flow items are
  *durations* (a value for start→end); balance-sheet items are *instants* (a
  value at a single date). We separate them and, for annual figures, keep
  durations whose period is ~1 year and align instants to the fiscal-year-end
  dates.
- **Amendments / duplicates.** The same (concept, period) can appear from an
  original 10-K and its amendments. We keep the most-recently-*filed* value.

What this module does NOT do: it doesn't audit the numbers, reconcile to GAAP
totals, or handle every edge case in the taxonomy. It's a pragmatic extractor
good enough for screening ratios and a back-of-envelope DCF — explicitly not a
replacement for reading the actual filing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

import pandas as pd
import requests
from loguru import logger

from core.cache import parquet_cache  # noqa: F401  (kept for symmetry / future use)
from core.data import _edgar_headers, ticker_to_cik

Freq = Literal["annual", "quarterly"]
Kind = Literal["duration", "instant"]

# ---------------------------------------------------------------------- #
# Concept maps: line item -> (candidate us-gaap tags, kind)
# ---------------------------------------------------------------------- #

INCOME_CONCEPTS: dict[str, tuple[list[str], Kind]] = {
    "revenue": (
        ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
        "duration",
    ),
    "cost_of_revenue": (["CostOfRevenue", "CostOfGoodsAndServicesSold"], "duration"),
    "gross_profit": (["GrossProfit"], "duration"),
    "operating_income": (["OperatingIncomeLoss"], "duration"),
    "net_income": (["NetIncomeLoss"], "duration"),
    "rd_expense": (["ResearchAndDevelopmentExpense"], "duration"),
    "interest_expense": (["InterestExpense", "InterestExpenseNonoperating"], "duration"),
    "income_tax": (["IncomeTaxExpenseBenefit"], "duration"),
}

BALANCE_CONCEPTS: dict[str, tuple[list[str], Kind]] = {
    "total_assets": (["Assets"], "instant"),
    "total_liabilities": (["Liabilities"], "instant"),
    "equity": (
        ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
        "instant",
    ),
    "cash": (
        ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
        "instant",
    ),
    "current_assets": (["AssetsCurrent"], "instant"),
    "current_liabilities": (["LiabilitiesCurrent"], "instant"),
    "long_term_debt": (["LongTermDebtNoncurrent", "LongTermDebt"], "instant"),
    "current_debt": (["LongTermDebtCurrent", "DebtCurrent"], "instant"),
}

CASHFLOW_CONCEPTS: dict[str, tuple[list[str], Kind]] = {
    "operating_cash_flow": (
        [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
        "duration",
    ),
    "capex": (["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"], "duration"),
    "depreciation_amortization": (
        ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization"],
        "duration",
    ),
    "dividends_paid": (["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"], "duration"),
}

# Banks and insurers don't report revenue/COGS/gross profit the way industrials
# do. Their P&L is built from interest and fee income, non-interest income, and
# (for insurers) premiums. We use a separate income map for SIC 6000-6999 filers
# and a separate ratio set; balance-sheet and cash-flow maps are reused as-is.
FINANCIAL_INCOME_CONCEPTS: dict[str, tuple[list[str], Kind]] = {
    "revenue": (
        ["Revenues", "RevenuesNetOfInterestExpense", "InterestAndDividendIncomeOperating"],
        "duration",
    ),
    "interest_income": (
        ["InterestAndDividendIncomeOperating", "InterestAndFeeIncomeLoansAndLeases",
         "InterestIncomeOperating"],
        "duration",
    ),
    "interest_expense": (["InterestExpense", "InterestExpenseNonoperating"], "duration"),
    "net_interest_income": (
        ["InterestIncomeExpenseNet", "InterestIncomeExpenseAfterProvisionForLoanLoss"],
        "duration",
    ),
    "noninterest_income": (["NoninterestIncome"], "duration"),
    "noninterest_expense": (["NoninterestExpense"], "duration"),
    "provision_for_credit_losses": (
        ["ProvisionForLoanLeaseAndOtherLosses", "ProvisionForLoanAndLeaseLosses",
         "ProvisionForCreditLossExpenseReversal"],
        "duration",
    ),
    # Insurance-specific (NaN for banks; harmless)
    "premiums_earned": (["PremiumsEarnedNet", "PremiumsEarnedNetPropertyAndCasualty"], "duration"),
    "net_investment_income": (["NetInvestmentIncome"], "duration"),
    "operating_income": (["OperatingIncomeLoss"], "duration"),
    "income_tax": (["IncomeTaxExpenseBenefit"], "duration"),
    "net_income": (["NetIncomeLoss"], "duration"),
}

# Strong signals that a filer is a bank/insurer (us-gaap tags rarely used by
# industrials). Presence of any one flips the income template to the financial
# map. Kept conservative — `InterestExpense` alone is NOT a signal (everyone
# carries debt), so it's excluded here.
_FINANCIAL_SIGNAL_TAGS = (
    "InterestAndDividendIncomeOperating",
    "InterestAndFeeIncomeLoansAndLeases",
    "InterestIncomeExpenseNet",
    "NoninterestIncome",
    "NoninterestExpense",
    "PremiumsEarnedNet",
    "PolicyholderBenefitsAndClaimsIncurredNet",
)

# Annual duration period length window (days). 10-K covers a full fiscal year.
_ANNUAL_DAYS = (350, 380)
# Quarterly window.
_QUARTER_DAYS = (80, 100)


# ---------------------------------------------------------------------- #
# Raw fetch
# ---------------------------------------------------------------------- #


def get_company_facts(ticker: str) -> dict:
    """Raw SEC XBRL companyfacts JSON for a ticker.

    Not parquet-cached (it's a nested dict, not tabular); SEC is fast and we
    only call it a handful of times per session. Resolve ticker→CIK via the
    shared `core.data.ticker_to_cik`.
    """
    cik = ticker_to_cik(ticker)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    logger.info(f"fetching companyfacts for {ticker} (CIK {cik})")
    r = requests.get(url, headers=_edgar_headers(), timeout=30)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------- #
# Concept extraction
# ---------------------------------------------------------------------- #


def _entries(facts: dict, tags: list[str], taxonomy: str = "us-gaap") -> list[dict]:
    """Return the unit entries for the first candidate tag that has data.

    Prefers USD units; falls back to 'shares' or the first available unit.
    """
    block = facts.get("facts", {}).get(taxonomy, {})
    for tag in tags:
        if tag in block:
            units = block[tag].get("units", {})
            for unit_key in ("USD", "shares", "USD/shares"):
                if unit_key in units:
                    return units[unit_key]
            if units:  # any unit
                return next(iter(units.values()))
    return []


def _annual_duration(entries: list[dict], day_window: tuple[int, int]) -> pd.Series:
    """Series of annual flows: keep entries spanning ~1 year, dedup by latest filed."""
    lo, hi = day_window
    by_end: dict[pd.Timestamp, dict] = {}
    for e in entries:
        if "start" not in e or "end" not in e:
            continue
        start, end = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        is_annual = lo <= (end - start).days <= hi
        newer = end not in by_end or e.get("filed", "") > by_end[end].get("filed", "")
        if is_annual and newer:
            by_end[end] = e
    return pd.Series({k: float(v["val"]) for k, v in by_end.items()}).sort_index()


def _instant(entries: list[dict]) -> pd.Series:
    """Series of point-in-time values (balance sheet), dedup by latest filed."""
    by_end: dict[pd.Timestamp, dict] = {}
    for e in entries:
        if "start" in e:  # duration, skip
            continue
        end = pd.Timestamp(e["end"])
        if end not in by_end or e.get("filed", "") > by_end[end].get("filed", ""):
            by_end[end] = e
    return pd.Series({k: float(v["val"]) for k, v in by_end.items()}).sort_index()


def _build_statement(
    facts: dict,
    concept_map: dict[str, tuple[list[str], Kind]],
    period_ends: pd.DatetimeIndex | None,
    day_window: tuple[int, int],
    tolerance_days: int = 8,
) -> pd.DataFrame:
    """Assemble a statement DataFrame (columns = line items, index = period ends).

    Duration concepts define the period-end index (from the first concept that
    yields any annual data) unless `period_ends` is passed in. Instant concepts
    are aligned to those period-end dates within `tolerance_days`.
    """
    duration_series: dict[str, pd.Series] = {}
    instant_series: dict[str, pd.Series] = {}
    for item, (tags, kind) in concept_map.items():
        entries = _entries(facts, tags)
        if not entries:
            continue
        if kind == "duration":
            duration_series[item] = _annual_duration(entries, day_window)
        else:
            instant_series[item] = _instant(entries)

    # Establish the period-end index from durations if not supplied
    if period_ends is None:
        all_ends: set[pd.Timestamp] = set()
        for s in duration_series.values():
            all_ends.update(s.index)
        period_ends = pd.DatetimeIndex(sorted(all_ends))

    df = pd.DataFrame(index=period_ends)
    for item, s in duration_series.items():
        df[item] = s.reindex(period_ends)
    # Align instants to nearest period-end within tolerance
    for item, s in instant_series.items():
        aligned = []
        for pe in period_ends:
            close = s.index[(s.index >= pe - timedelta(days=tolerance_days))
                            & (s.index <= pe + timedelta(days=tolerance_days))]
            aligned.append(float(s.loc[close].iloc[-1]) if len(close) else float("nan"))
        df[item] = aligned
    return df.sort_index()


def _has_any_tag(facts: dict, tags: tuple[str, ...], taxonomy: str = "us-gaap") -> bool:
    block = facts.get("facts", {}).get(taxonomy, {})
    return any(tag in block for tag in tags)


def detect_filer_type(facts: dict) -> Literal["general", "financial"]:
    """Classify a filer from its XBRL tags: 'financial' (bank/insurer) or
    'general'. Used to pick the income-statement template and ratio set."""
    return "financial" if _has_any_tag(facts, _FINANCIAL_SIGNAL_TAGS) else "general"


def _shares_outstanding(facts: dict) -> pd.Series:
    """Common shares outstanding over time (instant), from dei then us-gaap."""
    entries = _entries(facts, ["EntityCommonStockSharesOutstanding"], taxonomy="dei")
    if not entries:
        entries = _entries(facts, ["CommonStockSharesOutstanding"], taxonomy="us-gaap")
    return _instant(entries)


# ---------------------------------------------------------------------- #
# Fundamentals container
# ---------------------------------------------------------------------- #


@dataclass
class Fundamentals:
    ticker: str
    cik: str
    entity_name: str
    income_statement: pd.DataFrame
    balance_sheet: pd.DataFrame
    cash_flow: pd.DataFrame
    shares: pd.Series  # shares outstanding over time
    filer_type: Literal["general", "financial"] = "general"

    @property
    def free_cash_flow(self) -> pd.Series:
        """Operating cash flow minus capex, per period. Capex is reported as a
        positive outflow in XBRL, so we subtract it."""
        ocf = self.cash_flow.get("operating_cash_flow")
        capex = self.cash_flow.get("capex")
        if ocf is None:
            return pd.Series(dtype=float)
        if capex is None:
            return ocf
        return ocf - capex

    @property
    def ebitda(self) -> pd.Series:
        """EBITDA ≈ operating income + D&A. Falls back to operating income."""
        op = self.income_statement.get("operating_income")
        da = self.cash_flow.get("depreciation_amortization")
        if op is None:
            return pd.Series(dtype=float)
        if da is None:
            return op
        return op + da.reindex(op.index)

    @property
    def net_debt(self) -> pd.Series:
        """Total debt minus cash. Negative = net cash position.

        Missing columns default to a zero Series *aligned to the balance-sheet
        index* — not an empty Series, which would misalign and produce all-NaN.
        """
        bs = self.balance_sheet
        idx = bs.index
        zero = pd.Series(0.0, index=idx)
        ltd = bs["long_term_debt"] if "long_term_debt" in bs.columns else zero
        cur = bs["current_debt"] if "current_debt" in bs.columns else zero
        cash = bs["cash"] if "cash" in bs.columns else zero
        total_debt = ltd.fillna(0) + cur.fillna(0)
        return total_debt - cash.fillna(0)

    def latest(self) -> dict[str, float]:
        """Most-recent annual snapshot of the headline items, as a flat dict."""
        out: dict[str, float] = {}
        for stmt in (self.income_statement, self.balance_sheet, self.cash_flow):
            if not stmt.empty:
                for col in stmt.columns:
                    s = stmt[col].dropna()
                    if len(s):
                        out[col] = float(s.iloc[-1])
        for name, series in (("free_cash_flow", self.free_cash_flow),
                             ("ebitda", self.ebitda), ("net_debt", self.net_debt)):
            s = series.dropna()
            if len(s):
                out[name] = float(s.iloc[-1])
        sh = self.shares.dropna()
        if len(sh):
            out["shares_outstanding"] = float(sh.iloc[-1])
        return out


def get_fundamentals(ticker: str, freq: Freq = "annual") -> Fundamentals:
    """Pull and assemble fundamentals for a ticker from SEC XBRL.

    `freq='annual'` uses 10-K-scale (~365-day) durations; `'quarterly'` uses
    ~90-day durations. Annual is far cleaner and is the default.
    """
    ticker = ticker.upper().strip()
    facts = get_company_facts(ticker)
    return fundamentals_from_facts(ticker, facts, freq=freq)


def fundamentals_from_facts(ticker: str, facts: dict, freq: Freq = "annual") -> Fundamentals:
    """Pure assembly from an already-fetched companyfacts dict. Separated from
    the network call so it can be unit-tested with a fixture.

    The income-statement template is chosen by `detect_filer_type`: banks and
    insurers use `FINANCIAL_INCOME_CONCEPTS` (interest/non-interest income,
    provisions, premiums) instead of the industrial revenue/COGS template.
    """
    window = _ANNUAL_DAYS if freq == "annual" else _QUARTER_DAYS
    filer_type = detect_filer_type(facts)
    income_map = FINANCIAL_INCOME_CONCEPTS if filer_type == "financial" else INCOME_CONCEPTS
    income = _build_statement(facts, income_map, None, window)
    cashflow = _build_statement(facts, CASHFLOW_CONCEPTS, None, window)
    # Anchor the balance sheet to the income statement's period ends
    bs_ends = income.index if not income.empty else None
    balance = _build_statement(facts, BALANCE_CONCEPTS, bs_ends, window)
    return Fundamentals(
        ticker=ticker,
        cik=str(facts.get("cik", "")),
        entity_name=facts.get("entityName", ""),
        income_statement=income,
        balance_sheet=balance,
        cash_flow=cashflow,
        shares=_shares_outstanding(facts),
        filer_type=filer_type,
    )


# ---------------------------------------------------------------------- #
# Ratios
# ---------------------------------------------------------------------- #


def _safe_div(a: float | None, b: float | None) -> float:
    """Divide, returning NaN on missing data or zero denominator."""
    if a is None or b is None:
        return float("nan")
    try:
        return float(a) / float(b) if b != 0 else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def financial_ratios(
    fund: Fundamentals,
    price: float | None = None,
    market_cap: float | None = None,
) -> pd.Series:
    """Headline ratios from the latest annual snapshot.

    Pass `price` (per share) and we'll derive market cap from latest shares;
    or pass `market_cap` directly. Valuation ratios (P/E, EV/EBITDA, FCF yield)
    are NaN if neither is given — they need a market price, which fundamentals
    alone don't carry.

    Profitability and leverage ratios need no price and are always computed when
    the underlying line items exist.
    """
    L = fund.latest()
    shares = L.get("shares_outstanding")
    if market_cap is None and price is not None and shares:
        market_cap = price * shares

    revenue = L.get("revenue")
    net_income = L.get("net_income")
    operating_income = L.get("operating_income")
    gross_profit = L.get("gross_profit")
    equity = L.get("equity")
    total_assets = L.get("total_assets")
    ebitda = L.get("ebitda")
    fcf = L.get("free_cash_flow")
    net_debt = L.get("net_debt")
    cur_assets = L.get("current_assets")
    cur_liab = L.get("current_liabilities")
    total_debt = (L.get("long_term_debt") or 0.0) + (L.get("current_debt") or 0.0)

    ev = (market_cap + net_debt) if (market_cap is not None and net_debt is not None) else None

    out = {
        # Profitability / margins
        "gross_margin": _safe_div(gross_profit, revenue),
        "operating_margin": _safe_div(operating_income, revenue),
        "net_margin": _safe_div(net_income, revenue),
        "roe": _safe_div(net_income, equity),
        "roa": _safe_div(net_income, total_assets),
        # ROIC ≈ NOPAT / invested capital; approximate invested capital as
        # equity + total debt - cash (= equity + net_debt).
        "roic": _safe_div(operating_income, (equity or 0) + (net_debt or 0))
        if equity is not None else float("nan"),
        # Leverage / liquidity
        "debt_to_equity": _safe_div(total_debt, equity),
        "net_debt_to_ebitda": _safe_div(net_debt, ebitda),
        "current_ratio": _safe_div(cur_assets, cur_liab),
        # Valuation (need a price)
        "pe_ratio": _safe_div(market_cap, net_income),
        "ev_ebitda": _safe_div(ev, ebitda),
        "fcf_yield": _safe_div(fcf, market_cap),
        "price_to_sales": _safe_div(market_cap, revenue),
        "price_to_book": _safe_div(market_cap, equity),
    }

    # Bank/insurer-specific ratios. Margins/COGS-based ratios above are NaN for
    # these filers (no gross profit / cost of revenue tags) and get dropped by
    # callers; here we add the metrics that actually describe a financial.
    if fund.filer_type == "financial":
        nii = L.get("net_interest_income")
        noninterest_income = L.get("noninterest_income")
        noninterest_expense = L.get("noninterest_expense")
        # Total revenue proxy for a bank = net interest income + fee income.
        fin_revenue = None
        if nii is not None or noninterest_income is not None:
            fin_revenue = (nii or 0.0) + (noninterest_income or 0.0)
        out["efficiency_ratio"] = _safe_div(noninterest_expense, fin_revenue)
        out["net_interest_margin"] = _safe_div(nii, total_assets)
        # Net margin on the financial revenue base if the standard one is absent.
        if fin_revenue and pd.isna(out["net_margin"]):
            out["net_margin"] = _safe_div(net_income, fin_revenue)

    return pd.Series(out, name=fund.ticker)


# ---------------------------------------------------------------------- #
# Discounted cash flow (toy, two-stage)
# ---------------------------------------------------------------------- #


def simple_dcf(
    fcf0: float,
    wacc: float,
    terminal_growth: float,
    stage1_growth: float = 0.08,
    years: int = 5,
    net_debt: float = 0.0,
    shares: float | None = None,
) -> dict[str, float]:
    """Two-stage discounted cash flow. Explicitly a *framework*, not a forecast.

    Stage 1: grow FCF at `stage1_growth` for `years`, discount at `wacc`.
    Terminal: Gordon-growth value at the end of stage 1 using `terminal_growth`,
    discounted back.

        EV  = Σ_{t=1..N} FCF_0 (1+g1)^t / (1+wacc)^t
            + [FCF_N (1+g_term) / (wacc - g_term)] / (1+wacc)^N
        Equity = EV - net_debt
        per share = Equity / shares

    Requires wacc > terminal_growth (else the terminal value diverges / flips
    sign — the classic Gordon-growth landmine).

    Returns a dict with enterprise_value, equity_value, the explicit and
    terminal PV components, and (if `shares` given) fair_value_per_share.
    """
    if wacc <= terminal_growth:
        raise ValueError(
            f"wacc ({wacc}) must exceed terminal_growth ({terminal_growth}); "
            "otherwise the Gordon terminal value is undefined/negative."
        )
    pv_explicit = 0.0
    fcf = float(fcf0)
    for t in range(1, years + 1):
        fcf *= (1 + stage1_growth)
        pv_explicit += fcf / (1 + wacc) ** t
    terminal_value = fcf * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_terminal = terminal_value / (1 + wacc) ** years
    ev = pv_explicit + pv_terminal
    equity = ev - net_debt
    out = {
        "enterprise_value": ev,
        "equity_value": equity,
        "pv_explicit": pv_explicit,
        "pv_terminal": pv_terminal,
        "terminal_value_undiscounted": terminal_value,
    }
    if shares:
        out["fair_value_per_share"] = equity / shares
    return out


def dcf_sensitivity(
    fcf0: float,
    wacc_range: list[float],
    terminal_growth_range: list[float],
    stage1_growth: float = 0.08,
    years: int = 5,
    net_debt: float = 0.0,
    shares: float | None = None,
) -> pd.DataFrame:
    """Grid of fair-value-per-share (or equity value if no shares) over
    (wacc × terminal_growth). Rows = wacc, columns = terminal growth.

    Infeasible cells (wacc ≤ g) are NaN. This table is the honest output of a
    DCF — a single point estimate hides how violently the answer swings with
    two assumptions you can't actually pin down.
    """
    grid = pd.DataFrame(index=wacc_range, columns=terminal_growth_range, dtype=float)
    grid.index.name = "wacc"
    grid.columns.name = "terminal_growth"
    for w in wacc_range:
        for g in terminal_growth_range:
            if w <= g:
                grid.loc[w, g] = float("nan")
                continue
            res = simple_dcf(fcf0, w, g, stage1_growth, years, net_debt, shares)
            grid.loc[w, g] = res.get("fair_value_per_share", res["equity_value"])
    return grid
