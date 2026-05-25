"""Tests for core.fundamentals.

The network call (companyfacts) is never hit — we build a synthetic facts dict
mirroring SEC's structure and test the parsing/assembly, ratio math, and DCF in
isolation. DCF and ratios are pure functions with closed-form expected values.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import fundamentals as F

# ---------------------------------------------------------------------- #
# Synthetic companyfacts fixture
# ---------------------------------------------------------------------- #


def _duration_entry(start: str, end: str, val: float, filed: str, form: str = "10-K") -> dict:
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "fp": "FY"}


def _instant_entry(end: str, val: float, filed: str, form: str = "10-K") -> dict:
    return {"end": end, "val": val, "filed": filed, "form": form, "fp": "FY"}


@pytest.fixture
def facts() -> dict:
    """Two fiscal years (2022, 2023) for a fictional company.

    Includes:
    - Tag drift: revenue under the OLD tag in 2022 entries and ALSO under the
      same tag in 2023 (we test the candidate-list mechanism separately).
    - A duplicate/amended revenue entry for 2023 with a later filed date and a
      different value — the latest-filed one must win.
    - A quarterly entry that must be excluded from the annual series.
    """
    return {
        "cik": 1234567,
        "entityName": "Fictional Corp",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            _duration_entry("2022-01-01", "2022-12-31", 1000.0, "2023-02-01"),
                            _duration_entry("2023-01-01", "2023-12-31", 1100.0, "2024-02-01"),
                            # amended 2023 revenue, filed later, corrected value:
                            _duration_entry("2023-01-01", "2023-12-31", 1200.0, "2024-05-01"),
                            # a quarter — must be excluded from annual:
                            _duration_entry("2023-01-01", "2023-03-31", 280.0, "2023-04-15", form="10-Q"),
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {"USD": [
                        _duration_entry("2022-01-01", "2022-12-31", 600.0, "2023-02-01"),
                        _duration_entry("2023-01-01", "2023-12-31", 720.0, "2024-02-01"),
                    ]}
                },
                "OperatingIncomeLoss": {
                    "units": {"USD": [
                        _duration_entry("2022-01-01", "2022-12-31", 300.0, "2023-02-01"),
                        _duration_entry("2023-01-01", "2023-12-31", 360.0, "2024-02-01"),
                    ]}
                },
                "NetIncomeLoss": {
                    "units": {"USD": [
                        _duration_entry("2022-01-01", "2022-12-31", 200.0, "2023-02-01"),
                        _duration_entry("2023-01-01", "2023-12-31", 240.0, "2024-02-01"),
                    ]}
                },
                "Assets": {
                    "units": {"USD": [
                        _instant_entry("2022-12-31", 5000.0, "2023-02-01"),
                        _instant_entry("2023-12-31", 5500.0, "2024-02-01"),
                    ]}
                },
                "Liabilities": {
                    "units": {"USD": [
                        _instant_entry("2022-12-31", 3000.0, "2023-02-01"),
                        _instant_entry("2023-12-31", 3200.0, "2024-02-01"),
                    ]}
                },
                "StockholdersEquity": {
                    "units": {"USD": [
                        _instant_entry("2022-12-31", 2000.0, "2023-02-01"),
                        _instant_entry("2023-12-31", 2300.0, "2024-02-01"),
                    ]}
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [
                        _instant_entry("2022-12-31", 800.0, "2023-02-01"),
                        _instant_entry("2023-12-31", 900.0, "2024-02-01"),
                    ]}
                },
                "LongTermDebt": {
                    "units": {"USD": [
                        _instant_entry("2022-12-31", 1500.0, "2023-02-01"),
                        _instant_entry("2023-12-31", 1400.0, "2024-02-01"),
                    ]}
                },
                "AssetsCurrent": {
                    "units": {"USD": [_instant_entry("2023-12-31", 2200.0, "2024-02-01")]}
                },
                "LiabilitiesCurrent": {
                    "units": {"USD": [_instant_entry("2023-12-31", 1100.0, "2024-02-01")]}
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [
                        _duration_entry("2022-01-01", "2022-12-31", 350.0, "2023-02-01"),
                        _duration_entry("2023-01-01", "2023-12-31", 420.0, "2024-02-01"),
                    ]}
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {"USD": [
                        _duration_entry("2022-01-01", "2022-12-31", 100.0, "2023-02-01"),
                        _duration_entry("2023-01-01", "2023-12-31", 120.0, "2024-02-01"),
                    ]}
                },
                "DepreciationDepletionAndAmortization": {
                    "units": {"USD": [
                        _duration_entry("2023-01-01", "2023-12-31", 80.0, "2024-02-01"),
                    ]}
                },
            },
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {"shares": [
                        _instant_entry("2023-12-31", 100.0, "2024-02-01"),
                    ]}
                }
            },
        },
    }


@pytest.fixture
def fund(facts: dict) -> F.Fundamentals:
    return F.fundamentals_from_facts("FICT", facts, freq="annual")


# ---- Extraction / assembly ---- #


def test_income_statement_has_two_years(fund: F.Fundamentals) -> None:
    assert len(fund.income_statement) == 2
    assert list(fund.income_statement.index.year) == [2022, 2023]


def test_amended_value_wins(fund: F.Fundamentals) -> None:
    """The 2023 revenue was amended from 1100 → 1200 (later filed). Latest wins."""
    rev_2023 = fund.income_statement.loc[fund.income_statement.index.year == 2023, "revenue"].iloc[0]
    assert rev_2023 == pytest.approx(1200.0)


def test_quarterly_excluded_from_annual(fund: F.Fundamentals) -> None:
    """The 280 Q1 entry must not appear as an annual revenue."""
    assert 280.0 not in fund.income_statement["revenue"].values


def test_balance_sheet_aligned_to_fiscal_year_ends(fund: F.Fundamentals) -> None:
    assert fund.balance_sheet.loc[fund.balance_sheet.index.year == 2023, "total_assets"].iloc[0] == pytest.approx(5500.0)
    assert fund.balance_sheet.loc[fund.balance_sheet.index.year == 2022, "equity"].iloc[0] == pytest.approx(2000.0)


def test_free_cash_flow(fund: F.Fundamentals) -> None:
    # 2023: OCF 420 - capex 120 = 300
    fcf = fund.free_cash_flow
    fcf_2023 = fcf.loc[fcf.index.year == 2023].iloc[0]
    assert fcf_2023 == pytest.approx(300.0)


def test_ebitda(fund: F.Fundamentals) -> None:
    # 2023: operating income 360 + D&A 80 = 440
    eb = fund.ebitda
    eb_2023 = eb.loc[eb.index.year == 2023].iloc[0]
    assert eb_2023 == pytest.approx(440.0)


def test_net_debt(fund: F.Fundamentals) -> None:
    # 2023: LT debt 1400 + current debt 0 - cash 900 = 500
    nd = fund.net_debt
    nd_2023 = nd.loc[nd.index.year == 2023].iloc[0]
    assert nd_2023 == pytest.approx(500.0)


def test_shares_outstanding(fund: F.Fundamentals) -> None:
    assert fund.shares.iloc[-1] == pytest.approx(100.0)


def test_tag_drift_candidate_list() -> None:
    """If the primary tag is absent, the next candidate is used."""
    facts = {"facts": {"us-gaap": {
        "SalesRevenueNet": {"units": {"USD": [
            {"start": "2023-01-01", "end": "2023-12-31", "val": 999.0, "filed": "2024-02-01"},
        ]}}
    }}}
    entries = F._entries(facts, ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"])
    assert len(entries) == 1
    assert entries[0]["val"] == 999.0


# ---- Ratios ---- #


def test_ratios_profitability(fund: F.Fundamentals) -> None:
    r = F.financial_ratios(fund)
    # 2023: gross 720/1200 = 0.6; operating 360/1200 = 0.3; net 240/1200 = 0.2
    assert r["gross_margin"] == pytest.approx(0.6)
    assert r["operating_margin"] == pytest.approx(0.3)
    assert r["net_margin"] == pytest.approx(0.2)
    # ROE = 240 / 2300
    assert r["roe"] == pytest.approx(240 / 2300)
    # current ratio = 2200 / 1100 = 2.0
    assert r["current_ratio"] == pytest.approx(2.0)


def test_ratios_valuation_with_price(fund: F.Fundamentals) -> None:
    # price 50 * 100 shares = 5000 market cap
    r = F.financial_ratios(fund, price=50.0)
    assert r["pe_ratio"] == pytest.approx(5000 / 240)
    # EV = mcap 5000 + net_debt 500 = 5500; EBITDA = 440 → EV/EBITDA = 12.5
    assert r["ev_ebitda"] == pytest.approx(5500 / 440)
    # FCF yield = 300 / 5000
    assert r["fcf_yield"] == pytest.approx(300 / 5000)


def test_ratios_valuation_nan_without_price(fund: F.Fundamentals) -> None:
    r = F.financial_ratios(fund)
    assert np.isnan(r["pe_ratio"])
    assert np.isnan(r["ev_ebitda"])
    # but profitability still computed
    assert not np.isnan(r["net_margin"])


# ---- DCF ---- #


def test_dcf_closed_form() -> None:
    """Hand-computed two-stage DCF, 1 explicit year for tractability."""
    # fcf0=100, g1=10%, wacc=10%, years=1, g_term=2%
    # year1 FCF = 110; PV = 110/1.1 = 100
    # terminal = 110*1.02/(0.10-0.02) = 112.2/0.08 = 1402.5; PV = 1402.5/1.1 = 1275.0
    res = F.simple_dcf(100, wacc=0.10, terminal_growth=0.02, stage1_growth=0.10,
                       years=1, net_debt=0.0, shares=10)
    assert res["pv_explicit"] == pytest.approx(100.0)
    assert res["pv_terminal"] == pytest.approx(1275.0)
    assert res["enterprise_value"] == pytest.approx(1375.0)
    assert res["equity_value"] == pytest.approx(1375.0)
    assert res["fair_value_per_share"] == pytest.approx(137.5)


def test_dcf_subtracts_net_debt() -> None:
    res = F.simple_dcf(100, 0.10, 0.02, 0.10, years=1, net_debt=375.0, shares=10)
    assert res["equity_value"] == pytest.approx(1000.0)
    assert res["fair_value_per_share"] == pytest.approx(100.0)


def test_dcf_rejects_wacc_below_growth() -> None:
    with pytest.raises(ValueError, match="terminal_growth"):
        F.simple_dcf(100, wacc=0.03, terminal_growth=0.05)


def test_dcf_higher_wacc_lowers_value() -> None:
    lo = F.simple_dcf(100, wacc=0.08, terminal_growth=0.02, shares=10)["fair_value_per_share"]
    hi = F.simple_dcf(100, wacc=0.12, terminal_growth=0.02, shares=10)["fair_value_per_share"]
    assert hi < lo  # higher discount rate → lower value


def test_dcf_sensitivity_grid() -> None:
    grid = F.dcf_sensitivity(
        100, wacc_range=[0.08, 0.10, 0.12], terminal_growth_range=[0.01, 0.02, 0.03],
        shares=10,
    )
    assert grid.shape == (3, 3)
    # Within a row (fixed wacc), higher terminal growth → higher value
    row = grid.loc[0.10]
    assert row[0.03] > row[0.01]
    # Down a column (fixed g), higher wacc → lower value
    col = grid[0.02]
    assert col.loc[0.12] < col.loc[0.08]


def test_dcf_sensitivity_infeasible_cells_nan() -> None:
    grid = F.dcf_sensitivity(100, wacc_range=[0.02], terminal_growth_range=[0.05], shares=10)
    assert np.isnan(grid.loc[0.02, 0.05])  # wacc < growth → NaN


# ---------------------------------------------------------------------- #
# Financial filer (bank/insurer) handling
# ---------------------------------------------------------------------- #


@pytest.fixture
def bank_facts() -> dict:
    """Synthetic bank companyfacts: interest/non-interest income, no COGS."""

    def usd(*entries: dict) -> dict:
        return {"units": {"USD": list(entries)}}

    return {
        "cik": 19617,
        "entityName": "Fictional Bancorp",
        "facts": {
            "us-gaap": {
                "InterestAndFeeIncomeLoansAndLeases": usd(
                    _duration_entry("2023-01-01", "2023-12-31", 1000.0, "2024-02-01")),
                "InterestIncomeExpenseNet": usd(
                    _duration_entry("2023-01-01", "2023-12-31", 600.0, "2024-02-01")),
                "NoninterestIncome": usd(
                    _duration_entry("2023-01-01", "2023-12-31", 400.0, "2024-02-01")),
                "NoninterestExpense": usd(
                    _duration_entry("2023-01-01", "2023-12-31", 700.0, "2024-02-01")),
                "NetIncomeLoss": usd(
                    _duration_entry("2023-01-01", "2023-12-31", 250.0, "2024-02-01")),
                "Assets": usd(_instant_entry("2023-12-31", 20000.0, "2024-02-01")),
                "Liabilities": usd(_instant_entry("2023-12-31", 18000.0, "2024-02-01")),
                "StockholdersEquity": usd(_instant_entry("2023-12-31", 2000.0, "2024-02-01")),
            },
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {"shares": [_instant_entry("2023-12-31", 100.0, "2024-02-01")]}
                }
            },
        },
    }


def test_detect_filer_type_financial(bank_facts: dict, facts: dict) -> None:
    assert F.detect_filer_type(bank_facts) == "financial"
    assert F.detect_filer_type(facts) == "general"


def test_bank_uses_financial_income_template(bank_facts: dict) -> None:
    fund = F.fundamentals_from_facts("FBNK", bank_facts)
    assert fund.filer_type == "financial"
    cols = set(fund.income_statement.columns)
    assert {"net_interest_income", "noninterest_income", "noninterest_expense"} <= cols


def test_bank_financial_ratios(bank_facts: dict) -> None:
    fund = F.fundamentals_from_facts("FBNK", bank_facts)
    r = F.financial_ratios(fund, market_cap=5000.0)
    # efficiency = noninterest_expense / (NII + noninterest_income) = 700 / 1000
    assert r["efficiency_ratio"] == pytest.approx(0.70)
    # NIM = net interest income / total assets = 600 / 20000
    assert r["net_interest_margin"] == pytest.approx(0.03)
    # ROE = net income / equity = 250 / 2000
    assert r["roe"] == pytest.approx(0.125)


def test_general_filer_has_no_bank_ratios(fund: F.Fundamentals) -> None:
    r = F.financial_ratios(fund, price=50.0)
    assert "efficiency_ratio" not in r.index
    assert "net_interest_margin" not in r.index
