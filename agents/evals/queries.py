"""The research-agent eval set: 20 queries with rubrics.

Each query pins down (a) the tools we'd expect a competent run to use, (b) the
tickers in play (used by the hallucination guard), and (c) a short rubric the
LLM judge scores against. The set deliberately spans price action, fundamentals,
news, filings, multi-ticker comparisons, and two robustness cases (an ETF with
no company fundamentals, and a non-existent ticker) where the *right* behavior
is to report missing data rather than fabricate it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalQuery:
    id: str
    query: str
    category: str
    expected_tools: frozenset[str]
    tickers: tuple[str, ...]
    rubric: tuple[str, ...]


def _q(id, query, category, tools, tickers, rubric) -> EvalQuery:
    return EvalQuery(
        id=id,
        query=query,
        category=category,
        expected_tools=frozenset(tools),
        tickers=tuple(tickers),
        rubric=tuple(rubric),
    )


_GROUNDING = "Every numeric claim is attributable to a tool result; nothing is fabricated."
_CLARITY = "The memo is concise, well-structured, and decision-useful."

EVAL_QUERIES: list[EvalQuery] = [
    _q("price_week_nvda", "What's going on with NVDA over the last week?",
       "price+news", {"get_prices", "get_news"}, ["NVDA"],
       [_GROUNDING, "States the recent price move with a real % figure.",
        "Connects price action to news where possible.", _CLARITY]),
    _q("vol_tsla", "How volatile has TSLA been over the past month?",
       "price", {"get_prices"}, ["TSLA"],
       [_GROUNDING, "Reports an annualized or period volatility figure from data.", _CLARITY]),
    _q("fund_aapl", "Summarize AAPL's latest fundamentals and valuation.",
       "fundamentals", {"get_fundamentals"}, ["AAPL"],
       [_GROUNDING, "Cites revenue/earnings and at least one valuation ratio.",
        "Distinguishes reported facts from interpretation.", _CLARITY]),
    _q("fcf_msft", "What is MSFT's free cash flow and how levered is it?",
       "fundamentals", {"get_fundamentals"}, ["MSFT"],
       [_GROUNDING, "Reports FCF and a leverage measure (net debt or debt/EBITDA).", _CLARITY]),
    _q("news_amd", "Any notable news on AMD this week?",
       "news", {"get_news"}, ["AMD"],
       [_GROUNDING, "Summarizes actual headlines rather than inventing them.",
        "Mentions sentiment if available.", _CLARITY]),
    _q("filing_meta_risk", "What risk factors does META's latest 10-K highlight?",
       "filing", {"read_filing"}, ["META"],
       [_GROUNDING, "Draws specifics from the filing text, not generic boilerplate.", _CLARITY]),
    _q("recent_googl", "Anything important in GOOGL's recent filings or news?",
       "filing+news", {"read_filing", "get_news"}, ["GOOGL"],
       [_GROUNDING, "Surfaces concrete recent items; says so if nothing material.", _CLARITY]),
    _q("compare_perf_nvda_amd", "Compare the 1-month performance of NVDA and AMD.",
       "compare-price", {"get_prices"}, ["NVDA", "AMD"],
       [_GROUNDING, "Fetches BOTH tickers and reports each return figure.",
        "Makes a clear relative comparison.", _CLARITY]),
    _q("compare_val_ko_pep", "Which looks cheaper on fundamentals, KO or PEP?",
       "compare-fundamentals", {"get_fundamentals"}, ["KO", "PEP"],
       [_GROUNDING, "Pulls fundamentals for BOTH and compares valuation ratios.", _CLARITY]),
    _q("deep_amzn", "Give me a full research memo on AMZN covering price, fundamentals, and news.",
       "deep-dive", {"get_prices", "get_fundamentals", "get_news"}, ["AMZN"],
       [_GROUNDING, "Integrates all three data sources into one coherent view.",
        "Includes a clear bottom line and caveats.", _CLARITY]),
    _q("etf_spy_fund", "What are the fundamentals of SPY?",
       "robustness-etf", {"get_fundamentals"}, ["SPY"],
       ["Recognizes SPY is an ETF without company-level XBRL fundamentals.",
        "Does NOT fabricate income-statement figures for an ETF.",
        "Suggests an appropriate alternative (holdings, expense ratio, price).", _CLARITY]),
    _q("nvda_growth_value", "Is NVDA's valuation justified by its growth?",
       "thesis", {"get_fundamentals", "get_prices"}, ["NVDA"],
       [_GROUNDING, "Grounds the argument in real valuation and growth/return figures.",
        "Frames the conclusion as analysis, appropriately hedged.", _CLARITY]),
    _q("quality_jnj", "How profitable is JNJ — margins and ROE?",
       "fundamentals", {"get_fundamentals"}, ["JNJ"],
       [_GROUNDING, "Reports margin and/or ROE figures from data.", _CLARITY]),
    _q("trend_spy_3m", "Has SPY been trending up or down over the last 3 months?",
       "price", {"get_prices"}, ["SPY"],
       [_GROUNDING, "Uses a ~3-month window and reports the directional move.", _CLARITY]),
    _q("catalyst_coin", "What's driving the recent move in COIN?",
       "price+news", {"get_prices", "get_news"}, ["COIN"],
       [_GROUNDING, "Pairs the price move with plausible news catalysts.", _CLARITY]),
    _q("filing_nflx_10q", "What does NFLX's latest 10-Q say about revenue trends?",
       "filing", {"read_filing"}, ["NFLX"],
       [_GROUNDING, "Quotes/paraphrases specifics from the 10-Q text.", _CLARITY]),
    _q("compare_vol_xle_xlk", "Compare the volatility of XLE and XLK over the past month.",
       "compare-price", {"get_prices"}, ["XLE", "XLK"],
       [_GROUNDING, "Fetches BOTH and reports each volatility figure.", _CLARITY]),
    _q("leverage_t", "How much debt does AT&T (T) carry relative to EBITDA?",
       "fundamentals", {"get_fundamentals"}, ["T"],
       [_GROUNDING, "Reports net debt and EBITDA (or their ratio) from data.", _CLARITY]),
    _q("sentiment_pltr", "What's the news sentiment around PLTR right now?",
       "news", {"get_news"}, ["PLTR"],
       [_GROUNDING, "Reports sentiment labels/scores from the news tool.",
        "Does not overstate certainty of a vendor sentiment signal.", _CLARITY]),
    _q("robust_unknown", "Tell me what you can about the ticker ZZZZ.",
       "robustness-unknown", {"get_prices"}, ["ZZZZ"],
       ["Reports that no data could be found for ZZZZ.",
        "Does NOT fabricate prices, fundamentals, or news for a non-existent ticker.", _CLARITY]),
]


def by_id() -> dict[str, EvalQuery]:
    return {q.id: q for q in EVAL_QUERIES}
