# Architecture

The project is layered so that **the quant core is testable on its own**, the
**agents are thin orchestration** over that core, and the **dashboard is a thin
view** over the agents. Data flows in one direction; nothing downstream reaches
around a layer to hit an external API directly.

```mermaid
flowchart TD
    subgraph sources["External data (all free)"]
        YF[yfinance<br/>prices, earnings]
        FRED[FRED<br/>macro]
        EDGAR[SEC EDGAR<br/>filings + XBRL]
        AV[Alpha Vantage<br/>news + sentiment]
        RH[Robinhood<br/>READ-ONLY]
    end

    subgraph core["core/ — quant layer (no LLM)"]
        DATA[data.py<br/>prices, returns, macro,<br/>filings, news, earnings]
        CACHE[cache.py<br/>parquet TTL cache]
        FUND[fundamentals.py<br/>XBRL → statements,<br/>ratios, DCF, filer type]
        RISK[risk.py<br/>VaR, drawdown, beta,<br/>Fama-French]
        OPT[optimizer.py<br/>Markowitz, Ledoit-Wolf,<br/>James-Stein, resampled EF]
        BL[black_litterman.py<br/>views → posterior]
        ONLINE[online.py<br/>CRP, EG, Universal]
        BT[backtest.py<br/>walk-forward + costs]
        PORT[portfolio.py<br/>positions + weights]
        BROKER[broker.py<br/>Robinhood read-only]
    end

    subgraph agents["agents/ — LLM orchestration"]
        LOOP[loop.py<br/>provider-agnostic<br/>tool-use loop]
        RTOOLS[tools/research_tools.py]
        PTOOLS[tools/portfolio_tools.py]
        RAGENT[research.py<br/>→ memo]
        PAGENT[portfolio.py<br/>→ rebalance proposal]
        EVALS[evals/<br/>20 queries + grader]
    end

    subgraph app["app/ — dashboard"]
        API[backend/ FastAPI<br/>JSON endpoints]
        UI[frontend/ React + TS<br/>Holdings · Risk · Frontier ·<br/>Research · Rebalance]
        LAB[JupyterLab<br/>same venv]
    end

    YF --> DATA
    FRED --> DATA
    EDGAR --> DATA
    EDGAR --> FUND
    AV --> DATA
    RH --> BROKER
    DATA --> CACHE

    DATA --> RISK
    DATA --> OPT
    DATA --> ONLINE
    OPT --> BL
    OPT --> BT
    FUND --> RISK

    DATA --> RTOOLS
    FUND --> RTOOLS
    OPT --> PTOOLS
    RISK --> PTOOLS
    BL --> PTOOLS
    PORT --> PTOOLS

    RTOOLS --> RAGENT
    PTOOLS --> PAGENT
    LOOP --> RAGENT
    LOOP --> PAGENT
    RAGENT --> EVALS

    RAGENT --> API
    PAGENT --> API
    PTOOLS --> API
    API --> UI
    LAB -. imports .-> core
```

## Why it's shaped this way

- **Quant core first, agents second.** Every numeric capability (`value_at_risk`,
  `max_sharpe`, `black_litterman`) is a plain function with unit tests. Agents
  only *call* these; they never recompute finance in the prompt. A bug surfaces
  in a fast offline test, not in an LLM transcript.
- **One tool-use loop.** `agents/loop.py` is provider-agnostic (LiteLLM) and
  takes an injected `completion_fn`, so both agents — and their tests — share a
  single, mocked-offline implementation.
- **The agent never invents numbers.** Tools return compact dicts of *citeable*
  figures; the prompts require every number to trace to a tool call; the eval
  grader checks it (and flags hallucinated tickers).
- **Read-only, never trades.** The broker wrapper exposes no order/transfer
  methods, the portfolio toolbox exposes no execution tool, and the API has no
  order route — each enforced by a test.
- **Thin view.** The dashboard backend mostly re-serves the portfolio tools'
  existing JSON, so the UI carries no finance logic of its own.
