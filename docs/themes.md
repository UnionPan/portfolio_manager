# Themes

Every stock in `pipeline/universe.csv` carries two classifications.
`sector` and `industry` are FactSet's, as Robinhood reports them, filled in by `scripts/classify_universe.py` and never edited by hand.
`theme` is our own grouping, closer to how the book is managed: what the dashboard's pie, the Volatility tab and the holdings group by.

## Rules

1. Each stock has exactly one theme.
2. A stock's theme follows where most of its revenue comes from, not its story or how the stock has traded.
3. Each theme has a written definition below, and its members are listed.
4. A theme needs at least three names, so it can be pooled over; a smaller group merges into its closest neighbor. A test enforces both this and that every stock has a theme.
5. ETFs are "ETFs"; indexes have no theme.
6. Close calls are written down under Judgment calls, with the reason, so a later change is a decision rather than drift.

When adding a stock: run `scripts/classify_universe.py` for its sector and industry, then give it a theme by these rules.
Revisit a theme when a company's revenue mix changes, and note the change here.
The lake keeps every earlier version of the universe table (`history/universe/`), so past themes stay readable.

## The themes

| Theme | Definition (by main revenue) | Members |
|---|---|---|
| Mega-cap Platforms | Diversified $1T+ consumer and cloud platforms | AAPL, MSFT, GOOG, META, AMZN |
| Compute & Data-center Chips | CPUs, GPUs, AI accelerators, data-center networking and interconnect chips | NVDA, AMD, INTC, AVGO, MRVL, ALAB, CRDO, RMBS |
| Memory & Storage | DRAM, NAND, flash and hard drives | MU, SNDK, WDC, STX |
| Analog, Mobile & Embedded Chips | Analog and power chips, auto and industrial microcontrollers, handset and RF chips, FPGAs, CPU IP | TXN, ADI, MCHP, NXPI, ON, STM, MPWR, QCOM, SWKS, ARM, LSCC, MTSI |
| Semi Equipment & Foundry | Chipmaking tools, test, packaging, contract manufacturing | ASML, AMAT, LRCX, KLAC, ONTO, TER, ENTG, AEHR, AMKR, TSM, GFS |
| AI Hardware & Cloud | Servers, networking, optics, data-center power and cooling, GPU clouds | SMCI, DELL, HPE, ANET, VRT, CLS, APH, GLW, COHR, CRWV, NBIS |
| Enterprise & AI Software | Business, data and AI-platform software | PLTR, SNOW, MDB, DDOG, NOW, CRM, ADBE, WDAY, INTU, ORCL |
| Cybersecurity | Security software and services | CRWD, PANW, FTNT, ZS, OKTA, S, NET |
| Entertainment & Media | Streaming, studios, music, games, TV platforms | DIS, NFLX, SPOT, ROKU, RBLX |
| Social & Advertising | Ad-funded social networks and ad tech | PINS, RDDT, SNAP, TTD, APP |
| Ride-hailing, Delivery & Travel | Two-sided consumer marketplaces for rides, deliveries and stays | UBER, LYFT, DASH, LIME, ABNB, BKNG |
| Autos & EVs | Vehicle makers | TSLA, F, GM, STLA, TM, RACE, RIVN, LCID, NIO, LI, XPEV |
| Space | Launch, satellites, space connectivity | RKLB, ASTS, SPCX |
| Power Generation | Generators selling power | CEG, VST, NRG, TLN |
| Nuclear | Reactor developers and nuclear fuel | OKLO, SMR, NNE, XE, STDN, CCJ, LEU |
| Grid & Power Equipment | Turbines, electrical equipment, fuel cells | GEV, ETN, BE |
| Fintech & Payments | Brokers, crypto, digital banking, payments | HOOD, COIN, SOFI, PYPL, SHOP |
| Banks & Capital Markets | Banks, investment banks, investment vehicles | JPM, GS, MS, RVII |
| Apparel & Footwear Brands | Brand owners selling wholesale and direct | NKE, LULU, ONON, DECK, CROX, BIRK, UAA, VFC, RL, TPR |
| Apparel Retail | Mall apparel chains | AEO, ANF, GAP |
| Mass & Off-price Retail | Big-box, warehouse and off-price stores | WMT, COST, TGT, TJX, ROST |
| Consumer Staples | Packaged food, beverages, household goods | KO, PEP, PG |
| Restaurants | Restaurant chains | MCD, SBUX, CMG, JMKE |

META is a social network by revenue but sits with the other diversified platforms, as GOOG does with search ads.

## Judgment calls

- **DELL, HPE** (AI Hardware & Cloud): about half their revenue is PCs and printers; data-center servers are the growth segment and what moves the stock.
- **APH, GLW, COHR** (AI Hardware & Cloud): diversified component makers whose largest growth segments are data-center connectors, fiber and optics, short of a clear majority of revenue.
- **ORCL** (Enterprise & AI Software): its cloud infrastructure grows fast, but license and support revenue still dominate. The alternative is AI Hardware & Cloud, next to CRWV and NBIS.
- **ARM** (Analog, Mobile & Embedded Chips): most royalties still come from phones, whatever the data-center story.
- **RMBS** (Compute & Data-center Chips): memory-interface chips for servers; the alternative is Memory & Storage.
- **MTSI** (Analog, Mobile & Embedded Chips): revenue splits between datacom and defense and industrial.
- **ABNB, BKNG** (Ride-hailing, Delivery & Travel): travel marketplaces, two names are too few for a theme of their own, and the closest economics is the other consumer marketplaces.
- **SHOP** (Fintech & Payments): most revenue is merchant payments.
- **RVII** (Banks & Capital Markets): a venture fund (BDC), closest to capital markets.

## Themes and the models

The models keep FactSet's sectors (the HAR model's sector pooling, the engine's sector risk factor) unless themes forecast better out of sample.
Themes were assigned in October 2026 with today's knowledge of which businesses grew, so an in-sample improvement from them would partly be hindsight.

They did not forecast better.
In October 2026 the HAR model was refit with themes in place of sectors, on the same walk-forward rows (evaluation from 2020, horizons 1 to 21 sessions), and compared by QLIKE with a Diebold-Mariano test:

| Pooling | Mean loss, themes minus sectors | One-sided p (themes better) |
|---|---|---|
| One fit per group | +0.0011 | 0.62 |
| Per stock, shrunk to the group | +0.0023 | 0.89 |

Themes were slightly worse under both poolings, so the models stay on FactSet's sectors.
