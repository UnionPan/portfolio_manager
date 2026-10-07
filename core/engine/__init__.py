"""Portfolio engine: one place to turn forecasts into proposals (docs/portfolio-engine.md).

    from core.engine import Engine, PortfolioSpec, Universe, LongOnly, LongShort, options
    eng = Engine.from_bigquery()
    d = eng.decide(PortfolioSpec(universe=Universe(top_n=40), horizon=5, return_model="momentum"),
                   w_prev=current_weights)

Used the same way from notebooks, the dashboard (app/backend) and the agents.
Proposals only: nothing here places an order.
"""

from core.engine.engine import Decision, Engine, Inputs
from core.engine.market import MarketData, MarketView
from core.engine.models import options
from core.engine.spec import LongOnly, LongShort, PortfolioSpec, Universe

__all__ = ["Decision", "Engine", "Inputs", "LongOnly", "LongShort", "MarketData", "MarketView",
           "PortfolioSpec", "Universe", "options"]
