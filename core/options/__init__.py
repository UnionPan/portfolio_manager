"""Option strategies driven by the volatility models (docs/options.md).

    pricing     Black-Scholes prices and deltas, vectorized
    smile       a three-parameter smile in standardized moneyness, fit to a chain
    strategies  the library of stylized strategies and their arithmetic, and each one's
                outlook under the vol forecast
    chain       today's option chain and the account's open options, read-only from Robinhood
    data        the lake inputs: daily bars, implied-vol indices, the T-bill rate
    forecast    HAR and HAR-IV over an option's life, their errors, and the shock detector
    backtest    each strategy entered weekly on SPY and QQQ since 2016, and the policies
    research    the runner: forecasts, backtest and policies, written for the dashboard
    screen      today's chain, every strategy scored under the forecast, the open positions

Research only: nothing here places, previews or routes an order.
"""
