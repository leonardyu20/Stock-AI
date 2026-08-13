"""
One-off computation of the long-horizon track's buy-and-hold benchmark
(phase_2_summary.md Section 8, "Buy-and-hold, as an explicit return-based
baseline") -- the passive CAGR/Sharpe every signal in this track has to
justify beating, measured by actual compounded return over the period,
not classification accuracy. Section 8's own stated distinction motivates
this: a strategy can have a higher directional hit-rate than "always
predict up" yet still underperform buy-and-hold's actual return once
trading costs and being out of the market on the period's biggest up-days
are accounted for -- something no walk-forward result in this project has
actually been checked against until now.

Computed over PHASE2_DATE_BLOCKS' validation span only (2022-01-01 to
2024-12-31) -- the same out-of-sample window every walk-forward result in
this project was actually graded against, not the full train+validation
history buy-and-hold could technically span. The sealed test block is
never touched here.

Per-ticker AND pooled (equal-weight, daily-rebalanced average of the seven
tickers' own daily returns -- the simplest standard convention, not
literally unrebalanced drifting weights, which would need its own
justification this analysis doesn't need) CAGR and Sharpe, using the
project's existing 252-trading-day-per-year annualization convention and
population stdev (statistics.pstdev, matching get_price_volatility_signal's
own convention) for the Sharpe denominator.

Risk-free rate is simplified to 0% -- a common first-pass convention, but
worth flagging explicitly: 2022-2024's actual risk-free rate was
meaningfully positive (Fed hikes), so this somewhat overstates Sharpe
relative to using a realistic risk-free series. Not a leakage concern
(risk-free rate isn't a return-predicting input), just a fairness-of-
comparison caveat for interpreting the numbers reported here.

Success-bar cross-check (Section 5, long-horizon track): per guardrail 7,
a CAGR/Sharpe *dramatically* above realistic long-run U.S. equity figures
(commonly cited: ~7-10% nominal CAGR, ~0.4-0.5 Sharpe) would itself be a
flag to double check, the same "spectacular is suspicious" logic already
applied to the hit-rate/IC bars -- expected to run high here regardless,
since the Big Seven's 2022-2024 span was an unusually strong mega-cap rally
(already the working explanation for why every rule/model tested in this
track underperformed "always predict up"); a high buy-and-hold number here
is consistent with, not contradicting, that explanation.

Run:
    python -m scripts.compute_long_horizon_buy_and_hold
"""

import statistics

import config
from prices import PRICE_CACHE_PATH, get_price_momentum_signal, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
TRADING_DAYS_PER_YEAR = 252


def compute_cagr(closes, trading_days_per_year=TRADING_DAYS_PER_YEAR):
    """Buy at closes[0], hold to closes[-1]. Annualized using this
    project's existing 252-trading-day-per-year convention."""
    total_return = closes[-1] / closes[0] - 1.0
    years = (len(closes) - 1) / trading_days_per_year
    return (1.0 + total_return) ** (1.0 / years) - 1.0


def compute_daily_returns(closes):
    return [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]


def compute_sharpe(daily_returns, trading_days_per_year=TRADING_DAYS_PER_YEAR, risk_free_rate=0.0):
    """Annualized Sharpe on daily returns, population stdev (matching
    get_price_volatility_signal's own convention). risk_free_rate is a
    daily rate, defaulting to 0.0 -- see module docstring's caveat.
    Returns None for a degenerate (zero-variance) series."""
    excess_returns = [r - risk_free_rate for r in daily_returns]
    std_excess = statistics.pstdev(excess_returns)
    if std_excess == 0:
        return None
    return statistics.mean(excess_returns) / std_excess * (trading_days_per_year ** 0.5)


def _closes(ticker, decision_dates, cache_path=PRICE_CACHE_PATH):
    """Daily closing prices for `ticker` on each of decision_dates, via the
    already-leakage-safe get_price_momentum_signal(lookback_days=1)'s own
    reference_close -- avoids reaching into prices.cache's private
    _download_daily directly from a script."""
    closes = []
    for date in decision_dates:
        signal = get_price_momentum_signal(ticker, date, lookback_days=1, cache_path=cache_path)
        if signal is None:
            return None
        closes.append(signal["reference_close"])
    return closes


def main():
    validation_start, validation_end = config.PHASE2_DATE_BLOCKS["validation"]

    print(f"Priming price cache for {len(TICKERS)} tickers, {validation_start}..{validation_end}")
    for ticker in TICKERS:
        warm_price_cache(ticker, validation_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(TICKERS[0], validation_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days, validation block only (sealed test excluded)\n")

    per_ticker_daily_returns = {}
    print(f"{'Ticker':8s} {'CAGR':>10s} {'Sharpe':>10s}")
    for ticker in TICKERS:
        closes = _closes(ticker, decision_dates)
        if closes is None:
            print(f"{ticker:8s} insufficient history")
            continue
        daily_returns = compute_daily_returns(closes)
        per_ticker_daily_returns[ticker] = daily_returns
        cagr = compute_cagr(closes)
        sharpe = compute_sharpe(daily_returns)
        sharpe_str = f"{sharpe:.3f}" if sharpe is not None else "n/a"
        print(f"{ticker:8s} {cagr:+9.2%} {sharpe_str:>10s}")

    # Pooled: equal-weight, daily-rebalanced average of each ticker's own
    # daily return (see module docstring for why this convention, not
    # unrebalanced drifting weights).
    n_days = len(decision_dates) - 1
    pooled_daily_returns = [
        statistics.mean(per_ticker_daily_returns[ticker][i] for ticker in TICKERS)
        for i in range(n_days)
    ]
    pooled_total_return = 1.0
    for r in pooled_daily_returns:
        pooled_total_return *= (1.0 + r)
    pooled_total_return -= 1.0
    years = n_days / TRADING_DAYS_PER_YEAR
    pooled_cagr = (1.0 + pooled_total_return) ** (1.0 / years) - 1.0
    pooled_sharpe = compute_sharpe(pooled_daily_returns)

    print(f"\n{'Pooled (equal-weight)':8s} {pooled_cagr:+9.2%} {pooled_sharpe:.3f}")


if __name__ == "__main__":
    main()
