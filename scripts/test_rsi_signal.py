"""
Tests both RSI interpretations against the always-up baseline, no news, no
ML, using genuine sequential walk-forward folds
(pipeline.signal_search.SignalSearch) -- same discipline as
test_momentum_signal.py / test_sma_ratio_signal.py.

RSI's directional meaning is genuinely ambiguous: overbought/oversold
conventionally predicts a pullback (contrarian), but in a strongly trending
stock could just mean "still trending" (momentum). Both interpretations
(RsiContrarianBaseline, RsiMomentumBaseline) are tested here as one planned
comparison, decided before running, rather than picking whichever looks
better after the fact.

Scope is strictly train + validation (config.DATE_BLOCKS); the sealed test
block is never touched here.

The window grid (around the textbook 14-day RSI), the 70/30 overbought/
oversold bands (literature-standard, not fit to this data), horizon, and
fold count are fixed constants below -- not to be widened, narrowed, or
re-run with different values after looking at results.

Run:
    python -m scripts.test_rsi_signal
"""

import config
from pipeline.baselines import RsiContrarianBaseline, RsiMomentumBaseline
from pipeline.signal_search import SignalSearch
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

WINDOW_VALUES = [7, 14, 21]
N_FOLDS = 5


def _print_results(label, results):
    print(f"\n{label}, ranked best-worst-case-fold first:")
    print(f"{'window':>8} {'min_delta':>10} {'mean_delta':>11}")
    for result in results:
        print(
            f"{result['window_days']:>8} "
            f"{result['min_delta_over_always_up']:>+10.2%} {result['mean_delta_over_always_up']:>+11.2%}"
        )


def main():
    train_start, _ = config.DATE_BLOCKS["train"]
    _, validation_end = config.DATE_BLOCKS["validation"]

    print(f"Priming price cache for {config.STOCK}, {train_start}..{validation_end}")
    warm_price_cache(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (test block excluded)")

    search = SignalSearch(config.STOCK, decision_dates)

    contrarian_results = search.run(
        baseline_factory=lambda window_days: RsiContrarianBaseline(window_days=window_days),
        param_name="window_days",
        param_values=WINDOW_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path="data/results/rsi_contrarian_search_results.json",
    )
    _print_results("Contrarian (overbought -> down, oversold -> up)", contrarian_results)

    momentum_results = search.run(
        baseline_factory=lambda window_days: RsiMomentumBaseline(window_days=window_days),
        param_name="window_days",
        param_values=WINDOW_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path="data/results/rsi_momentum_search_results.json",
    )
    _print_results("Momentum (overbought -> up, oversold -> down)", momentum_results)


if __name__ == "__main__":
    main()
