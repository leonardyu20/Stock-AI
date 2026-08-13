"""
Tests the pure SMA-ratio rule (SmaRatioBaseline: price above/below its own
trailing N-session average, no news, no ML) against the always-up baseline,
using genuine sequential walk-forward folds (pipeline.signal_search.SignalSearch)
-- same discipline as test_momentum_signal.py.

Scope is strictly train + validation (config.DATE_BLOCKS); the sealed test
block is never touched here.

The window grid, horizon, and fold count are fixed constants below, decided
before running this -- not to be widened, narrowed, or re-run with different
values after looking at results. Windows are conventional technical-analysis
defaults (5/10/20/50-session SMA), not fit to this data.

Run:
    python -m scripts.test_sma_ratio_signal
"""

import config
from pipeline.baselines import SmaRatioBaseline
from pipeline.signal_search import SignalSearch
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

WINDOW_VALUES = [5, 10, 20, 50]
N_FOLDS = 5
OUTPUT_PATH = "data/results/sma_ratio_search_results.json"


def main():
    train_start, _ = config.DATE_BLOCKS["train"]
    _, validation_end = config.DATE_BLOCKS["validation"]

    print(f"Priming price cache for {config.STOCK}, {train_start}..{validation_end}")
    warm_price_cache(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (test block excluded)\n")

    results = SignalSearch(config.STOCK, decision_dates).run(
        baseline_factory=lambda window_days: SmaRatioBaseline(window_days=window_days),
        param_name="window_days",
        param_values=WINDOW_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path=OUTPUT_PATH,
    )

    print(f"\nResults written to {OUTPUT_PATH}, ranked best-worst-case-fold first:")
    print(f"{'window':>8} {'min_delta':>10} {'mean_delta':>11}")
    for result in results:
        print(
            f"{result['window_days']:>8} "
            f"{result['min_delta_over_always_up']:>+10.2%} {result['mean_delta_over_always_up']:>+11.2%}"
        )


if __name__ == "__main__":
    main()
