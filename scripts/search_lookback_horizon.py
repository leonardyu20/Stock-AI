"""
Redoes the lookback/horizon window search using genuine walk-forward folds
and a locked, deliberately small grid -- replacing the ad hoc sweep that
originally locked the current 2-day/1-day window (phase_1_summary.md
Section 7's GridSearchRunner caveat).

Scope is strictly train + validation (config.DATE_BLOCKS, combined span
2023-01-01 -> 2024-08-31); the sealed test block is never touched here, per
Section 9's guardrails.

The grid and fold count are fixed constants below, decided before running
this -- not to be widened, narrowed, or re-run with different values after
looking at results.

Run:
    python -m scripts.search_lookback_horizon
"""

import config
from pipeline.grid_search import GridSearchRunner
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

LOOKBACK_VALUES = [1, 2, 3, 5, 7]
HORIZON_VALUES = [1, 2, 3]
N_FOLDS = 5
OUTPUT_PATH = "data/results/lookback_horizon_search_results.json"


def main():
    train_start, _ = config.DATE_BLOCKS["train"]
    _, validation_end = config.DATE_BLOCKS["validation"]

    print(f"Priming price cache for {config.STOCK}, {train_start}..{validation_end}")
    warm_price_cache(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (test block excluded)\n")

    results = GridSearchRunner(config.STOCK, decision_dates).run(
        lookback_values=LOOKBACK_VALUES,
        horizon_values=HORIZON_VALUES,
        n_folds=N_FOLDS,
        output_path=OUTPUT_PATH,
    )

    print(f"\nResults written to {OUTPUT_PATH}, ranked best-worst-case-fold first:")
    print(f"{'lookback':>8} {'horizon':>8} {'min_delta':>10} {'mean_delta':>11}")
    for result in results:
        print(
            f"{result['lookback_days']:>8} {result['prediction_horizon_days']:>8} "
            f"{result['min_delta_over_always_up']:>+10.2%} {result['mean_delta_over_always_up']:>+11.2%}"
        )


if __name__ == "__main__":
    main()
