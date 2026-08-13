"""
CLI entrypoint for the long-horizon track's walk-forward validation passes
(phase_2_summary.md Section 8, step 3b).

Trials 1-9: the three "watch first" candidates -- long-horizon momentum,
the 200-day trend filter, and 52-week high/low proximity -- each swept
across the locked {63, 126, 252} trading-day grid. Decided and run first.

Trials 10-12: long-horizon mean-reversion, added in a second, later-decided
batch after seeing trials 1-9's results -- reuses momentum's exact grid
and calibration (sign-flipped), the data-feasible alternative to De Bondt &
Thaler's classic 3-5yr/3-5yr window, which this ~13.5-year dataset can't
support with anywhere near enough independent samples. Flagged as a
separate, later batch (not silently folded into "the 9 locked trials")
per guardrail 3: a trial decided after seeing prior results carries a
higher multiple-comparisons burden than one decided up front, and that
needs to stay visible in this project's own trial count, not just in this
script's comments.

3 signals x 3 horizons + 1 signal x 3 horizons = 12 trials total across
both batches: nothing here is added or dropped after seeing how any given
trial looks, but the batches themselves were decided at different times,
which is disclosed rather than hidden.

Scope is the full PHASE2_DATE_BLOCKS train+validation span (2012-05-18..
2024-12-31) -- these are parameter-free rule baselines with no fitting
step, so there's no train/test split to protect; only the sealed test
block (2025-01-01 onward) is never touched here. See
pipeline/spaced_signal_search.py's module docstring for why this track
pools across tickers, uses non-overlapping horizon-spaced dates, and skips
embargo -- also shared, at a different horizon/fold-count, with the swing
track's scripts/validate_swing_signals.py.

Run:
    python -m scripts.validate_long_horizon_signals
"""

import json

import config
from pipeline.baselines import MeanReversionBaseline, MomentumBaseline, SmaRatioBaseline, Week52ProximityBaseline
from pipeline.spaced_signal_search import SpacedSignalSearch
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
HORIZON_GRID = [63, 126, 252]
N_FOLDS = 3
OUTPUT_PATH = "data/results/long_horizon_signal_search_results.json"


def _print_summary(result):
    mean_delta = result.get("mean_delta_over_always_up")
    if mean_delta is None:
        excluded = len(result["excluded_folds"])
        print(f"  no usable folds ({excluded} excluded below the sample floor)")
        return
    print(f"  mean_delta_over_always_up: {mean_delta:+.2%}  min_delta_over_always_up: {result['min_delta_over_always_up']:+.2%}")
    if result["excluded_folds"]:
        print(f"  ({len(result['excluded_folds'])} fold(s) excluded below the sample floor)")


def main():
    train_start, _ = config.PHASE2_DATE_BLOCKS["train"]
    _, validation_end = config.PHASE2_DATE_BLOCKS["validation"]

    print(f"Priming price cache for {len(TICKERS)} tickers, {train_start}..{validation_end}")
    for ticker in TICKERS:
        warm_price_cache(ticker, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(TICKERS[0], train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (sealed test excluded)")

    # (signal_name, baseline_factory(horizon) -> Baseline). First 3 entries
    # (9 trials) were locked and run first; long_horizon_mean_reversion (3
    # more trials) was added in a second, later-decided batch -- see the
    # module docstring's disclosure of this (guardrail 3).
    signal_factories = {
        "long_horizon_momentum": lambda horizon: MomentumBaseline(lookback_days=horizon, deadband=config.LONG_HORIZON_DEADBAND[horizon]),
        "200d_trend_filter": lambda horizon: SmaRatioBaseline(window_days=200),
        "52wk_high_low_proximity": lambda horizon: Week52ProximityBaseline(window_days=252),
        "long_horizon_mean_reversion": lambda horizon: MeanReversionBaseline(lookback_days=horizon, deadband=config.LONG_HORIZON_DEADBAND[horizon]),
    }

    all_results = []
    trial_number = 0
    total_trials = len(signal_factories) * len(HORIZON_GRID)
    for signal_name, baseline_factory in signal_factories.items():
        for horizon in HORIZON_GRID:
            trial_number += 1
            print(f"\nTrial {trial_number}/{total_trials}: {signal_name} @ horizon={horizon}d")
            search = SpacedSignalSearch(TICKERS, decision_dates, horizon_days=horizon)
            result = search.run(
                baseline=baseline_factory(horizon),
                deadband=config.LONG_HORIZON_DEADBAND[horizon],
                param_name="signal_name",
                param_value=signal_name,
                n_folds=N_FOLDS,
            )
            result["trial_number"] = trial_number
            all_results.append(result)
            _print_summary(result)

    with open(OUTPUT_PATH, "w") as handle:
        json.dump(all_results, handle, indent=2)
    print(f"\nAll {len(all_results)} trials written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
