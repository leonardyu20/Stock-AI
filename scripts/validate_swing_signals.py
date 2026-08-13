"""
CLI entrypoint for the swing track's walk-forward validation passes
(phase_2_summary.md Section 8, step 3b).

Batch 1 (trials 1-12): the "watch first" price-based candidates -- swing
momentum, short-term reversal, and moving-average crossover (both the
10d/20d and 20d/50d pairs) -- each swept across the locked {5, 10, 20}
trading-day grid. Decided and run first.

Batch 2 (trials 13-21), added after seeing batch 1's results: the three
remaining price-based candidates -- MACD (standard 12/26/9-day EMA
parameterization, forward-grading horizon swept, the signal's own EMA
periods fixed -- same "fixed signal window, swept grading horizon"
pattern as the long-horizon track's 200-day trend filter), volume-
confirmed breakout (window_days paired to horizon, like momentum), and
volatility squeeze (window_days paired to horizon; the pure literature
claim -- contraction precedes expansion -- doesn't specify a direction on
its own, resolved by gating on volatility contraction and reading
direction from the same window's momentum, a decision made explicit in
VolatilitySqueezeBaseline's docstring). Cross-sectional rotation and
swing-window sentiment are excluded from both batches: rotation needs a
genuinely different rank/select/portfolio-return evaluation, not a
baseline fitting this per-ticker harness (deferred to its own session,
same as the long-horizon track's rotation candidate); sentiment needs
SentimentAggregator's recency-half-life fixed first (hardcoded for phase
1's 2-day window, would silently collapse at a 20-day one) plus its own
scope decision.

4 signals x 3 horizons (batch 1) + 3 signals x 3 horizons (batch 2) = 21
trials total across both batches -- disclosed as separate batches, not
silently merged into "trials locked in advance," per guardrail 3: a trial
decided after seeing prior results carries a higher multiple-comparisons
burden than one decided up front.

Reuses momentum's own MomentumBaseline/MeanReversionBaseline as-is at this
track's grid (short-term reversal is mechanically identical to the
long-horizon track's mean-reversion signal, just at a different horizon --
same class, no new code). Moving-average crossover, MACD, volume-confirmed
breakout, and volatility squeeze all leave their own internal flat-call/
gate deadbands at their documented defaults, unrecalibrated -- matching how
the long-horizon track's 200-day trend filter also left SmaRatioBaseline's
internal deadband alone: the up/down call is each signal's actual
hypothesis, "flat"/no-call is a secondary edge case. The *label* deadband
(grading side) is always this track's own calibrated SWING_DEADBAND for
the trial's horizon, regardless of which baseline is under test.

Uses 5 folds (not the long-horizon track's 3): swing's much healthier
sample counts (~635 pooled windows/ticker at horizon=5, vs. long-horizon's
~12 at horizon=252) don't need the same fold reduction (guardrail 1).
Scope is the full PHASE2_DATE_BLOCKS train+validation span -- see
pipeline/spaced_signal_search.py's module docstring for why this track
pools across tickers, uses non-overlapping horizon-spaced dates, and skips
embargo.

Run:
    python -m scripts.validate_swing_signals
"""

import json

import config
from pipeline.baselines import (
    MacdBaseline,
    MeanReversionBaseline,
    MomentumBaseline,
    MovingAverageCrossoverBaseline,
    VolatilitySqueezeBaseline,
    VolumeConfirmedBreakoutBaseline,
)
from pipeline.spaced_signal_search import SpacedSignalSearch
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
HORIZON_GRID = [5, 10, 20]
N_FOLDS = 5
OUTPUT_PATH = "data/results/swing_signal_search_results.json"

# (signal_name, baseline_factory(horizon) -> Baseline). First 4 entries
# (12 trials) were locked and run first; the remaining 3 (9 more trials)
# were added in a second, later-decided batch -- see the module
# docstring's disclosure of this (guardrail 3).
SIGNAL_FACTORIES = {
    "swing_momentum": lambda horizon: MomentumBaseline(lookback_days=horizon, deadband=config.SWING_DEADBAND[horizon]),
    "short_term_reversal": lambda horizon: MeanReversionBaseline(lookback_days=horizon, deadband=config.SWING_DEADBAND[horizon]),
    "ma_crossover_10_20": lambda horizon: MovingAverageCrossoverBaseline(fast_window_days=10, slow_window_days=20),
    "ma_crossover_20_50": lambda horizon: MovingAverageCrossoverBaseline(fast_window_days=20, slow_window_days=50),
    "macd": lambda horizon: MacdBaseline(),
    "volume_confirmed_breakout": lambda horizon: VolumeConfirmedBreakoutBaseline(window_days=horizon),
    "volatility_squeeze": lambda horizon: VolatilitySqueezeBaseline(window_days=horizon),
}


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

    all_results = []
    trial_number = 0
    total_trials = len(SIGNAL_FACTORIES) * len(HORIZON_GRID)
    for signal_name, baseline_factory in SIGNAL_FACTORIES.items():
        for horizon in HORIZON_GRID:
            trial_number += 1
            print(f"\nTrial {trial_number}/{total_trials}: {signal_name} @ horizon={horizon}d")
            search = SpacedSignalSearch(TICKERS, decision_dates, horizon_days=horizon)
            result = search.run(
                baseline=baseline_factory(horizon),
                deadband=config.SWING_DEADBAND[horizon],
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
