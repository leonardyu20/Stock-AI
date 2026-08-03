"""
Re-tests the price-only signals already validated on raw direction
(MomentumBaseline, SmaRatioBaseline, RsiContrarianBaseline,
RsiMomentumBaseline -- see test_momentum_signal.py, test_sma_ratio_signal.py,
test_rsi_signal.py) against the QQQ-relative label instead: sign(stock_return
- benchmark_return), config.RELATIVE_RETURN_DEADBAND, rather than raw
direction. Nets out AAPL's own drift, which is what makes "always predict
up" a strong baseline to begin with (project_summary.md Section 8) -- so
this checks whether any of these signals predicts genuine outperformance/
underperformance vs. the market, not just whether AAPL went up.

Reuses each signal's already-locked grid (same values as the raw-direction
runs) so results are directly comparable -- not re-tuned for this label
variant.

Scope is strictly train + validation (config.DATE_BLOCKS); the sealed test
block is never touched here.

Run:
    python -m scripts.test_signals_vs_benchmark
"""

import config
from pipeline.baselines import MomentumBaseline, RsiContrarianBaseline, RsiMomentumBaseline, SmaRatioBaseline
from pipeline.signal_search import SignalSearch
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

BENCHMARK = "QQQ"
MOMENTUM_LOOKBACK_VALUES = [1, 3, 5, 10, 20]
SMA_WINDOW_VALUES = [5, 10, 20, 50]
RSI_WINDOW_VALUES = [7, 14, 21]
N_FOLDS = 5


def _print_results(label, results, param_name):
    print(f"\n{label}, ranked best-worst-case-fold first:")
    print(f"{param_name:>12} {'min_delta':>10} {'mean_delta':>11}")
    for result in results:
        print(
            f"{result[param_name]:>12} "
            f"{result['min_delta_over_always_up']:>+10.2%} {result['mean_delta_over_always_up']:>+11.2%}"
        )


def main():
    train_start, _ = config.DATE_BLOCKS["train"]
    _, validation_end = config.DATE_BLOCKS["validation"]

    print(f"Priming price cache for {config.STOCK} and {BENCHMARK}, {train_start}..{validation_end}")
    warm_price_cache(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    warm_price_cache(BENCHMARK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(config.STOCK, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (test block excluded)")

    search = SignalSearch(config.STOCK, decision_dates)

    momentum_results = search.run(
        baseline_factory=lambda lookback_days: MomentumBaseline(lookback_days=lookback_days),
        param_name="lookback_days",
        param_values=MOMENTUM_LOOKBACK_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path="data/results/momentum_vs_qqq_search_results.json",
        benchmark=BENCHMARK,
    )
    _print_results("Momentum vs. QQQ-relative label", momentum_results, "lookback_days")

    sma_results = search.run(
        baseline_factory=lambda window_days: SmaRatioBaseline(window_days=window_days),
        param_name="window_days",
        param_values=SMA_WINDOW_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path="data/results/sma_ratio_vs_qqq_search_results.json",
        benchmark=BENCHMARK,
    )
    _print_results("SMA-ratio vs. QQQ-relative label", sma_results, "window_days")

    rsi_contrarian_results = search.run(
        baseline_factory=lambda window_days: RsiContrarianBaseline(window_days=window_days),
        param_name="window_days",
        param_values=RSI_WINDOW_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path="data/results/rsi_contrarian_vs_qqq_search_results.json",
        benchmark=BENCHMARK,
    )
    _print_results("RSI contrarian vs. QQQ-relative label", rsi_contrarian_results, "window_days")

    rsi_momentum_results = search.run(
        baseline_factory=lambda window_days: RsiMomentumBaseline(window_days=window_days),
        param_name="window_days",
        param_values=RSI_WINDOW_VALUES,
        horizon_days=config.PREDICTION_HORIZON_DAYS,
        n_folds=N_FOLDS,
        output_path="data/results/rsi_momentum_vs_qqq_search_results.json",
        benchmark=BENCHMARK,
    )
    _print_results("RSI momentum vs. QQQ-relative label", rsi_momentum_results, "window_days")


if __name__ == "__main__":
    main()
