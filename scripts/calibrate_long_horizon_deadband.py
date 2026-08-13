"""
One-off calibration for LONG_HORIZON_DEADBAND (phase_2_summary.md's
long-horizon track, Section 8 step 3b work). Same percentile-matching
methodology already locked for RELATIVE_RETURN_DEADBAND (phase_1_summary.md
Section 3) and PEER_RELATIVE_DEADBAND (phase_2_summary.md Section 8): find
the threshold on |return| that reproduces the same ~31.24% flat fraction
config.DEADBAND (0.5%) produces on next-day |raw_return|, applied to *this*
distribution instead. One threshold per long-horizon grid value (63/126/252
trading days), since each horizon has its own natural return scale.

Pooled across all seven Big-Seven tickers, over PHASE2_DATE_BLOCKS'
train+validation span only (2012-05-18..2024-12-31) -- the sealed test
block is never used to decide a parameter. Uses raw daily sampling (every
trading day, not the long-horizon track's own non-overlapping decision
dates) since this is estimating an unconditional |return| distribution, not
running a walk-forward evaluation -- more samples means a better percentile
estimate, and overlapping windows introduce no leakage for this purpose
(no result is being reported from these numbers, just a threshold).

Run:
    python -m scripts.calibrate_long_horizon_deadband
"""

import statistics

import config
from prices import PRICE_CACHE_PATH, get_price_label, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
HORIZONS = [63, 126, 252]
TARGET_FLAT_FRACTION = 0.3124  # config.DEADBAND's reproduced flat fraction on AAPL's |raw_return|


def main():
    train_start, _ = config.PHASE2_DATE_BLOCKS["train"]
    _, validation_end = config.PHASE2_DATE_BLOCKS["validation"]

    for ticker in TICKERS:
        warm_price_cache(ticker, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    decision_dates = get_trading_days(TICKERS[0], train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days, {len(TICKERS)} tickers, train+validation only")

    for horizon in HORIZONS:
        abs_returns = []
        for ticker in TICKERS:
            for decision_date in decision_dates:
                info = get_price_label(ticker, decision_date, horizon_days=horizon, deadband=0.0, cache_path=PRICE_CACHE_PATH)
                if info is not None:
                    abs_returns.append(abs(info["return"]))

        abs_returns.sort()
        n = len(abs_returns)
        # Percentile via nearest-rank on the sorted |return| list -- the
        # value below which TARGET_FLAT_FRACTION of samples fall.
        rank = max(0, min(n - 1, int(TARGET_FLAT_FRACTION * n)))
        threshold = abs_returns[rank]
        realized_fraction = sum(1 for r in abs_returns if r < threshold) / n

        print(f"\nhorizon={horizon}d: {n} pooled samples")
        print(f"  median |return| = {statistics.median(abs_returns):.4f}")
        print(f"  threshold (target {TARGET_FLAT_FRACTION:.4%} flat) = {threshold:.5f}")
        print(f"  realized flat fraction at this threshold = {realized_fraction:.4%}")


if __name__ == "__main__":
    main()
