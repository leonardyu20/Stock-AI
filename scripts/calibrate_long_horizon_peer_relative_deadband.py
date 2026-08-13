"""
One-off calibration for LONG_HORIZON_PEER_RELATIVE_DEADBAND
(phase_2_summary.md's long-horizon track, feature-builder follow-on work).
Same percentile-matching methodology as scripts/calibrate_long_horizon_deadband.py,
applied to peer_relative_return instead of raw return -- needed separately
because reusing either DEADBAND or PEER_RELATIVE_DEADBAND here would repeat
the exact scale mismatch LONG_HORIZON_DEADBAND was built to fix: both of
those are calibrated for next-day return scales (raw and peer-relative
respectively), and peer-relative return has a smaller natural scale than
raw return at *any* horizon (shared Big-7 drift cancels out in the
difference), so a 63-252-day peer-relative return needs its own threshold,
not either next-day number and not LONG_HORIZON_DEADBAND (calibrated on raw
return, not peer-relative).

Pool mean return is computed exactly as
pipeline.long_horizon_dataset.LongHorizonDatasetBuilder._build_peer_relative
does it: fresh per date, from each pool ticker's own raw return, including
the ticker itself (decision A, matching PEER_RELATIVE_DEADBAND's own
convention) -- never from a precomputed/global average (guardrail 14).

Pooled across all seven Big-Seven tickers, over PHASE2_DATE_BLOCKS'
train+validation span only -- the sealed test block is never used to
decide a parameter. Uses raw daily sampling, same reasoning as
calibrate_long_horizon_deadband.py: estimating an unconditional
distribution, not running a walk-forward evaluation.

Run:
    python -m scripts.calibrate_long_horizon_peer_relative_deadband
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
        abs_peer_relative_returns = []
        for decision_date in decision_dates:
            raw_returns = {}
            for ticker in TICKERS:
                info = get_price_label(ticker, decision_date, horizon_days=horizon, deadband=0.0, cache_path=PRICE_CACHE_PATH)
                if info is not None:
                    raw_returns[ticker] = info["return"]
            if not raw_returns:
                continue

            pool_mean_return = sum(raw_returns.values()) / len(raw_returns)
            for ticker_return in raw_returns.values():
                abs_peer_relative_returns.append(abs(ticker_return - pool_mean_return))

        abs_peer_relative_returns.sort()
        n = len(abs_peer_relative_returns)
        rank = max(0, min(n - 1, int(TARGET_FLAT_FRACTION * n)))
        threshold = abs_peer_relative_returns[rank]
        realized_fraction = sum(1 for r in abs_peer_relative_returns if r < threshold) / n

        print(f"\nhorizon={horizon}d: {n} pooled samples")
        print(f"  median |peer_relative_return| = {statistics.median(abs_peer_relative_returns):.4f}")
        print(f"  threshold (target {TARGET_FLAT_FRACTION:.4%} flat) = {threshold:.5f}")
        print(f"  realized flat fraction at this threshold = {realized_fraction:.4%}")


if __name__ == "__main__":
    main()
