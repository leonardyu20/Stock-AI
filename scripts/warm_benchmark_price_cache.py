"""
Primes the price cache for a benchmark ticker (e.g. QQQ) across the full
locked date-block span, so its returns can be used to compute a
relative-return label -- predicting sign(stock_return - benchmark_return)
instead of raw direction (Section 8, step 11) -- alongside each Big Seven
stock's own return.

Unlike article fetching, this hits yfinance (not Polygon), which isn't
rate-limited the same way -- no manual pacing needed.

Run:
    python -m scripts.warm_benchmark_price_cache [ticker]

ticker defaults to QQQ.
"""

import sys

import config
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache


def _full_date_block_span():
    """The single date range covering all three locked blocks (matches
    build_training_dataset.py's helper of the same name)."""
    starts = [start for start, _ in config.DATE_BLOCKS.values()]
    ends = [end for _, end in config.DATE_BLOCKS.values()]
    return min(starts), max(ends)


def main(ticker="QQQ"):
    window_start, window_end = _full_date_block_span()
    print(f"Priming price cache for {ticker}, {window_start}..{window_end}")
    warm_price_cache(ticker, window_start, window_end, cache_path=PRICE_CACHE_PATH)

    trading_days = get_trading_days(ticker, window_start, window_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(trading_days)} trading days cached for {ticker}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "QQQ")
