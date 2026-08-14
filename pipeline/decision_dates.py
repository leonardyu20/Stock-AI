"""
Resolves which dates a run should evaluate, and the broad price-cache window
needed to cover them -- pure date logic, independent of wiring up the
scorer/news client/pipeline (that's main.py's job).
"""

from datetime import datetime, timedelta

import config
from prices import PRICE_CACHE_PATH, get_trading_days


def resolve_price_cache_window(window_start, window_end, lookback_days=config.PRICE_CACHE_START_BUFFER_DAYS, horizon_days=config.PRICE_CACHE_END_BUFFER_DAYS):
    """Return a broad price window that covers the configured evaluation range."""
    start_date = datetime.strptime(window_start, "%Y-%m-%d").date()
    end_date = datetime.strptime(window_end, "%Y-%m-%d").date()
    cache_start = (start_date - timedelta(days=15 + lookback_days * 3)).isoformat()
    cache_end = (end_date + timedelta(days=horizon_days * 3 + 15)).isoformat()
    return cache_start, cache_end


def exclude_early_closes(dates, early_close_dates=None):
    """Drop NYSE half-day sessions (config.EARLY_CLOSE_DATES).

    On those days MARKET_CLOSE's flat 16:00 runs three hours past the real
    session close, so the news window picks up articles published after the
    price a trade would have filled at (phase_2b_summary.md Section 6).
    """
    excluded = config.EARLY_CLOSE_DATES if early_close_dates is None else early_close_dates
    return [d for d in dates if d not in excluded]


def phase2b_decision_dates(ticker, block_start, block_end, horizon_days=None,
                           range_start=None, early_close_dates=None):
    """Decision dates for one phase 2b block: trading days, optionally spaced
    for a non-overlapping track, with early closes removed.

    ORDER MATTERS, and it is spacing first, exclusion second. Spacing is
    positional (`dates[::horizon]`), so removing a day from the underlying
    calendar first would shift every later decision date and silently change
    the entire sample -- not just drop the contaminated one. Excluding after
    spacing leaves one wider gap where a half-day landed and every other date
    untouched, which is still non-overlapping and still leakage-safe.

    range_start anchors the spacing at the TRACK's start rather than this
    block's, so all three blocks sit on one shared spaced calendar. Without it
    the `[::horizon]` phase restarts at each block boundary, which is both a
    silent divergence from phase 2a's convention (SwingDatasetBuilder.build_many
    spaces one list spanning train+validation) and a way to place a block's
    first decision date fewer than `horizon` sessions after the previous
    block's last one. QuantModelSearch's embargo would still cover that
    boundary, but relying on the embargo to repair the sampling grid is not the
    same as sampling it correctly.

    horizon_days=None means daily sampling (the next-day track), where spacing
    is a no-op and range_start makes no difference.
    """
    anchor = range_start or block_start
    dates = get_trading_days(ticker, anchor, block_end, cache_path=PRICE_CACHE_PATH)
    if horizon_days:
        dates = dates[::horizon_days]
    dates = [d for d in dates if block_start <= d <= block_end]
    return exclude_early_closes(dates, early_close_dates=early_close_dates)


def resolve_decision_dates(run_mode="multi", decision_date=None, validation_dates=None):
    """Return the decision dates to evaluate for a single-T or multi-T run."""
    if run_mode == "single":
        if not decision_date:
            raise ValueError("decision_date is required when run_mode='single'")
        return [decision_date]

    if validation_dates:
        return list(validation_dates)

    if config.WINDOW_START and config.WINDOW_END:
        return get_trading_days(config.STOCK, config.WINDOW_START, config.WINDOW_END, cache_path=PRICE_CACHE_PATH)

    return []
