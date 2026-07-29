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
