"""
Date/window utilities shared by the caching, fetching, and pipeline layers.

Kept dependency-free of those layers (only config.py and prices.py) so they
can import from here without creating an import cycle back through main.py.
"""

from datetime import datetime, time, timedelta, timezone

import config
from prices import MARKET_CLOSE, MARKET_TZ


def build_polygon_window_bounds(start, end):
    """Normalize window bounds to UTC datetimes, using market close for the end."""

    def _normalize(bound, end_of_day=False):
        if isinstance(bound, datetime):
            dt = bound if bound.tzinfo is not None else bound.replace(tzinfo=MARKET_TZ)
            return dt.astimezone(timezone.utc)

        if isinstance(bound, str):
            value = bound.strip()
            try:
                d = datetime.strptime(value, "%Y-%m-%d").date()
            except ValueError:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)

            clock_time = MARKET_CLOSE if end_of_day else time(0, 0)
            dt = datetime.combine(d, clock_time, tzinfo=MARKET_TZ)
            return dt.astimezone(timezone.utc)

        raise TypeError(f"Unsupported window bound type: {type(bound)}")

    return _normalize(start, end_of_day=False), _normalize(end, end_of_day=True)


def resolve_news_window(start_date, lookback_days=config.LOOKBACK_DAYS):
    """Return a start date for the news window based on the configured lookback."""
    if isinstance(start_date, datetime):
        base_date = start_date.date()
    elif isinstance(start_date, str):
        base_date = datetime.strptime(start_date, "%Y-%m-%d").date()
    else:
        raise TypeError(f"Unsupported date type: {type(start_date)}")

    current_date = base_date - timedelta(days=max(0, lookback_days))

    return datetime.combine(current_date, time(0, 0), tzinfo=MARKET_TZ).astimezone(timezone.utc)
