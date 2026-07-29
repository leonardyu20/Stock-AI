"""
Price data caching/fetching via yfinance.

Single responsibility: get daily open/close bars for a ticker/date-range,
persisting them to price_bars so repeat calls don't re-hit yfinance. Contains
no label/direction logic -- that's prices/labels.py, which depends on this
module (_download_daily), not the other way around.
"""

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

import config
import database

PRICE_CACHE_PATH = config.DATABASE_PATH


def _coerce_date(value):
    if isinstance(value, datetime):
        return value.date()
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return datetime.fromisoformat(value.isoformat()).date()
    if isinstance(value, str):
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    raise TypeError(f"Unsupported date type: {type(value)}")


def _get_cached_daily_frame(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH):
    """Returns cached bars for [start_date, end_date], or None if the ticker's
    accumulated cache doesn't span the full requested range.

    Assumes bars are always fetched in ever-widening, contiguous windows (true
    for how warm_price_cache/_download_daily are actually called in this
    project -- one broad window warmed up front, narrower sub-windows queried
    after). It does not detect gaps from two disjoint fetches for the same
    ticker; if that usage pattern is ever introduced, this needs real
    gap-detection instead of a MIN/MAX span check.
    """
    conn = database.connect(cache_path)
    bounds = conn.execute(
        "SELECT MIN(date) AS min_date, MAX(date) AS max_date FROM price_bars WHERE ticker = ?",
        (ticker,),
    ).fetchone()
    if bounds["min_date"] is None:
        return None

    cached_start = datetime.strptime(bounds["min_date"], "%Y-%m-%d").date()
    cached_end = datetime.strptime(bounds["max_date"], "%Y-%m-%d").date()
    if not (cached_start <= start_date and cached_end >= end_date):
        return None

    rows = conn.execute(
        "SELECT date, open, close FROM price_bars WHERE ticker = ? AND date >= ? AND date <= ? ORDER BY date",
        (ticker, start_date.isoformat(), end_date.isoformat()),
    ).fetchall()
    if not rows:
        return None

    index = [datetime.strptime(row["date"], "%Y-%m-%d").date() for row in rows]
    return pd.DataFrame(
        {"Open": [row["open"] for row in rows], "Close": [row["close"] for row in rows]},
        index=index,
    )


def _store_price_window(ticker, start_date, end_date, frame, cache_path=PRICE_CACHE_PATH):
    conn = database.connect(cache_path)
    rows = []
    for session_date, row in frame.iterrows():
        close_value = row.get("Close")
        if pd.isna(close_value):
            continue

        open_value = row.get("Open")
        rows.append((
            ticker,
            session_date.isoformat(),
            None if pd.isna(open_value) else float(open_value),
            float(close_value),
        ))

    conn.executemany(
        "INSERT OR REPLACE INTO price_bars (ticker, date, open, close) VALUES (?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def warm_price_cache(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH):
    """Fetch and persist open/close bars for a configured ticker/window."""
    start_date = _coerce_date(start_date)
    end_date = _coerce_date(end_date)

    frame = _download_daily_frame(ticker, start_date, end_date)
    if not frame.empty:
        _store_price_window(ticker, start_date, end_date, frame, cache_path=cache_path)
    return frame


def _download_daily_frame(ticker, start_date, end_date):
    """Daily adjusted open/close bars for [start_date, end_date] (inclusive-ish).

    Returns a DataFrame with Open and Close indexed by trading date (python date
    objects), or an empty DataFrame if nothing came back.
    """
    df = yf.download(
        ticker,
        start=start_date.isoformat(),
        # yfinance `end` is exclusive, so push it out one day to include end_date
        end=(end_date + timedelta(days=1)).isoformat(),
        interval="1d",
        auto_adjust=True,
        progress=False,
        # keep behavior stable across yfinance versions
        actions=False,
    )
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "Close"])

    open_values = df["Open"]
    close_values = df["Close"]
    if isinstance(open_values, pd.DataFrame):
        open_values = open_values.iloc[:, 0]
    if isinstance(close_values, pd.DataFrame):
        close_values = close_values.iloc[:, 0]

    frame = pd.DataFrame({"Open": open_values, "Close": close_values})
    frame.index = [ts.date() for ts in frame.index]
    return frame.dropna(subset=["Close"])


def _download_daily(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH):
    """Daily adjusted bars for [start_date, end_date] (dates, inclusive-ish).

    Returns a DataFrame with Open and Close indexed by trading date (python date
    objects), or an empty DataFrame if nothing came back.
    """
    cached_frame = _get_cached_daily_frame(ticker, start_date, end_date, cache_path=cache_path)
    if cached_frame is not None and not cached_frame.empty:
        return cached_frame

    frame = _download_daily_frame(ticker, start_date, end_date)
    if not frame.empty:
        _store_price_window(ticker, start_date, end_date, frame, cache_path=cache_path)
    return frame


def get_trading_days(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH):
    """Return the trading-session dates available for a ticker in a date range."""
    start_date = _coerce_date(start_date)
    end_date = _coerce_date(end_date)

    frame = _download_daily(ticker, start_date, end_date, cache_path=cache_path)
    if frame.empty:
        return []

    return [session_date.isoformat() for session_date in frame.index if start_date <= session_date <= end_date]
