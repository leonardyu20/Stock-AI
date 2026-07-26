"""
Price labels via yfinance.

Given a ticker and a decision time T, produce the up/down/flat label the
sentiment pipeline is trying to predict:

    reference close (last SESSION completed as of T)
        --> future close (`horizon` trading sessions later)
        --> signed return --> {up, down, flat}

This is the "price label" side of Phase 1 verification (see project_summary.md
Section 6). It is deliberately built to respect the project's guardrails:

  * No look-ahead leakage. The reference close is the close of the last trading
    SESSION that has actually finished as of T. If T is mid-day, today's close
    has NOT happened yet, so we fall back to the previous session's close --
    exactly the "not using same-day close if T is mid-day" rule from Phase 2.

  * Trading days, not calendar days. `horizon` counts real trading sessions
    from the price index itself, so weekends/holidays are skipped automatically
    (horizon=1 => the next session that actually traded).

  * One explicit timezone. Everything is reasoned about in US market local time
    (America/New_York) so news timestamps and price timing can be aligned to a
    single clock later without silent off-by-a-day leaks.

  * Adjusted close. auto_adjust=True folds in splits/dividends, so a 2:1 split
    doesn't look like a -50% move. For short-horizon DIRECTION this is the
    defensible default (note: adjusted prices are restated retroactively -- fine
    for research labels, flagged in Phase 2 as a leakage nuance to stay aware of).

Install once:
    pip install yfinance

Run the self-test:
    python prices.py
"""

import json
import os
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

# ----------------------------- CONFIG -------------------------------------
MARKET_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc
# US equities regular-session close. Simplification: early-close days (e.g.
# day after Thanksgiving, Christmas Eve) close at 13:00, not 16:00. That only
# matters if T lands in the 13:00-16:00 window ON one of those rare days; the
# reference session would then be picked as "previous day" too conservatively,
# which is safe (never leaks), just slightly stale. Documented, not fixed.
MARKET_CLOSE = time(16, 0)
PRICE_CACHE_PATH = "price_cache.json"

_PRICE_CACHE_STATE = {"path": None, "payload": None}
# --------------------------------------------------------------------------


def _to_market_dt(t):
    """Normalize T (str 'YYYY-MM-DD', naive datetime, or aware datetime) to an
    aware datetime in MARKET_TZ.

    A bare date string like '2024-03-05' is treated as 2024-03-05 16:00 market
    time -- i.e. "as of that day's close." That makes the common backtest case
    (label a day by its own close) do the intuitive thing, while still refusing
    to peek at a close that hasn't happened for intraday T's.
    """
    if isinstance(t, str):
        t = t.strip()
        try:
            # date-only -> anchor at that session's close
            d = datetime.strptime(t, "%Y-%m-%d").date()
            return datetime.combine(d, MARKET_CLOSE, tzinfo=MARKET_TZ)
        except ValueError:
            t = datetime.fromisoformat(t)  # full timestamp, maybe with offset
    if not isinstance(t, datetime):
        raise TypeError(f"T must be str or datetime, got {type(t)}")
    if t.tzinfo is None:
        # naive datetime -> interpret in market time (explicit, no silent UTC)
        return t.replace(tzinfo=MARKET_TZ)
    return t.astimezone(MARKET_TZ)


def _to_utc_dt(dt):
    """Convert a market-aware datetime to UTC for consistent comparisons."""
    return dt.astimezone(UTC_TZ)


def _session_close_dt(session_date):
    """The wall-clock instant a given trading DATE's close occurs, in MARKET_TZ."""
    return datetime.combine(session_date, MARKET_CLOSE, tzinfo=MARKET_TZ)


def _coerce_date(value):
    if isinstance(value, datetime):
        return value.date()
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return datetime.fromisoformat(value.isoformat()).date()
    if isinstance(value, str):
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    raise TypeError(f"Unsupported date type: {type(value)}")


def _resolve_reference_session_index(session_dates, T_mkt):
    """Pick the reference session for T.

    Trading day:
      - before market close -> previous session
      - at/after market close -> same session

    Non-trading day:
      - use the next available trading session
    """
    target_date = T_mkt.date()

    for index, session_date in enumerate(session_dates):
        if session_date != target_date:
            continue

        if T_mkt < _session_close_dt(session_date):
            return index - 1 if index > 0 else None
        return index

    for index, session_date in enumerate(session_dates):
        if session_date > target_date:
            return index

    return None


def _normalize_price_cache_payload(payload):
    if isinstance(payload, dict) and payload.get("version") == 1 and isinstance(payload.get("tickers"), dict):
        return payload
    return {"version": 1, "tickers": {}}


def _load_price_cache(cache_path=PRICE_CACHE_PATH):
    state = _PRICE_CACHE_STATE
    if state["path"] == cache_path and state["payload"] is not None:
        return state["payload"]

    if not os.path.exists(cache_path):
        payload = {"version": 1, "tickers": {}}
    else:
        with open(cache_path, "r") as handle:
            try:
                payload = _normalize_price_cache_payload(json.load(handle))
            except json.JSONDecodeError:
                payload = {"version": 1, "tickers": {}}

    state["path"] = cache_path
    state["payload"] = payload
    return payload


def _save_price_cache(cache_path, payload):
    normalized = _normalize_price_cache_payload(payload)
    with open(cache_path, "w") as handle:
        json.dump(normalized, handle)
    _PRICE_CACHE_STATE["path"] = cache_path
    _PRICE_CACHE_STATE["payload"] = normalized


def _frame_to_price_window(frame, start_date, end_date):
    bars = {}
    for session_date, row in frame.iterrows():
        close_value = row.get("Close")
        if pd.isna(close_value):
            continue

        open_value = row.get("Open")
        bars[session_date.isoformat()] = {
            "open": None if pd.isna(open_value) else float(open_value),
            "close": float(close_value),
        }

    return {
        "start": start_date.isoformat(),
        "end": end_date.isoformat(),
        "bars": bars,
    }


def _window_covers_request(window, start_date, end_date):
    try:
        window_start = datetime.strptime(window["start"], "%Y-%m-%d").date()
        window_end = datetime.strptime(window["end"], "%Y-%m-%d").date()
    except (KeyError, TypeError, ValueError):
        return False
    return window_start <= start_date and window_end >= end_date


def _get_cached_daily_frame(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH):
    cache = _load_price_cache(cache_path)
    ticker_cache = cache.get("tickers", {}).get(ticker, {})
    windows = ticker_cache.get("windows", [])

    for window in windows:
        if not _window_covers_request(window, start_date, end_date):
            continue

        bars = window.get("bars", {})
        rows = []
        index = []
        for session_date_str, bar in bars.items():
            session_date = datetime.strptime(session_date_str, "%Y-%m-%d").date()
            if start_date <= session_date <= end_date:
                index.append(session_date)
                rows.append({"Open": bar.get("open"), "Close": bar.get("close")})

        if rows:
            frame = pd.DataFrame(rows, index=index)
            return frame.sort_index()

    return None


def _store_price_window(ticker, start_date, end_date, frame, cache_path=PRICE_CACHE_PATH):
    cache = _load_price_cache(cache_path)
    ticker_cache = cache.setdefault("tickers", {}).setdefault(ticker, {"windows": []})
    ticker_cache.setdefault("windows", []).append(_frame_to_price_window(frame, start_date, end_date))
    _save_price_cache(cache_path, cache)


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


def get_price_momentum_signal(ticker, T, lookback_days=3, deadband=0.0, cache_path=PRICE_CACHE_PATH):
    """Compute a simple momentum signal from the prior N trading sessions.

    The signal is based on the return from the close N sessions before the
    reference session to the reference session itself, using only data that is
    available as of T. This makes it leakage-safe and suitable as a simple
    price-based baseline.
    """
    T_mkt = _to_market_dt(T)

    start_date = (T_mkt - timedelta(days=15 + lookback_days * 3)).date()
    end_date = T_mkt.date()
    frame = _download_daily(ticker, start_date, end_date, cache_path=cache_path)
    if frame.empty:
        return None

    now = datetime.now(tz=UTC_TZ)
    frame = frame[[_to_utc_dt(_session_close_dt(d)) <= now for d in frame.index]]
    if frame.empty:
        return None

    dates = list(frame.index)
    ref_idx = _resolve_reference_session_index(dates, T_mkt)
    if ref_idx is None or ref_idx < lookback_days:
        return None

    prior_idx = ref_idx - lookback_days
    ref_date = dates[ref_idx]
    prior_date = dates[prior_idx]
    ref_open = frame.iloc[ref_idx]["Open"]
    prior_open = frame.iloc[prior_idx]["Open"]
    ref_close = float(frame.iloc[ref_idx]["Close"])
    prior_close = float(frame.iloc[prior_idx]["Close"])
    ret = ref_close / prior_close - 1.0

    if abs(ret) < deadband:
        label = "flat"
    elif ret > 0:
        label = "up"
    else:
        label = "down"

    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "prior_date": prior_date.isoformat(),
        "reference_open": None if pd.isna(ref_open) else float(ref_open),
        "reference_close": ref_close,
        "prior_open": None if pd.isna(prior_open) else float(prior_open),
        "prior_close": prior_close,
        "return": ret,
        "label": label,
    }
def get_price_label(ticker, T, horizon_days=1, deadband=0.0, cache_path=PRICE_CACHE_PATH):
    """Compute the price-direction label for one (ticker, T).

    Args:
        ticker:       e.g. "AAPL"
        T:            decision time. str 'YYYY-MM-DD' (=> that day's close),
                      or a datetime (naive => market time, aware => converted).
        horizon_days: number of TRADING sessions after the reference session
                      whose close is compared against it. Default 1 = next-day
                      close vs. close at T (the project's locked starting horizon).
        deadband:     absolute return threshold below which the move is labeled
                      "flat" instead of up/down. MUST be chosen before looking at
                      results (project guardrail). Default 0.0 = no flat band.

    Returns a dict:
        {
          "ticker", "T",
          "ref_date", "ref_close",       # session completed as of T
          "future_date", "future_close", # horizon sessions later
          "return", "label"              # signed pct return, {up,down,flat}
        }
    or None if the data can't support a leakage-safe label (T predates available
    history, or the future session hasn't happened / isn't available yet).

    If T falls on a non-trading day, the reference session is the next available
    trading session instead of the previous one.
    """
    T_mkt = _to_market_dt(T)

    # Pull a generous buffer: enough history behind T to find the reference
    # session across long holiday gaps, and enough ahead to cover `horizon`
    # trading days (which span more calendar days once weekends/holidays hit).
    start_date = (T_mkt - timedelta(days=15)).date()
    end_date = (T_mkt + timedelta(days=horizon_days * 3 + 15)).date()
    frame = _download_daily(ticker, start_date, end_date, cache_path=cache_path)
    if frame.empty:
        return None

    # Drop any not-yet-settled bar. yfinance returns the CURRENT trading day's
    # in-progress bar, whose "Close" is just the last trade, not the settled
    # close. Keep only sessions whose 16:00 close instant has actually passed,
    # so both the reference and future closes are always final prices. (In a
    # historical backtest T is in the past and this filters nothing; it only
    # bites at the live edge, where using an unsettled close would be a leak.)
    now = datetime.now(tz=UTC_TZ)
    frame = frame[[_to_utc_dt(_session_close_dt(d)) <= now for d in frame.index]]
    if frame.empty:
        return None

    dates = list(frame.index)

    # Reference session:
    # - trading day before close -> previous session
    # - trading day at/after close -> same session
    # - non-trading day -> next available trading session
    ref_idx = _resolve_reference_session_index(dates, T_mkt)
    if ref_idx is None:
        return None  # T is before the earliest close we fetched -- no reference

    future_idx = ref_idx + horizon_days
    if future_idx >= len(dates):
        return None  # future session not available yet (or beyond fetched range)

    ref_date, future_date = dates[ref_idx], dates[future_idx]
    ref_open = frame.iloc[ref_idx]["Open"]
    future_open = frame.iloc[future_idx]["Open"]
    ref_close = float(frame.iloc[ref_idx]["Close"])
    future_close = float(frame.iloc[future_idx]["Close"])
    ret = future_close / ref_close - 1.0

    if abs(ret) < deadband:
        label = "flat"
    elif ret > 0:
        label = "up"
    else:
        label = "down"

    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "ref_date": ref_date.isoformat(),
        "ref_open": None if pd.isna(ref_open) else float(ref_open),
        "ref_close": ref_close,
        "future_date": future_date.isoformat(),
        "future_open": None if pd.isna(future_open) else float(future_open),
        "future_close": future_close,
        "return": ret,
        "label": label,
    }


# ---------- self-test / hand-trace helper ---------------------------------
def _demo():
    """Small sanity pass. Read these against a chart to trust the labels
    (this is exactly the price-side of a Phase 1 hand-trace)."""
    ticker = "AAPL"
    cases = [
        # (T, horizon, deadband, note)
        ("2024-03-05", 1, 0.0, "date-only => as of 2024-03-05 close"),
        ("2024-03-05", 5, 0.0, "5 trading sessions ahead"),
        ("2024-03-05", 1, 0.01, "1% deadband -> small moves become 'flat'"),
        (datetime(2024, 3, 5, 11, 0), 1, 0.0,
         "mid-day T: today's close hasn't happened -> ref = prev session"),
        (datetime(2024, 3, 5, 16, 30), 1, 0.0,
         "after close: ref = same day (2024-03-05)"),
    ]
    print(f"Price-label self-test for {ticker} "
          f"(adjusted close, tz={MARKET_TZ.key}):\n")
    for T, h, db, note in cases:
        res = get_price_label(ticker, T, horizon_days=h, deadband=db)
        print(f"T={T!s:<20} horizon={h} deadband={db}")
        print(f"    # {note}")
        if res is None:
            print("    -> None (no leakage-safe label available)\n")
            continue
        print(f"    ref  {res['ref_date']}  close={res['ref_close']:.2f}")
        print(f"    fut  {res['future_date']}  close={res['future_close']:.2f}")
        print(f"    return={res['return']:+.4f}  label={res['label'].upper()}\n")


if __name__ == "__main__":
    _demo()
