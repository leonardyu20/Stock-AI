"""
Price labels via yfinance.

Given a ticker and a decision time T, produce the up/down/flat label the
sentiment pipeline is trying to predict:

    reference close (last SESSION completed as of T)
        --> future close (`horizon` trading sessions later)
        --> signed return --> {up, down, flat}

This is the "price label" side of Phase 1 verification (see phase_1_summary.md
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

Depends on prices/cache.py for the underlying bars (_download_daily) -- this
module's single responsibility is turning bars into a leakage-safe label/
signal, not fetching or caching them.
"""

import statistics
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import config
from .cache import PRICE_CACHE_PATH, _download_daily

MARKET_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc
# US equities regular-session close. Simplification: early-close days (e.g.
# day after Thanksgiving, Christmas Eve) close at 13:00, not 16:00. That only
# matters if T lands in the 13:00-16:00 window ON one of those rare days; the
# reference session would then be picked as "previous day" too conservatively,
# which is safe (never leaks), just slightly stale. Documented, not fixed.
MARKET_CLOSE = time(16, 0)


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


def _ema_series(values, period):
    """Exponential moving average series, seeded by a simple average of the
    first `period` values (index period-1), then the standard recursive EMA
    formula (EMA[i] = value[i]*k + EMA[i-1]*(1-k), k = 2/(period+1)) for
    every value after. Returns a list the same length as `values`, with
    None for indices before the seed (undefined)."""
    k = 2.0 / (period + 1)
    result = [None] * len(values)
    if len(values) < period:
        return result
    result[period - 1] = sum(values[:period]) / period
    for i in range(period, len(values)):
        result[i] = values[i] * k + result[i - 1] * (1 - k)
    return result


def get_price_macd_signal(ticker, T, fast=12, slow=26, signal=9, cache_path=PRICE_CACHE_PATH):
    """Compute a MACD (Moving Average Convergence Divergence) signal over
    the reference session's trailing history -- the standard swing-scale
    technical indicator, at its standard 12/26/9-day EMA parameterization
    (swing track, phase_2_summary.md Section 8, step 3b).

    macd_line = EMA(fast) - EMA(slow) of daily closes; signal_line =
    EMA(signal) of the macd_line series itself. Direction is left to the
    caller (see pipeline.baselines.MacdBaseline): macd_line above
    signal_line is the standard bullish reading, below is bearish -- same
    crossover framing as get_price_sma_ratio_signal-based crossovers, just
    using exponential rather than simple moving averages.

    Returns histogram_ratio = (macd_line - signal_line) / slow_ema, a
    scale-free normalization comparable across differently-priced tickers
    -- same reasoning as MovingAverageCrossoverBaseline's fast_sma/slow_sma
    ratio -- rather than the raw (price-unit) histogram.

    Uses a much longer lookback buffer than get_price_sma_ratio_signal et
    al. (4x the slow period, plus the signal period): EMAs are seeded here
    by a simple average over their first `period` values and then converge
    recursively, so too short a lookback leaves real burn-in error in the
    seed. Not rigorously bias-free, but a documented, reasonable
    simplification, consistent with this project's existing preference for
    simple technical-indicator approximations (e.g. get_price_rsi_signal's
    non-Wilder-smoothed averaging).

    Leakage-safe by the same settled-session logic as every other signal
    in this module: only uses sessions whose close has actually passed as
    of T.
    """
    T_mkt = _to_market_dt(T)
    buffer_sessions = slow * 4 + signal

    start_date = (T_mkt - timedelta(days=15 + buffer_sessions * 2)).date()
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
    if ref_idx is None or ref_idx < buffer_sessions - 1:
        return None

    closes = [float(frame.iloc[i]["Close"]) for i in range(0, ref_idx + 1)]
    fast_ema = _ema_series(closes, fast)
    slow_ema = _ema_series(closes, slow)

    macd_values = [f - s for f, s in zip(fast_ema, slow_ema) if f is not None and s is not None]
    if len(macd_values) < signal:
        return None
    signal_series = _ema_series(macd_values, signal)

    macd_value = macd_values[-1]
    signal_value = signal_series[-1]
    ref_slow_ema = slow_ema[ref_idx]
    if signal_value is None or ref_slow_ema in (None, 0):
        return None

    ref_date = dates[ref_idx]
    histogram_ratio = (macd_value - signal_value) / ref_slow_ema

    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "macd": macd_value,
        "signal_line": signal_value,
        "histogram_ratio": histogram_ratio,
    }


def get_price_momentum_signal(ticker, T, lookback_days=3, deadband=config.DEADBAND, cache_path=PRICE_CACHE_PATH):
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


def get_price_sma_ratio_signal(ticker, T, window_days=10, deadband=config.DEADBAND, cache_path=PRICE_CACHE_PATH):
    """Compute a simple-moving-average-ratio signal: the reference session's
    close relative to its own trailing N-session average.

    Rule: price above its SMA -> "up" (short-term uptrend relative to its own
    recent history), price below -> "down". Like get_price_momentum_signal,
    this only uses sessions settled as of T, so it's leakage-safe and
    suitable as a simple price-based rule (no news, no fitted model).
    """
    T_mkt = _to_market_dt(T)

    start_date = (T_mkt - timedelta(days=15 + window_days * 3)).date()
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
    if ref_idx is None or ref_idx < window_days - 1:
        return None

    window_closes = [float(frame.iloc[i]["Close"]) for i in range(ref_idx - window_days + 1, ref_idx + 1)]
    sma = sum(window_closes) / window_days
    ref_date = dates[ref_idx]
    ref_close = window_closes[-1]
    ratio = ref_close / sma - 1.0

    if abs(ratio) < deadband:
        label = "flat"
    elif ratio > 0:
        label = "up"
    else:
        label = "down"

    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "reference_close": ref_close,
        "window_days": window_days,
        "sma": sma,
        "ratio": ratio,
        "label": label,
    }


def get_price_rsi_signal(ticker, T, window_days=14, overbought=70, oversold=30, cache_path=PRICE_CACHE_PATH):
    """Compute an RSI (Relative Strength Index) signal over the reference
    session's trailing window_days daily changes.

    Unlike get_price_momentum_signal/get_price_sma_ratio_signal, this
    deliberately does NOT resolve to an "up"/"down" label -- RSI's
    directional meaning is genuinely ambiguous (contrarian "overbought ->
    pullback" vs. momentum "still trending"), so that interpretation is left
    to the caller (see pipeline.baselines.RsiContrarianBaseline /
    RsiMomentumBaseline). Returns "regime": "overbought" (RSI >= overbought),
    "oversold" (RSI <= oversold), or "neutral" -- using the literature-
    standard 70/30 bands, not thresholds fit to this data.

    Uses a simple (not Wilder-smoothed) average of gains/losses over the
    window -- a common simplification, and consistent with this project's
    preference for simple, interpretable price rules.
    """
    T_mkt = _to_market_dt(T)

    start_date = (T_mkt - timedelta(days=15 + window_days * 3)).date()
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
    if ref_idx is None or ref_idx < window_days:
        return None  # need window_days changes -> window_days + 1 closes

    closes = [float(frame.iloc[i]["Close"]) for i in range(ref_idx - window_days, ref_idx + 1)]
    changes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [change for change in changes if change > 0]
    losses = [-change for change in changes if change < 0]
    avg_gain = sum(gains) / window_days
    avg_loss = sum(losses) / window_days

    if avg_gain == 0 and avg_loss == 0:
        rsi = 50.0  # no movement at all over the window -- neutral by definition
    elif avg_loss == 0:
        rsi = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))

    if rsi >= overbought:
        regime = "overbought"
    elif rsi <= oversold:
        regime = "oversold"
    else:
        regime = "neutral"

    ref_date = dates[ref_idx]
    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "window_days": window_days,
        "rsi": rsi,
        "regime": regime,
    }


def get_price_volatility_signal(ticker, T, window_days=10, cache_path=PRICE_CACHE_PATH):
    """Compute realized volatility (population std of daily returns) over
    the reference session's trailing window_days.

    Exploratory/unvalidated (phase_2_summary.md Section 8, step 3): unlike
    get_price_momentum_signal/get_price_sma_ratio_signal/get_price_rsi_signal,
    this was never walk-forward tested in this project -- its window is a
    round-number convention, not evidence. Leakage-safe by the same
    settled-session logic as those functions (only sessions whose close
    has actually passed as of T).
    """
    T_mkt = _to_market_dt(T)

    start_date = (T_mkt - timedelta(days=15 + window_days * 3)).date()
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
    if ref_idx is None or ref_idx < window_days:
        return None  # need window_days returns -> window_days + 1 closes

    closes = [float(frame.iloc[i]["Close"]) for i in range(ref_idx - window_days, ref_idx + 1)]
    daily_returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    volatility = statistics.pstdev(daily_returns)

    ref_date = dates[ref_idx]
    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "window_days": window_days,
        "volatility": volatility,
    }


def get_price_volume_ratio_signal(ticker, T, window_days=20, cache_path=PRICE_CACHE_PATH):
    """Compute the reference session's volume relative to its own trailing
    N-session average volume (mirrors get_price_sma_ratio_signal's
    structure exactly, substituting Volume for Close).

    Exploratory/unvalidated (phase_2_summary.md Section 8, step 3): never
    walk-forward tested in this project; window is a round-number
    convention (20 trading days =~ 1 calendar month), not evidence.
    Leakage-safe: only uses sessions settled as of T. Legacy price_bars
    rows fetched before the volume column existed (database.py's
    migration) have a NULL volume -- treated as missing data here (returns
    None for that date) rather than computing a bogus ratio.
    """
    T_mkt = _to_market_dt(T)

    start_date = (T_mkt - timedelta(days=15 + window_days * 3)).date()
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
    if ref_idx is None or ref_idx < window_days - 1:
        return None

    window_volumes = [frame.iloc[i]["Volume"] for i in range(ref_idx - window_days + 1, ref_idx + 1)]
    if any(pd.isna(v) for v in window_volumes):
        return None  # legacy NULL-volume row in this window -- can't compute a real ratio

    window_volumes = [float(v) for v in window_volumes]
    average_volume = sum(window_volumes) / window_days
    if average_volume == 0:
        return None  # degenerate (all-zero volume window) -- ratio undefined, not zero

    ref_date = dates[ref_idx]
    ref_volume = window_volumes[-1]
    ratio = ref_volume / average_volume - 1.0

    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "window_days": window_days,
        "reference_volume": ref_volume,
        "average_volume": average_volume,
        "ratio": ratio,
    }


def get_price_52wk_extremes_signal(ticker, T, window_days=252, cache_path=PRICE_CACHE_PATH):
    """Compute proximity to the reference session's trailing N-session
    high/low (the "52-week high/low" anomaly, George & Hwang 2004, for the
    long-horizon track -- phase_2_summary.md Section 8, step 3b).

    proximity = (reference_close - window_low) / (window_high - window_low),
    naturally bounded in [0, 1]: 1.0 means the reference session closed
    exactly at its own trailing window high, 0.0 exactly at its low. The
    window's high/low include the reference session itself, matching
    George & Hwang's own "price as a fraction of 52-week high" measure, not
    excluding the current session. Direction is left to the caller (see
    pipeline.baselines.Week52ProximityBaseline) -- like
    get_price_rsi_signal, this returns the raw reading, not a label,
    since "near the extremes" vs. "in the middle" (not "high" vs. "low")
    is the meaningful split here.

    Leakage-safe by the same settled-session logic as every other signal in
    this module: only uses sessions whose close has actually passed as of T.
    """
    T_mkt = _to_market_dt(T)

    start_date = (T_mkt - timedelta(days=15 + window_days * 3)).date()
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
    if ref_idx is None or ref_idx < window_days - 1:
        return None

    window_closes = [float(frame.iloc[i]["Close"]) for i in range(ref_idx - window_days + 1, ref_idx + 1)]
    window_high = max(window_closes)
    window_low = min(window_closes)
    ref_date = dates[ref_idx]
    ref_close = window_closes[-1]

    if window_high == window_low:
        return None  # degenerate (flat) window -- proximity undefined

    proximity = (ref_close - window_low) / (window_high - window_low)

    return {
        "ticker": ticker,
        "T": T_mkt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "reference_close": ref_close,
        "window_days": window_days,
        "window_high": window_high,
        "window_low": window_low,
        "proximity": proximity,
    }


def get_price_label(ticker, T, horizon_days=1, deadband=config.DEADBAND, cache_path=PRICE_CACHE_PATH):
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


def get_relative_price_label(ticker, benchmark, T, horizon_days=1, deadband=config.DEADBAND, cache_path=PRICE_CACHE_PATH):
    """Like get_price_label, but the label is derived from the stock's return
    RELATIVE TO a benchmark's return over the same window, not the stock's
    raw return -- sign(stock_return - benchmark_return) instead of
    sign(stock_return).

    Motivation (phase_1_summary.md Section 8): a stock with a strong
    multi-year upward drift makes "always predict up" a stubbornly hard
    baseline to beat on raw direction, since a model doesn't need to predict
    direction well, just better than the market's own drift. Relative return
    nets that shared drift out, testing whether sentiment predicts genuine
    outperformance/underperformance instead.

    Returns a dict with "return" (the relative return) and "label", plus
    "stock_return"/"benchmark_return" for inspection, or None if either
    leg's label can't be computed, or if the two legs somehow resolve to
    different reference/future sessions (e.g. one ticker has a data gap) --
    comparing mismatched windows would be worse than declining to label.
    """
    stock_info = get_price_label(ticker, T, horizon_days=horizon_days, deadband=0.0, cache_path=cache_path)
    benchmark_info = get_price_label(benchmark, T, horizon_days=horizon_days, deadband=0.0, cache_path=cache_path)
    if stock_info is None or benchmark_info is None:
        return None

    if (
        stock_info["ref_date"] != benchmark_info["ref_date"]
        or stock_info["future_date"] != benchmark_info["future_date"]
    ):
        return None

    relative_return = stock_info["return"] - benchmark_info["return"]
    if abs(relative_return) < deadband:
        label = "flat"
    elif relative_return > 0:
        label = "up"
    else:
        label = "down"

    return {
        "ticker": ticker,
        "benchmark": benchmark,
        "T": stock_info["T"],
        "ref_date": stock_info["ref_date"],
        "future_date": stock_info["future_date"],
        "stock_return": stock_info["return"],
        "benchmark_return": benchmark_info["return"],
        "return": relative_return,
        "label": label,
    }
