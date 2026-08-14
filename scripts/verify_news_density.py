"""
Phase 2b, Section 4 follow-on to scripts/verify_news_history_depth.py:
measure whether Polygon's news coverage is DENSE enough to be usable, per
year, not just reachable.

WHY THIS EXISTS. The depth probe found Polygon reaches back to 2018-11-18
for all seven tickers -- deeper than phase 1's recorded ~5 years. But its
50-oldest-article sample showed those articles spanning years, i.e. roughly
one article per fortnight at the start of the reachable range. A date being
reachable says nothing about whether a 2-day sentiment window landing on it
contains any articles at all, and an empty window produces no sentiment
features. So the real bound on 2b's train/validation range (guardrail 16)
is where density becomes sufficient, which is what this script measures.

WHAT IT MEASURES. For each (ticker, year), the headline number is the
fraction of trading days whose news window is NON-EMPTY after the production
pipeline's own filters. It deliberately reuses production logic rather than
approximating it:
  - window bounds: resolve_news_window / build_polygon_window_bounds, the
    same functions DatasetBuilder's decision dates go through, so a "day"
    here means exactly what it means in a real run;
  - PolygonNewsClient._parse_articles, so the `tickers` field is captured
    identically (filter_relevant_articles depends on it);
  - dedupe_articles then filter_relevant_articles, in that order -- the
    production order (fetch -> dedup -> relevance -> score -> aggregate).
A raw Polygon article count would overstate usable density substantially,
since the strict relevance rule (at most 1 other tagged ticker) drops
multi-company roundups, and those are a large share of thin-era coverage.

REFERENCE BAR. Phase 1's usable era, under this same strict relevance rule,
gave ~8.7 relevant articles per decision date and only 9 zero-article dates
across its whole span (pipeline/relevance.py's docstring). A year whose
non-empty-window fraction is far below ~100%, or whose mean is far below
~8.7, is not comparable to the data phase 1's conclusions rest on.

RATE LIMIT. Polygon's tier here allows 5 requests/minute. This makes exactly
one request per (ticker, year) cell, PROBE_DELAY_SECONDS apart, and refuses
outright to run a grid larger than MAX_REQUESTS -- split the run instead of
lowering the delay. The default grid is the binding ticker (TSLA, the last
to gain coverage) across 4 candidate years: 4 calls.

It writes nothing to pipeline.db -- same reasoning as the depth probe (a
year-wide window recorded in the coverage ledger would make multi mode treat
that whole span as fetched). Trading-day lookups read the existing price
cache and can fall back to yfinance, which is unrelated to Polygon's limit.

Run (default 4-call pass, the binding ticker across candidate years):
    python -m scripts.verify_news_density

Confirm a chosen year across all seven, one 7-call pass:
    python -m scripts.verify_news_density --tickers ALL --years 2022

Spot-check an arbitrary sub-year window (--windows takes START:END pairs).
Prefer short windows for interior checks: a dense month saturates the page
limit near its start, so a quarter would leave most of it unevaluated:
    python -m scripts.verify_news_density --windows 2022-07-01:2022-07-31
"""

import argparse
import sys
import time as time_module

import requests

import config
from pipeline.dedup import dedupe_articles
from pipeline.news_client import POLYGON_NEWS_URL, PolygonNewsClient
from pipeline.relevance import filter_relevant_articles
from pipeline.time_windows import build_polygon_window_bounds, resolve_news_window
from prices import get_trading_days

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
# TSLA is the binding ticker from the depth probe (last to gain any coverage,
# 2018-11-18), so it is the one that decides how early a pooled dataset can
# start -- probe it first and alone.
DEFAULT_TICKERS = ["TSLA"]
DEFAULT_YEARS = [2019, 2020, 2021, 2022]

PROBE_DELAY_SECONDS = 15.0  # ~4 requests/min against a 5/min limit
PROBE_LIMIT = 1000          # Polygon's max page size
MAX_REQUESTS = 8            # hard guard; split the run rather than raising this

# Phase 1's own numbers under the strict relevance rule, for comparison.
PHASE1_MEAN_RELEVANT_PER_DAY = 8.7


def fetch_window(ticker, start, end):
    """One live request: the OLDEST page of [start, end]'s articles for `ticker`.

    Ascending order matters for saturation handling -- if the window holds
    more than PROBE_LIMIT articles we get the earliest ones and know coverage
    is complete up to the last returned timestamp, rather than a
    newest-first sample with an unknown hole in front of it.
    """
    window_start, window_end = build_polygon_window_bounds(start, end)
    params = {
        "ticker": ticker,
        "published_utc.gte": window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "published_utc.lte": window_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sort": "published_utc",
        "order": "asc",
        "limit": PROBE_LIMIT,
        "apiKey": config.POLYGON_KEY,
    }
    try:
        r = requests.get(POLYGON_NEWS_URL, params=params, timeout=30)
    except requests.RequestException as exc:
        return None, f"request failed: {exc}", None

    if r.status_code != 200:
        return None, f"HTTP {r.status_code}: {r.text[:200]}", None

    payload = r.json()
    # Reuse production parsing so `tickers` is captured exactly as a real
    # fetch would capture it -- filter_relevant_articles depends on it.
    articles = PolygonNewsClient._parse_articles(payload.get("results", []))
    saturated = bool(payload.get("next_url")) or len(articles) >= PROBE_LIMIT
    return articles, None, saturated


def measure(ticker, start, end, articles, saturated):
    """Non-empty-window fraction over the trading days this fetch can speak for.

    Two boundary exclusions, both to avoid reporting a fake gap:
      - a day whose lookback window starts before the fetch window is dropped
        (we did not fetch the days before `start`, so its window is only
        partially observed -- this is why the first days of any probe window
        are never scored);
      - if the fetch saturated at PROBE_LIMIT, days whose window extends past
        the last article we received are dropped (coverage beyond that point
        is unknown, not absent).
    """
    lookback = config.LOOKBACK_DAYS
    fetch_start, _ = build_polygon_window_bounds(start, end)

    relevant = filter_relevant_articles(dedupe_articles(articles), ticker)
    times = sorted(a["time"] for a in relevant if a.get("time"))
    last_observed = max((a["time"] for a in articles if a.get("time")), default=None)

    trading_days = get_trading_days(ticker, start, end)
    evaluated, non_empty, per_day = 0, 0, []
    for day in trading_days:
        window_start = resolve_news_window(day, lookback_days=lookback)
        _, window_end = build_polygon_window_bounds(day, day)
        if window_start < fetch_start:
            continue
        if saturated and last_observed is not None and window_end > last_observed:
            continue
        evaluated += 1
        count = sum(1 for t in times if window_start <= t <= window_end)
        per_day.append(count)
        if count:
            non_empty += 1

    return {
        "raw": len(articles),
        "relevant": len(relevant),
        "saturated": saturated,
        "trading_days_in_window": len(trading_days),
        "evaluated_days": evaluated,
        "non_empty_days": non_empty,
        "non_empty_fraction": (non_empty / evaluated) if evaluated else None,
        "mean_per_day": (sum(per_day) / len(per_day)) if per_day else None,
        "first_article": times[0] if times else None,
        "last_article": times[-1] if times else None,
    }


def report(ticker, label, m):
    frac = m["non_empty_fraction"]
    frac_text = "n/a" if frac is None else f"{frac * 100:.1f}%"
    mean_text = "n/a" if m["mean_per_day"] is None else f"{m['mean_per_day']:.1f}"

    print(f"  {ticker} {label}: {m['raw']} raw -> {m['relevant']} relevant "
          f"(dedup + strict relevance)" + ("  [SATURATED]" if m["saturated"] else ""))
    print(f"    non-empty {config.LOOKBACK_DAYS}-day windows: {frac_text} "
          f"({m['non_empty_days']}/{m['evaluated_days']} trading days evaluated"
          f", {m['trading_days_in_window']} in window)")
    print(f"    mean relevant articles per window: {mean_text} "
          f"(phase 1's usable era: ~{PHASE1_MEAN_RELEVANT_PER_DAY})")
    if m["first_article"]:
        print(f"    relevant articles span: {m['first_article'].date()} .. "
              f"{m['last_article'].date()}")
    if m["saturated"]:
        print("    NOTE: hit the page limit, so this reflects only the earliest "
              "part of the probe\n          window; density here is a floor, "
              "not a ceiling.")


def main(tickers, windows):
    """`windows` is a list of (label, start, end) triples -- one request each."""
    planned = len(tickers) * len(windows)
    if planned > MAX_REQUESTS:
        print(f"Refusing to run: {planned} requests planned, MAX_REQUESTS is "
              f"{MAX_REQUESTS}.")
        print("Split this into smaller runs -- do not lower PROBE_DELAY_SECONDS.")
        return 1

    print(f"Density probe: {planned} request(s), {PROBE_DELAY_SECONDS:.0f}s apart "
          f"(~{60 / PROBE_DELAY_SECONDS:.0f}/min vs. a 5/min limit).")
    print(f"Tickers: {', '.join(tickers)}   Windows: "
          f"{', '.join(label for label, _, _ in windows)}\n")

    rows = []
    sent = 0
    for ticker in tickers:
        for label, start, end in windows:
            if sent:
                time_module.sleep(PROBE_DELAY_SECONDS)
            articles, error, saturated = fetch_window(ticker, start, end)
            sent += 1
            if error:
                print(f"  {ticker} {label}: ERROR {error}")
                continue
            m = measure(ticker, start, end, articles, saturated)
            report(ticker, label, m)
            rows.append((ticker, label, m))

    print("\n" + "=" * 68)
    print(f"SUMMARY  ({sent} Polygon request(s) made)")
    print("=" * 68)
    if not rows:
        print("No usable results.")
        return 1

    width = max(len(label) for _, label, _ in rows) + 1
    print(f"{'ticker':7s} {'window':{width}s} {'non-empty':>10s} {'mean/window':>12s}")
    for ticker, label, m in rows:
        frac = "n/a" if m["non_empty_fraction"] is None else f"{m['non_empty_fraction'] * 100:.1f}%"
        mean = "n/a" if m["mean_per_day"] is None else f"{m['mean_per_day']:.1f}"
        print(f"{ticker:7s} {label:{width}s} {frac:>10s} {mean:>12s}"
              + ("  [saturated]" if m["saturated"] else ""))

    print("\nThe earliest window where non-empty approaches 100% and mean/window "
          "is in phase\n1's ~8.7 range is the earliest a 2b train block can "
          "honestly start. A window well\nbelow that is not usable just because "
          "the API returns something for it.")
    print("\nPrefer MONTHLY windows for boundary decisions. Coverage ramps "
          "steeply inside a\nsingle year in this era (META 2022: 1 relevant "
          "article in January, ~350 raw/month\nby July), so a year-level "
          "fraction averages an unusable start against a usable end\nand names "
          "neither. A year-level cell is a screening tool, not a boundary.")
    print("\nThis script decides nothing and writes nothing to pipeline.db.")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--tickers", default=",".join(DEFAULT_TICKERS),
                        help="comma-separated tickers, or ALL for the Big Seven")
    parser.add_argument("--years", default=None,
                        help="comma-separated years (default: "
                             f"{','.join(str(y) for y in DEFAULT_YEARS)})")
    parser.add_argument("--windows", default=None,
                        help="comma-separated START:END date pairs, e.g. "
                             "2022-07-01:2022-07-31 -- overrides --years")
    args = parser.parse_args()

    tickers = TICKERS if args.tickers.strip().upper() == "ALL" else [
        t.strip().upper() for t in args.tickers.split(",") if t.strip()
    ]

    if args.windows:
        windows = []
        for pair in args.windows.split(","):
            start, _, end = pair.strip().partition(":")
            if not start or not end:
                parser.error(f"malformed window {pair!r}; expected START:END")
            windows.append((f"{start}..{end}", start, end))
        return tickers, windows

    years = [int(y.strip()) for y in args.years.split(",")] if args.years else DEFAULT_YEARS
    return tickers, [(str(y), f"{y}-01-01", f"{y}-12-31") for y in years]


if __name__ == "__main__":
    sys.exit(main(*parse_args()))
