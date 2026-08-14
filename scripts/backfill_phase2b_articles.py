"""
Backfill Polygon articles for phase 2b's locked range: all seven Big-Seven
tickers, 2022-07-01 to today, month by month, into pipeline.db.

WHY 2022-07-01. Decided from scripts/verify_news_density.py's monthly probes:
META has zero articles Feb-May 2022, its coverage begins 2022-06-10, and
July 2022 is the first month where all seven tickers reach phase-1-comparable
density (100% non-empty 2-day windows). Starting earlier would give a pooled
dataset months of structurally-absent sentiment features for one ticker while
the other six look fine.

WHY A DRIVER INSTEAD OF MORE PROBING. The remaining coverage question (are
there other per-ticker holes like META's inside the range?) needs one request
per ticker-month either way. Probing throws the response away; this stores it,
so the coverage map falls out of the fetch for free -- run
scripts/report_article_coverage.py afterwards, which reads pipeline.db and
makes no API calls at all. These are also the same articles phase 2b step 4
needs to build the combined dataset.

RATE LIMIT. Polygon's tier here allows 5 requests/minute, and one chunk is
not necessarily one request: PolygonNewsClient paginates internally when a
month holds more than its page limit, and each page is a separate request.
So pacing is computed from the number of pages actually fetched (inferred
from the article count), not from chunks -- a 2-page month waits twice as
long as a 1-page month. SECONDS_PER_REQUEST is the knob; do not lower it.
A 429 is caught and retried after a longer backoff rather than treated as a
fatal error, since this run is long and unattended.

RESUMABILITY. Every chunk is checked against ArticleCache's coverage ledger
first and skipped if already recorded -- phase 1 already fetched
2023-01-01..2024-12-31 for all seven tickers, so a large part of this range
should cost nothing. Interrupting and re-running is safe and cheap: it
re-checks the ledger and picks up where it stopped. A failed chunk records no
coverage (PolygonNewsClient only calls record_fetch after a successful
fetch), so a failure means "retry later", never a silent hole.

MONTH BOUNDARIES ARE SHARED between consecutive chunks (July's chunk ends
2022-08-01, August's begins 2022-08-01), per scripts/fetch_articles.py's
docstring: build_polygon_window_bounds anchors a start at midnight and an end
at market close, so non-shared boundaries would leave an 8-hour gap in the
ledger and prevent chunks from merging into one covered span.

Run a dry run first -- it makes no API calls and reports exactly how many
requests the real run needs:
    python -m scripts.backfill_phase2b_articles --dry-run

Then the real thing (long; safe to background and re-run if interrupted):
    python -m scripts.backfill_phase2b_articles
"""

import argparse
import math
import sys
import time as time_module
from datetime import date, timedelta

import requests

import config
from pipeline.news_client import PolygonNewsClient

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]

# Locked this session from the density probes -- see WHY 2022-07-01 above.
RANGE_START = "2022-07-01"

SECONDS_PER_REQUEST = 15.0  # ~4 requests/min against a 5/min limit
RATE_LIMIT_BACKOFF_SECONDS = 90.0
MAX_ATTEMPTS = 3


def month_chunks(start_date, end_date, months_per_chunk=1):
    """[(start, end), ...] month-aligned, with shared boundary dates.

    The final chunk ends at `end_date` rather than a month boundary, so a
    partial current month is still fetched.

    months_per_chunk stays 1 for fetching (one request per ticker-month keeps
    each request comfortably under the page limit). Wider chunks exist for
    scripts/report_article_coverage.py, which reads locally and needs windows
    long enough that a swing-scale lookback doesn't consume most of them.
    """
    chunks = []
    cursor = start_date.replace(day=1)
    while cursor < end_date:
        chunk_end = cursor
        for _ in range(max(1, months_per_chunk)):
            chunk_end = (chunk_end.replace(day=28) + timedelta(days=4)).replace(day=1)
        capped_end = min(chunk_end, end_date)
        chunks.append((max(cursor, start_date).isoformat(), capped_end.isoformat()))
        cursor = chunk_end
    return chunks


def already_covered(client, ticker, start, end):
    return client.cache.get_window(ticker, start, end) is not None


def fetch_chunk(client, ticker, start, end):
    """Fetch one chunk live, retrying on rate-limit responses.

    Returns (articles, pages_estimate, error). `pages_estimate` drives pacing:
    PolygonNewsClient doesn't report how many pages it walked, but a full page
    means at least one more request followed it.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            articles = client.fetch(ticker, start, end, run_mode="single")
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 429 and attempt < MAX_ATTEMPTS:
                print(f"    rate-limited (429), backing off "
                      f"{RATE_LIMIT_BACKOFF_SECONDS:.0f}s "
                      f"(attempt {attempt}/{MAX_ATTEMPTS})", flush=True)
                time_module.sleep(RATE_LIMIT_BACKOFF_SECONDS)
                continue
            return None, 1, f"HTTP {status}: {exc}"
        except requests.RequestException as exc:
            if attempt < MAX_ATTEMPTS:
                print(f"    request error, retrying in "
                      f"{RATE_LIMIT_BACKOFF_SECONDS:.0f}s: {exc}", flush=True)
                time_module.sleep(RATE_LIMIT_BACKOFF_SECONDS)
                continue
            return None, 1, f"request failed: {exc}"

        pages = max(1, math.ceil(len(articles) / client.limit))
        return articles, pages, None

    return None, 1, "exhausted retries"


def main(tickers, start, end, dry_run):
    chunks = month_chunks(start, end)
    plan = [(t, s, e) for t in tickers for s, e in chunks]

    client = PolygonNewsClient(config.POLYGON_KEY)
    todo, skipped = [], 0
    for ticker, chunk_start, chunk_end in plan:
        if already_covered(client, ticker, chunk_start, chunk_end):
            skipped += 1
        else:
            todo.append((ticker, chunk_start, chunk_end))

    print(f"Range: {start} .. {end}  ({len(chunks)} months x {len(tickers)} "
          f"tickers = {len(plan)} chunks)")
    print(f"Already in the coverage ledger: {skipped}  |  To fetch: {len(todo)}")
    minutes = len(todo) * SECONDS_PER_REQUEST / 60
    print(f"Estimated time at {SECONDS_PER_REQUEST:.0f}s/request: ~{minutes:.0f} "
          f"minutes (longer if dense months paginate)\n")

    if dry_run:
        by_ticker = {}
        for ticker, chunk_start, _ in todo:
            by_ticker.setdefault(ticker, []).append(chunk_start[:7])
        for ticker in tickers:
            months = by_ticker.get(ticker, [])
            print(f"  {ticker:6s} {len(months):3d} month(s) to fetch"
                  + (f": {months[0]} .. {months[-1]}" if months else ""))
        print("\nDry run -- no API calls made, nothing written.")
        return 0

    requests_made, failures, stored = 0, [], 0
    for index, (ticker, chunk_start, chunk_end) in enumerate(todo, start=1):
        began = time_module.monotonic()
        print(f"[{index}/{len(todo)}] {ticker} {chunk_start}..{chunk_end}", flush=True)

        articles, pages, error = fetch_chunk(client, ticker, chunk_start, chunk_end)
        requests_made += pages
        if error:
            print(f"    FAILED: {error} (no coverage recorded; safe to re-run)",
                  flush=True)
            failures.append((ticker, chunk_start, error))
        else:
            stored += len(articles)
            print(f"    {len(articles)} articles"
                  + (f" ({pages} pages)" if pages > 1 else ""), flush=True)

        if index < len(todo):
            elapsed = time_module.monotonic() - began
            time_module.sleep(max(0.0, pages * SECONDS_PER_REQUEST - elapsed))

    print("\n" + "=" * 68)
    print(f"Done. {requests_made} request(s) made, {stored} article rows stored "
          f"(upserted by Polygon id).")
    if failures:
        print(f"{len(failures)} chunk(s) failed and recorded no coverage -- "
              f"re-run to retry just these:")
        for ticker, chunk_start, error in failures:
            print(f"  {ticker} {chunk_start}: {error}")
    print("\nNext: python -m scripts.report_article_coverage  (no API calls)")
    return 1 if failures else 0


def parse_args():
    parser = argparse.ArgumentParser(description="Backfill phase 2b articles.")
    parser.add_argument("--tickers", default="ALL",
                        help="comma-separated tickers, or ALL for the Big Seven")
    parser.add_argument("--start", default=RANGE_START,
                        help=f"range start (default {RANGE_START}, phase 2b's locked start)")
    parser.add_argument("--end", default=date.today().isoformat(),
                        help="range end (default: today)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the plan and ledger skips; make no API calls")
    args = parser.parse_args()

    tickers = TICKERS if args.tickers.strip().upper() == "ALL" else [
        t.strip().upper() for t in args.tickers.split(",") if t.strip()
    ]
    return (tickers, date.fromisoformat(args.start), date.fromisoformat(args.end),
            args.dry_run)


if __name__ == "__main__":
    sys.exit(main(*parse_args()))
