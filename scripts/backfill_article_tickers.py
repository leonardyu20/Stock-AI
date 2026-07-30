"""
One-off backfill: re-fetches every already-cached article for `ticker`,
month by month, live from Polygon, so ArticleCache.store's INSERT OR REPLACE
overwrites each existing row with the `tickers` tag now captured by
news_client.py's _parse_articles (every prior fetch predates that field --
see pipeline/relevance.py and project_summary.md's ticker-filtering session).

Chunked by calendar month with a shared boundary date per chunk (see
fetch_articles.py's docstring for why consecutive chunks must share a
boundary to merge in ArticleCache's coverage ledger), spanning one month
before the earliest locked date-block start (config.DATE_BLOCKS) through the
latest date-block end, so lookback windows near the very first decision date
stay covered too. Paced with a 15-second delay between chunks to stay well
under Polygon's per-minute rate limit.

Run:
    python -m scripts.backfill_article_tickers [ticker]

ticker defaults to config.STOCK.
"""

import sys
import time
from datetime import date, timedelta

import config
from pipeline.news_client import PolygonNewsClient

DELAY_SECONDS = 16


def _month_chunks(start, end):
    """Yields (chunk_start, chunk_end) ISO date strings, one per calendar
    month from `start`'s month through `end`'s month, each chunk starting
    where the previous one ended."""
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        chunk_start = date(year, month, 1)
        month, year = (month % 12) + 1, year + (month // 12)
        chunk_end = date(year, month, 1)
        yield chunk_start.isoformat(), chunk_end.isoformat()


def main(ticker=None):
    ticker = ticker or config.STOCK

    earliest = date.fromisoformat(min(start for start, _ in config.DATE_BLOCKS.values()))
    latest = date.fromisoformat(max(end for _, end in config.DATE_BLOCKS.values()))
    # One month before the earliest date-block start, so lookback windows for
    # the first few decision dates (which reach back a couple calendar days
    # before Jan 1) are covered too.
    month_before_earliest = date(earliest.year, earliest.month, 1) - timedelta(days=1)
    buffer_start = date(month_before_earliest.year, month_before_earliest.month, 1)

    chunks = list(_month_chunks(buffer_start, latest))
    print(
        f"Refetching {ticker} articles for {len(chunks)} months "
        f"({chunks[0][0]}..{chunks[-1][1]}), {DELAY_SECONDS}s delay between calls..."
    )

    client = PolygonNewsClient(config.POLYGON_KEY)
    for index, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        print(f"  [{index}/{len(chunks)}] {chunk_start}..{chunk_end}")
        articles = client.fetch(ticker, chunk_start, chunk_end, run_mode="single")
        print(f"    fetched {len(articles)} articles")
        if index < len(chunks):
            time.sleep(DELAY_SECONDS)

    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
