"""
Manually fetch and cache one window of articles for a ticker, always hitting
Polygon live (run_mode="single" bypasses the cache-check entirely).

This is the intended way to prime pipeline.db before running main.py or
build_training_dataset.py in "multi" mode -- multi mode never live-fetches on
a cache miss, specifically so an automated sweep over many decision dates
can't blow through Polygon's per-minute rate limit (see pipeline/news_client.py).
Call this manually, one chunk at a time, pacing yourself across calls.

When chunking by month (or any other span), use a shared boundary date so
consecutive chunks actually merge in the coverage ledger instead of leaving an
8-hour gap -- build_polygon_window_bounds anchors a window's start at
midnight and its end at market close, so "2023-01-01".."2023-01-31" ends 8
hours before "2023-02-01".."2023-02-28" begins. Use:

    python -m scripts.fetch_articles AAPL 2023-01-01 2023-02-01
    python -m scripts.fetch_articles AAPL 2023-02-01 2023-03-01
    python -m scripts.fetch_articles AAPL 2023-03-01 2023-04-01
    ...

Usage:
    python -m scripts.fetch_articles TICKER START_DATE END_DATE
"""

import sys

import config
from pipeline.news_client import PolygonNewsClient


def main(ticker, start, end):
    client = PolygonNewsClient(config.POLYGON_KEY)
    print(f"Fetching {ticker} articles for {start}..{end} (single mode, live Polygon call)...")
    articles = client.fetch(ticker, start, end, run_mode="single")
    print(f"Fetched and cached {len(articles)} articles.")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python -m scripts.fetch_articles TICKER START_DATE END_DATE")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
