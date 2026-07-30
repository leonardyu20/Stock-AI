"""
Stage A: fetch article metadata for a ticker/window, live or from cache.
"""

import time as time_module
from datetime import datetime

import requests

import config
from .article_cache import ArticleCache
from .time_windows import build_polygon_window_bounds

POLYGON_NEWS_URL = "https://api.polygon.io/v2/reference/news"


class PolygonNewsClient:
    """Fetches article metadata for a ticker/window, live or from an ArticleCache.

    Single responsibility: hand back articles for a ticker+window -- no
    scoring, no aggregation.
    """

    # Safety net for _fetch_live's pagination loop -- not expected to trigger
    # under normal use (see MAX_PAGE_DELAY_SECONDS docstring below), but caps
    # a pathological next_url loop instead of spinning forever.
    MAX_PAGES = 10
    # Small pause between pages of the SAME window. Polygon's per-minute rate
    # limit is the caller's own responsibility across separate fetch() calls
    # (this project fetches article windows manually, not via an automated
    # loop) -- but a single fetch() call that happens to paginate internally
    # still shouldn't burst multiple requests instantly.
    PAGE_DELAY_SECONDS = 1.0

    def __init__(self, api_key, cache_path=config.ARTICLE_CACHE_PATH, limit=1000):
        self.api_key = api_key
        self.limit = limit
        self.cache = ArticleCache(cache_path)

    def fetch(self, ticker, start, end, run_mode=None):
        """Returns a list of dicts: id, time (datetime), title, description."""
        resolved_run_mode = run_mode or config.RUN_MODE

        if config.SKIP_CACHING_FOR_TESTING:
            print(f"  Testing mode: skipping article cache lookup and write for {ticker} {start}..{end}")
        elif resolved_run_mode == "multi":
            cached_articles = self.cache.get_window(ticker, start, end)
            if cached_articles is not None:
                print(f"  Using cached articles for {ticker} {start}..{end}")
                return cached_articles

            # This window has never been verified fetched. Given Polygon's
            # per-minute rate limit, automated multi-mode sweeps must never
            # trigger their own live calls -- fetch this range manually first
            # (PolygonNewsClient.fetch(..., run_mode="single")) and re-run.
            print(f"  No cached article data for {ticker} {start}..{end}; skipping live Polygon API call in multi mode")
            return []

        articles = self._fetch_live(ticker, start, end)

        if not config.SKIP_CACHING_FOR_TESTING:
            self.cache.store(ticker, articles)
            self.cache.record_fetch(ticker, start, end)
        return articles

    def _fetch_live(self, ticker, start, end):
        start_dt, end_dt = build_polygon_window_bounds(start, end)
        params = {
            "ticker": ticker,
            "published_utc.gte": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "published_utc.lte": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": self.limit,
            "apiKey": self.api_key,
        }

        articles = []
        url = POLYGON_NEWS_URL
        for page in range(self.MAX_PAGES):
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            payload = r.json()
            articles.extend(self._parse_articles(payload.get("results", [])))

            next_url = payload.get("next_url")
            if not next_url:
                break

            # Polygon's next_url is a fully-formed cursor URL that omits the
            # API key for security -- it must be reattached, and no other
            # params are needed (the cursor already encodes the query).
            url = next_url
            params = {"apiKey": self.api_key}
            time_module.sleep(self.PAGE_DELAY_SECONDS)

        return articles

    @staticmethod
    def _parse_articles(results):
        articles = []
        for item in results:
            t = None
            if item.get("published_utc"):
                t = datetime.fromisoformat(item["published_utc"].replace("Z", "+00:00"))
            articles.append({
                "id": item.get("id"),          # Polygon's stable article ID -- our cache key
                "time": t,
                "title": item.get("title", "") or "",
                "description": item.get("description", "") or "",
                "tickers": item.get("tickers", []),  # every ticker Polygon tags this article with
            })
        return articles
