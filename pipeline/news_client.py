"""
Stage A: fetch article metadata for a ticker/window, live or from cache.
"""

from datetime import datetime

import requests

import config
from .caches import ArticleCache
from .time_windows import build_polygon_window_bounds


class PolygonNewsClient:
    """Fetches article metadata for a ticker/window, live or from an ArticleCache.

    Single responsibility: hand back articles for a ticker+window -- no
    scoring, no aggregation.
    """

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

            if not self.cache.has_any(ticker):
                print(f"  No cached article data for {ticker} {start}..{end}; skipping live Polygon API call in multi mode")
                return []

        articles = self._fetch_live(ticker, start, end)

        if not config.SKIP_CACHING_FOR_TESTING:
            self.cache.store(ticker, articles)
        return articles

    def _fetch_live(self, ticker, start, end):
        start_dt, end_dt = build_polygon_window_bounds(start, end)
        r = requests.get(
            "https://api.polygon.io/v2/reference/news",
            params={
                "ticker": ticker,
                "published_utc.gte": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "published_utc.lte": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "limit": self.limit,
                "apiKey": self.api_key,
            }, timeout=30)
        r.raise_for_status()
        results = r.json().get("results", [])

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
            })
        return articles
