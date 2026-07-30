import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from pipeline.article_cache import ArticleCache
from pipeline.news_client import PolygonNewsClient


class ArticleCacheTests(unittest.TestCase):
    def test_article_cache_treats_uncovered_window_as_unfetched_even_with_other_data_cached(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            article_cache = ArticleCache(cache_path)
            article_cache.store("AAPL", [
                {"id": "old", "time": datetime(2024, 4, 1, tzinfo=timezone.utc), "title": "t", "description": "d"},
            ])
            article_cache.record_fetch("AAPL", "2024-04-01", "2024-04-01")

            # A completely different period was never fetched -- even though
            # AAPL has *some* cached data, this window must be reported as
            # unverified, not "verified empty" (the original bug: a coarse
            # has_any(ticker) check would have returned [] here and silently
            # never asked Polygon about it).
            self.assertIsNone(article_cache.get_window("AAPL", "2023-01-15", "2023-01-15"))

            with patch("pipeline.news_client.requests.get") as requests_get:
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("AAPL", "2023-01-15", "2023-01-15", run_mode="multi")

            self.assertEqual(articles, [])
            self.assertEqual(requests_get.call_count, 0)

    def test_article_cache_merges_adjacent_fetch_windows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            article_cache = ArticleCache(cache_path)
            # Chunk boundaries must share a calendar date (month-start to
            # next-month-start) to actually touch: build_polygon_window_bounds
            # anchors a window's start at midnight and its end at market
            # close, so "2023-01-01".."2023-01-31" ends 8 hours before
            # "2023-02-01".."2023-02-28" begins -- a real gap, not adjacency.
            article_cache.record_fetch("AAPL", "2023-01-01", "2023-02-01")
            article_cache.record_fetch("AAPL", "2023-02-01", "2023-03-01")

            # A window straddling the boundary between two separately fetched,
            # adjacent months should be covered by their merged union -- this
            # is exactly the case a per-decision-date lookback hits when
            # articles were primed in monthly chunks.
            self.assertIsNotNone(article_cache.get_window("AAPL", "2023-01-25", "2023-02-05"))

    def test_stores_and_round_trips_the_tickers_tag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            article_cache = ArticleCache(cache_path)
            article_cache.store("AAPL", [
                {"id": "a1", "time": None, "title": "t", "description": "d", "tickers": ["AAPL", "MSFT"]},
            ])
            article_cache.record_fetch("AAPL", "2023-01-01", "2023-01-01")

            articles = article_cache.get_window("AAPL", "2023-01-01", "2023-01-01")

            self.assertEqual(articles[0]["tickers"], ["AAPL", "MSFT"])

    def test_missing_tickers_round_trips_as_none_not_empty_list(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            article_cache = ArticleCache(cache_path)
            # No "tickers" key at all -- simulates an article stored before
            # this field was captured.
            article_cache.store("AAPL", [{"id": "a1", "time": None, "title": "t", "description": "d"}])
            article_cache.record_fetch("AAPL", "2023-01-01", "2023-01-01")

            articles = article_cache.get_window("AAPL", "2023-01-01", "2023-01-01")

            self.assertIsNone(articles[0]["tickers"])


if __name__ == "__main__":
    unittest.main()
