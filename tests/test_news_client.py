import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import config
from pipeline.article_cache import ArticleCache
from pipeline.news_client import PolygonNewsClient


class PolygonNewsClientTests(unittest.TestCase):
    def test_fetch_polygon_articles_uses_cache_when_present(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            cached_articles = [{"id": "cached-1", "time": None, "title": "cached", "description": "body"}]
            article_cache = ArticleCache(cache_path)
            article_cache.store("NVDA", cached_articles)
            article_cache.record_fetch("NVDA", "2026-06-03", "2026-06-03")

            with patch("pipeline.news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles, [{**cached_articles[0], "tickers": None}])

    def test_fetch_polygon_articles_reuses_articles_by_timestamp_without_window_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            cached_article = {
                "id": "cached-2",
                "time": datetime(2026, 6, 3, 4, 0, tzinfo=timezone.utc),
                "title": "cached",
                "description": "body",
            }
            article_cache = ArticleCache(cache_path)
            article_cache.store("NVDA", [cached_article])
            article_cache.record_fetch("NVDA", "2026-06-03", "2026-06-03")

            with patch("pipeline.news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles[0]["id"], "cached-2")
            self.assertEqual(articles[0]["time"], datetime(2026, 6, 3, 4, 0, tzinfo=timezone.utc))

    def test_fetch_polygon_articles_filters_cached_articles_to_the_requested_window(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            cached_articles = [
                {"id": "in-range", "time": datetime(2026, 6, 3, 4, 0, tzinfo=timezone.utc), "title": "in", "description": "body"},
                {"id": "out-of-range", "time": datetime(2026, 6, 4, 4, 0, tzinfo=timezone.utc), "title": "out", "description": "body"},
            ]
            article_cache = ArticleCache(cache_path)
            article_cache.store("NVDA", cached_articles)
            article_cache.record_fetch("NVDA", "2026-06-03", "2026-06-03")

            with patch("pipeline.news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual([article["id"] for article in articles], ["in-range"])

    def test_fetch_polygon_articles_forces_live_api_call_in_single_mode_when_cache_exists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            ArticleCache(cache_path).store("NVDA", [
                {"id": "cached", "time": datetime(2026, 6, 3, 4, 0, tzinfo=timezone.utc), "title": "cached", "description": "body"},
            ])

            with patch("pipeline.news_client.requests.get") as requests_get:
                requests_get.return_value.raise_for_status.return_value = None
                requests_get.return_value.json.return_value = {"results": [{"id": "fresh", "published_utc": "2026-06-03T04:00:00Z", "title": "fresh", "description": "body"}]}

                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="single")

            self.assertEqual([article["id"] for article in articles], ["fresh"])
            self.assertEqual(requests_get.call_count, 1)

    def test_fetch_polygon_articles_skips_cache_when_testing_mode_is_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            ArticleCache(cache_path).store("NVDA", [
                {"id": "cached", "time": datetime(2026, 6, 3, 4, 0, tzinfo=timezone.utc), "title": "", "description": ""},
            ])

            with patch("pipeline.news_client.requests.get") as requests_get:
                requests_get.return_value.raise_for_status.return_value = None
                requests_get.return_value.json.return_value = {"results": [{"id": "fresh", "published_utc": "2026-06-03T04:00:00Z", "title": "fresh", "description": "body"}]}

                original_flag = config.SKIP_CACHING_FOR_TESTING
                config.SKIP_CACHING_FOR_TESTING = True
                try:
                    client = PolygonNewsClient("fake-key", cache_path=cache_path)
                    articles = client.fetch("NVDA", "2026-06-03", "2026-06-03")
                finally:
                    config.SKIP_CACHING_FOR_TESTING = original_flag

            self.assertEqual([article["id"] for article in articles], ["fresh"])
            self.assertEqual(requests_get.call_count, 1)

    def test_fetch_live_captures_the_tickers_tag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")

            with patch("pipeline.news_client.requests.get") as requests_get:
                requests_get.return_value.raise_for_status.return_value = None
                requests_get.return_value.json.return_value = {
                    "results": [{
                        "id": "fresh",
                        "published_utc": "2026-06-03T04:00:00Z",
                        "title": "fresh",
                        "description": "body",
                        "tickers": ["NVDA", "MSFT"],
                    }],
                }

                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="single")

            self.assertEqual(articles[0]["tickers"], ["NVDA", "MSFT"])

    def test_fetch_polygon_articles_skips_live_api_calls_in_multi_mode_when_cache_is_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")

            with patch("pipeline.news_client.requests.get") as requests_get:
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles, [])
            self.assertEqual(requests_get.call_count, 0)

    def test_fetch_live_follows_pagination_and_reattaches_api_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")

            first_response = MagicMock()
            first_response.raise_for_status.return_value = None
            first_response.json.return_value = {
                "results": [{"id": "page-1-article", "published_utc": "2026-06-03T04:00:00Z", "title": "a", "description": "b"}],
                "next_url": "https://api.polygon.io/v2/reference/news?cursor=abc",
            }
            second_response = MagicMock()
            second_response.raise_for_status.return_value = None
            second_response.json.return_value = {
                "results": [{"id": "page-2-article", "published_utc": "2026-06-04T04:00:00Z", "title": "c", "description": "d"}],
            }

            with patch("pipeline.news_client.requests.get", side_effect=[first_response, second_response]) as requests_get, \
                    patch("pipeline.news_client.time_module.sleep"):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-04", run_mode="single")

            self.assertEqual([a["id"] for a in articles], ["page-1-article", "page-2-article"])
            self.assertEqual(requests_get.call_count, 2)

            first_call = requests_get.call_args_list[0]
            second_call = requests_get.call_args_list[1]
            self.assertIn("published_utc.gte", first_call.kwargs["params"])
            self.assertEqual(second_call.args[0], "https://api.polygon.io/v2/reference/news?cursor=abc")
            self.assertEqual(second_call.kwargs["params"], {"apiKey": "fake-key"})


if __name__ == "__main__":
    unittest.main()
