import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd
import config
import main
import prices
from baselines import BaselineEvaluator, MomentumBaseline, RandomBaseline
from evaluation import PredictionEvaluator
from main import resolve_decision_dates
from news_client import PolygonNewsClient
from orchestration import GridSearchRunner
from sentiment_scorer import FinBertScorer
from time_windows import build_polygon_window_bounds


class ComparePredictionToActualTests(unittest.TestCase):
    def test_window_end_is_capped_at_market_close(self):
        start_dt, end_dt = build_polygon_window_bounds("2026-03-09", "2026-03-09")
        self.assertEqual(start_dt, datetime(2026, 3, 9, 4, 0, tzinfo=timezone.utc))
        self.assertEqual(end_dt, datetime(2026, 3, 9, 20, 0, tzinfo=timezone.utc))

    def test_match_when_labels_are_the_same(self):
        result = PredictionEvaluator.compare("up", "up")
        self.assertTrue(result["matched"])
        self.assertEqual(result["status"], "matched")

    def test_miss_when_labels_differ(self):
        result = PredictionEvaluator.compare("up", "down")
        self.assertFalse(result["matched"])
        self.assertEqual(result["status"], "miss")

    def test_no_price_label_when_actual_is_unknown(self):
        result = PredictionEvaluator.compare("up", None)
        self.assertIsNone(result["matched"])
        self.assertEqual(result["status"], "no_price_label")

    def test_fetch_polygon_articles_uses_cache_when_present(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            cached_articles = [{"id": "cached-1", "time": None, "title": "cached", "description": "body"}]
            with open(cache_path, "w") as handle:
                json.dump({"NVDA:2026-06-03:2026-06-03": cached_articles}, handle)

            with patch("news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles, cached_articles)
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_fetch_polygon_articles_reuses_articles_by_timestamp_without_window_key(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            cached_article = {
                "id": "cached-2",
                "time": "2026-06-03T04:00:00+00:00",
                "title": "cached",
                "description": "body",
            }
            with open(cache_path, "w") as handle:
                json.dump({"version": 2, "articles": {"NVDA": {"by_id": {"cached-2": cached_article}}}}, handle)

            with patch("news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles[0]["id"], "cached-2")
            self.assertEqual(articles[0]["time"], datetime(2026, 6, 3, 4, 0, tzinfo=timezone.utc))
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_fetch_polygon_articles_filters_cached_articles_to_the_requested_window(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            cached_articles = [
                {"id": "in-range", "time": "2026-06-03T04:00:00+00:00", "title": "in", "description": "body"},
                {"id": "out-of-range", "time": "2026-06-04T04:00:00+00:00", "title": "out", "description": "body"},
            ]
            with open(cache_path, "w") as handle:
                json.dump({"version": 2, "articles": {"NVDA": {"by_id": {article["id"]: article for article in cached_articles}}}}, handle)

            with patch("news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual([article["id"] for article in articles], ["in-range"])
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_fetch_polygon_articles_forces_live_api_call_in_single_mode_when_cache_exists(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            with open(cache_path, "w") as handle:
                json.dump({"version": 2, "articles": {"NVDA": {"by_id": {"cached": {"id": "cached", "time": "2026-06-03T04:00:00+00:00", "title": "cached", "description": "body"}}}}}, handle)

            with patch("news_client.requests.get") as requests_get:
                requests_get.return_value.raise_for_status.return_value = None
                requests_get.return_value.json.return_value = {"results": [{"id": "fresh", "published_utc": "2026-06-03T04:00:00Z", "title": "fresh", "description": "body"}]}

                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="single")

            self.assertEqual([article["id"] for article in articles], ["fresh"])
            self.assertEqual(requests_get.call_count, 1)
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_fetch_polygon_articles_skips_cache_when_testing_mode_is_enabled(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            with open(cache_path, "w") as handle:
                json.dump({"version": 2, "articles": {"NVDA": {"by_id": {"cached": {"id": "cached", "time": "2026-06-03T04:00:00+00:00"}}}}}, handle)

            with patch("news_client.requests.get") as requests_get:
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
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_fetch_polygon_articles_skips_live_api_calls_in_multi_mode_when_cache_is_empty(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            with open(cache_path, "w") as handle:
                json.dump({"version": 2, "articles": {}}, handle)

            with patch("news_client.requests.get") as requests_get:
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles, [])
            self.assertEqual(requests_get.call_count, 0)
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_finbert_scores_are_reused_for_the_same_ticker_and_article(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            cache_path = handle.name

        try:
            with patch("sentiment_scorer.AutoTokenizer") as tokenizer_cls, patch("sentiment_scorer.AutoModelForSequenceClassification") as model_cls:
                tokenizer_cls.from_pretrained.return_value = object()
                model_cls.from_pretrained.return_value = type("Model", (), {"eval": lambda self: None})()

                article = {"id": "article-1", "title": "Great news", "description": "Everything looks positive"}

                scorer = FinBertScorer(cache_path=cache_path)
                with patch.object(FinBertScorer, "_score_text", return_value=0.42):
                    first_score = scorer.score_all([article], ticker="NVDA")
                self.assertEqual(len(first_score), 1)

                with patch.object(FinBertScorer, "_score_text", side_effect=AssertionError("_score_text should not be called again")):
                    second_scorer = FinBertScorer(cache_path=cache_path)
                    second_score = second_scorer.score_all([article], ticker="NVDA")

                self.assertEqual(second_score[0]["sentiment"], first_score[0]["sentiment"])
        finally:
            if os.path.exists(cache_path):
                os.remove(cache_path)

    def test_resolve_decision_dates_for_single_mode(self):
        self.assertEqual(resolve_decision_dates("single", decision_date="2026-06-03"), ["2026-06-03"])

    def test_resolve_decision_dates_for_multi_mode(self):
        self.assertEqual(
            resolve_decision_dates("multi", validation_dates=["2026-06-03", "2026-06-04"]),
            ["2026-06-03", "2026-06-04"],
        )

    def test_resolve_decision_dates_for_multi_mode_uses_trading_days(self):
        with patch("main.get_trading_days", return_value=["2026-06-03", "2026-06-05"]):
            resolved = resolve_decision_dates("multi")

        self.assertEqual(resolved, ["2026-06-03", "2026-06-05"])

    def test_validation_dates_config_is_removed(self):
        self.assertFalse(hasattr(main, "VALIDATION_DATES"))

    def test_evaluate_random_baseline_reports_success_rate(self):
        with patch("price_service.get_price_label") as price_label:
            price_label.side_effect = [
                {"label": "up", "return": 0.1},
                {"label": "down", "return": -0.1},
            ]

            baseline = RandomBaseline(rng=lambda choices: "up")
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_evaluate_price_momentum_baseline_reports_success_rate(self):
        with patch("price_service.get_price_momentum_signal") as momentum_signal, patch("price_service.get_price_label") as price_label:
            momentum_signal.side_effect = [
                {"label": "up", "return": 0.02},
                {"label": "down", "return": -0.01},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "down", "return": -0.01},
            ]

            summary = BaselineEvaluator().evaluate(MomentumBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_run_grid_search_evaluation_writes_human_readable_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "grid_results.json")
            with patch("orchestration.SentimentPipeline.run", return_value={"matched": True}) as mocked_run:
                summary = GridSearchRunner("NVDA", decision_dates=["2026-06-03"]).run(
                    lookback_values=[2],
                    horizon_values=[3],
                    output_path=output_path,
                    run_mode="single",
                )

            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["lookback_days"], 2)
            self.assertEqual(summary[0]["prediction_horizon_days"], 3)
            self.assertEqual(summary[0]["successes"], 1)
            self.assertEqual(summary[0]["total"], 1)
            self.assertEqual(summary[0]["success_rate"], 1.0)
            self.assertEqual(mocked_run.call_count, 1)

    def test_price_cache_warms_and_reuses_open_close_bars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "price_cache.json")
            dates = pd.bdate_range("2026-05-01", "2026-06-30")
            frame = pd.DataFrame(
                {
                    "Open": [100.0 + index for index in range(len(dates))],
                    "Close": [100.5 + index for index in range(len(dates))],
                },
                index=dates,
            )

            with patch("prices.yf.download", return_value=frame) as mocked_download:
                warmed = prices.warm_price_cache("NVDA", "2026-05-01", "2026-06-30", cache_path=cache_path)

            self.assertEqual(list(warmed.columns), ["Open", "Close"])
            self.assertEqual(mocked_download.call_count, 1)
            self.assertTrue(os.path.exists(cache_path))

            with open(cache_path, "r") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["version"], 1)
            self.assertIn("NVDA", payload["tickers"])
            self.assertIn("2026-06-02", payload["tickers"]["NVDA"]["windows"][0]["bars"])
            june_second = payload["tickers"]["NVDA"]["windows"][0]["bars"]["2026-06-02"]
            june_third = payload["tickers"]["NVDA"]["windows"][0]["bars"]["2026-06-03"]
            self.assertEqual(june_second["open"], 122.0)
            self.assertEqual(june_second["close"], 122.5)
            self.assertEqual(june_third["open"], 123.0)
            self.assertEqual(june_third["close"], 123.5)

            with patch("prices.yf.download", side_effect=AssertionError("yfinance should not be called again")):
                label = prices.get_price_label("NVDA", "2026-06-02", horizon_days=1, cache_path=cache_path)

            self.assertEqual(label["ref_close"], 122.5)
            self.assertEqual(label["future_close"], 123.5)
            self.assertEqual(label["ref_open"], 122.0)
            self.assertEqual(label["future_open"], 123.0)

    def test_price_label_uses_next_trading_day_for_non_trading_dates(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0],
                "Close": [100.5, 101.5, 102.5],
            },
            index=pd.Index([
                datetime(2026, 6, 5).date(),
                datetime(2026, 6, 8).date(),
                datetime(2026, 6, 9).date(),
            ]),
        )

        with patch("prices._download_daily", return_value=frame):
            label = prices.get_price_label("NVDA", "2026-06-07", horizon_days=1)
            momentum = prices.get_price_momentum_signal("NVDA", "2026-06-07", lookback_days=1)

        self.assertEqual(label["ref_date"], "2026-06-08")
        self.assertEqual(label["future_date"], "2026-06-09")
        self.assertEqual(momentum["reference_date"], "2026-06-08")
        self.assertEqual(momentum["prior_date"], "2026-06-05")


if __name__ == "__main__":
    unittest.main()
