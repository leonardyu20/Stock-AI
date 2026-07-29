import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import config
import database
import main
import prices
from pipeline.baselines import BaselineEvaluator, MomentumBaseline, RandomBaseline
from pipeline.caches import ArticleCache
from pipeline.dataset import DatasetBuilder, TrainingExampleStore, resolve_split
from pipeline.dedup import dedupe_articles
from pipeline.evaluation import PredictionEvaluator
from main import resolve_decision_dates
from pipeline.news_client import PolygonNewsClient
from pipeline.orchestration import GridSearchRunner
from pipeline.sentiment_scorer import FinBertScorer
from pipeline.time_windows import build_polygon_window_bounds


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
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")
            cached_articles = [{"id": "cached-1", "time": None, "title": "cached", "description": "body"}]
            article_cache = ArticleCache(cache_path)
            article_cache.store("NVDA", cached_articles)
            article_cache.record_fetch("NVDA", "2026-06-03", "2026-06-03")

            with patch("pipeline.news_client.requests.get", side_effect=AssertionError("requests.get should not be called")):
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles, cached_articles)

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

    def test_fetch_polygon_articles_skips_live_api_calls_in_multi_mode_when_cache_is_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")

            with patch("pipeline.news_client.requests.get") as requests_get:
                client = PolygonNewsClient("fake-key", cache_path=cache_path)
                articles = client.fetch("NVDA", "2026-06-03", "2026-06-03", run_mode="multi")

            self.assertEqual(articles, [])
            self.assertEqual(requests_get.call_count, 0)

    def test_finbert_scores_are_reused_for_the_same_ticker_and_article(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")

            with patch("pipeline.sentiment_scorer.AutoTokenizer") as tokenizer_cls, patch("pipeline.sentiment_scorer.AutoModelForSequenceClassification") as model_cls:
                tokenizer_cls.from_pretrained.return_value = object()
                fake_config = type("Config", (), {"id2label": {0: "positive", 1: "negative", 2: "neutral"}})()
                model_cls.from_pretrained.return_value = type("Model", (), {"eval": lambda self: None, "config": fake_config})()

                article = {"id": "article-1", "title": "Great news", "description": "Everything looks positive"}

                scorer = FinBertScorer(cache_path=cache_path)
                with patch.object(FinBertScorer, "_score_text", return_value=0.42):
                    first_score = scorer.score_all([article])
                self.assertEqual(len(first_score), 1)

                with patch.object(FinBertScorer, "_score_text", side_effect=AssertionError("_score_text should not be called again")):
                    second_scorer = FinBertScorer(cache_path=cache_path)
                    second_score = second_scorer.score_all([article])

                self.assertEqual(second_score[0]["sentiment"], first_score[0]["sentiment"])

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
        with patch("pipeline.price_service.get_price_label") as price_label:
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
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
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

    def test_run_grid_search_evaluation_writes_walk_forward_folds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "grid_results.json")
            decision_dates = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            with patch("pipeline.orchestration.SentimentPipeline.run", return_value={"matched": True}) as mocked_run, \
                    patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
                results = GridSearchRunner("NVDA", decision_dates).run(
                    lookback_values=[2],
                    horizon_values=[3],
                    n_folds=2,
                    output_path=output_path,
                )

            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(mocked_run.call_count, len(decision_dates))
            self.assertEqual(len(results), 1)

            result = results[0]
            self.assertEqual(result["lookback_days"], 2)
            self.assertEqual(result["prediction_horizon_days"], 3)
            self.assertEqual(len(result["folds"]), 2)
            self.assertEqual(sum(fold["fold_size"] for fold in result["folds"]), len(decision_dates))
            # SentimentPipeline always "matches" and always-up always predicts
            # the mocked "up" label -- both score 100% in every fold, so this
            # (lookback, horizon) combo shows zero edge over the baseline.
            self.assertEqual(result["mean_delta_over_always_up"], 0.0)
            self.assertEqual(result["min_delta_over_always_up"], 0.0)

    def test_grid_search_folds_are_sequential_and_cover_all_dates(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 11)]  # 10 dates
        folds = GridSearchRunner("NVDA", dates)._make_folds(n_folds=3)

        self.assertEqual(sum(len(fold) for fold in folds), len(dates))
        self.assertEqual([date for fold in folds for date in fold], dates)  # order preserved, no shuffling
        self.assertLessEqual(len(folds), 3)

    def test_price_cache_warms_and_reuses_open_close_bars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "price_cache.db")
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

            conn = database.connect(cache_path)
            june_second = conn.execute(
                "SELECT open, close FROM price_bars WHERE ticker = ? AND date = ?", ("NVDA", "2026-06-02")
            ).fetchone()
            june_third = conn.execute(
                "SELECT open, close FROM price_bars WHERE ticker = ? AND date = ?", ("NVDA", "2026-06-03")
            ).fetchone()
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

    def test_resolve_split_matches_locked_date_blocks(self):
        self.assertEqual(resolve_split("2023-05-01"), "train")
        self.assertEqual(resolve_split("2024-01-01"), "validation")
        self.assertEqual(resolve_split("2024-10-01"), "test")
        self.assertIsNone(resolve_split("2022-01-01"))

    def test_dataset_builder_builds_labeled_example(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "t", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1)

        self.assertEqual(example["ticker"], "NVDA")
        self.assertEqual(example["decision_date"], "2026-06-03")
        self.assertEqual(example["lookback_days"], 3)
        self.assertEqual(example["horizon_days"], 1)
        self.assertEqual(example["model_id"], "fake-model")
        self.assertEqual(example["features"]["mean_sentiment"], 0.5)
        self.assertEqual(example["label"], "up")
        self.assertEqual(example["actual_return"], 0.01)

    def test_dataset_builder_returns_none_without_scored_articles(self):
        news_client = _FakeNewsClient([])
        scorer = _FakeScorer({})
        builder = DatasetBuilder(scorer, news_client)

        self.assertIsNone(builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1))

    def test_dataset_builder_returns_none_without_price_label(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "t", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", return_value=None):
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1)

        self.assertIsNone(example)

    def test_dataset_builder_build_many_skips_missing_examples(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "t", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", side_effect=[{"label": "up", "return": 0.01}, None]):
            builder = DatasetBuilder(scorer, news_client)
            examples = builder.build_many("NVDA", ["2026-06-03", "2026-06-04"], lookback_days=3, horizon_days=1)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["decision_date"], "2026-06-03")

    def test_training_example_store_round_trips_and_computes_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "dataset.db")
            store = TrainingExampleStore(db_path)
            example = {
                "ticker": "NVDA",
                "decision_date": "2023-05-01",
                "lookback_days": 3,
                "horizon_days": 1,
                "features": {"mean_sentiment": 0.2, "article_count": 4},
                "label": "up",
                "actual_return": 0.01,
            }
            store.save(example)

            loaded = store.load(ticker="NVDA")

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["split"], "train")
            self.assertEqual(loaded[0]["features"], {"mean_sentiment": 0.2, "article_count": 4})
            self.assertEqual(loaded[0]["label"], "up")

    def test_training_example_store_upserts_on_same_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "dataset.db")
            store = TrainingExampleStore(db_path)
            base_example = {
                "ticker": "NVDA",
                "decision_date": "2023-05-01",
                "lookback_days": 3,
                "horizon_days": 1,
                "features": {"mean_sentiment": 0.2, "article_count": 4},
                "label": "up",
                "actual_return": 0.01,
            }
            store.save(base_example)
            store.save({**base_example, "label": "down", "actual_return": -0.02})

            loaded = store.load(ticker="NVDA")

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["label"], "down")
            self.assertEqual(loaded[0]["actual_return"], -0.02)

    def test_training_example_store_keeps_different_models_separate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "dataset.db")
            store = TrainingExampleStore(db_path)
            base_example = {
                "ticker": "NVDA",
                "decision_date": "2023-05-01",
                "lookback_days": 3,
                "horizon_days": 1,
                "features": {"mean_sentiment": 0.2, "article_count": 4},
                "label": "up",
                "actual_return": 0.01,
            }
            # Same ticker/date/lookback/horizon, two different sentiment
            # models -- must not collide, since model_id is part of the key.
            store.save({**base_example, "model_id": "ProsusAI/finbert"})
            store.save({**base_example, "model_id": "models/finbert-finetuned-sentiment", "label": "down", "actual_return": -0.02})

            all_rows = store.load(ticker="NVDA")
            original_only = store.load(ticker="NVDA", model_id="ProsusAI/finbert")
            finetuned_only = store.load(ticker="NVDA", model_id="models/finbert-finetuned-sentiment")

            self.assertEqual(len(all_rows), 2)
            self.assertEqual(len(original_only), 1)
            self.assertEqual(original_only[0]["label"], "up")
            self.assertEqual(len(finetuned_only), 1)
            self.assertEqual(finetuned_only[0]["label"], "down")

    def test_training_examples_migration_backfills_model_id_from_old_schema(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "legacy.db")

            # Simulate a database created before model_id existed in
            # training_examples' primary key.
            legacy_conn = sqlite3.connect(db_path)
            legacy_conn.execute(
                """
                CREATE TABLE training_examples (
                    ticker TEXT NOT NULL,
                    decision_date TEXT NOT NULL,
                    lookback_days INTEGER NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    split TEXT,
                    features TEXT NOT NULL,
                    label TEXT NOT NULL,
                    actual_return REAL,
                    PRIMARY KEY (ticker, decision_date, lookback_days, horizon_days)
                )
                """
            )
            legacy_conn.execute(
                "INSERT INTO training_examples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("AAPL", "2023-05-01", 2, 1, "train", '{"mean_sentiment": 0.1}', "up", 0.01),
            )
            legacy_conn.commit()
            legacy_conn.close()

            conn = database.connect(db_path)
            rows = conn.execute("SELECT * FROM training_examples").fetchall()

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model_id"], "ProsusAI/finbert")
            self.assertEqual(rows[0]["ticker"], "AAPL")
            self.assertEqual(rows[0]["label"], "up")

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

    def test_dedupe_articles_collapses_same_day_same_title_copies(self):
        articles = [
            {"id": "wire-1", "time": datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "a"},
            {"id": "wire-2", "time": datetime(2026, 6, 3, 14, 0, tzinfo=timezone.utc), "title": "  apple reports earnings...  ", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["wire-1"])

    def test_dedupe_articles_keeps_same_title_on_different_dates(self):
        articles = [
            {"id": "day-1", "time": datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "a"},
            {"id": "day-2", "time": datetime(2026, 6, 4, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["day-1", "day-2"])

    def test_dedupe_articles_keeps_distinct_titles_on_the_same_day(self):
        articles = [
            {"id": "a1", "time": datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "a"},
            {"id": "a2", "time": datetime(2026, 6, 3, 11, 0, tzinfo=timezone.utc), "title": "Apple Announces New Product", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["a1", "a2"])

    def test_dedupe_articles_collapses_undated_same_title_copies(self):
        articles = [
            {"id": "no-time-1", "time": None, "title": "Apple Reports Earnings", "description": "a"},
            {"id": "no-time-2", "time": None, "title": "Apple Reports Earnings", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["no-time-1"])

    def test_dataset_builder_deduplicates_articles_before_aggregating(self):
        news_client = _FakeNewsClient([
            {"id": "wire-1", "time": None, "title": "Apple Reports Earnings", "description": "a"},
            {"id": "wire-2", "time": None, "title": "Apple Reports Earnings", "description": "b"},
        ])
        scorer = _FakeScorer({"wire-1": 0.5, "wire-2": -0.9})

        with patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1)

        self.assertEqual(example["features"]["article_count"], 1)
        self.assertEqual(example["features"]["mean_sentiment"], 0.5)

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


class _FakeNewsClient:
    def __init__(self, articles):
        self.articles = articles

    def fetch(self, ticker, start, end):
        return self.articles


class _FakeScorer:
    def __init__(self, scores_by_id, model_id="fake-model"):
        self.scores_by_id = scores_by_id
        self.model_id = model_id

    def score_all(self, articles):
        return [{**a, "sentiment": self.scores_by_id.get(a["id"])} for a in articles]


if __name__ == "__main__":
    unittest.main()
