import os
import tempfile
import unittest
from unittest.mock import patch

from pipeline.dataset import DatasetBuilder, TrainingExampleStore, resolve_split


class ResolveSplitTests(unittest.TestCase):
    def test_resolve_split_matches_locked_date_blocks(self):
        self.assertEqual(resolve_split("2023-05-01"), "train")
        self.assertEqual(resolve_split("2024-01-01"), "validation")
        self.assertEqual(resolve_split("2024-10-01"), "test")
        self.assertIsNone(resolve_split("2022-01-01"))


class DatasetBuilderTests(unittest.TestCase):
    def test_dataset_builder_builds_labeled_example(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "Nvidia earnings beat expectations", "description": "d"}])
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
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "Nvidia earnings beat expectations", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", return_value=None):
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1)

        self.assertIsNone(example)

    def test_dataset_builder_build_many_skips_missing_examples(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "Nvidia earnings beat expectations", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", side_effect=[{"label": "up", "return": 0.01}, None]):
            builder = DatasetBuilder(scorer, news_client)
            examples = builder.build_many("NVDA", ["2026-06-03", "2026-06-04"], lookback_days=3, horizon_days=1)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["decision_date"], "2026-06-03")

    def test_dataset_builder_builds_relative_return_labeled_example_when_benchmark_given(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "Nvidia earnings beat expectations", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", side_effect=AssertionError("should use the relative path")), \
                patch("pipeline.price_service.get_relative_price_label", return_value={"label": "down", "return": -0.008}) as fake_relative:
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1, benchmark="QQQ")

        self.assertEqual(fake_relative.call_args.args[:3], ("NVDA", "QQQ", "2026-06-03"))
        self.assertEqual(fake_relative.call_args.kwargs.get("horizon_days"), 1)
        self.assertEqual(example["benchmark"], "QQQ")
        self.assertEqual(example["label"], "down")
        self.assertEqual(example["actual_return"], -0.008)

    def test_dataset_builder_defaults_to_empty_string_benchmark(self):
        news_client = _FakeNewsClient([{"id": "a1", "time": None, "title": "Nvidia earnings beat expectations", "description": "d"}])
        scorer = _FakeScorer({"a1": 0.5})

        with patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1)

        self.assertEqual(example["benchmark"], "")

    def test_dataset_builder_deduplicates_articles_before_aggregating(self):
        news_client = _FakeNewsClient([
            {"id": "wire-1", "time": None, "title": "Nvidia Reports Earnings", "description": "a"},
            {"id": "wire-2", "time": None, "title": "Nvidia Reports Earnings", "description": "b"},
        ])
        scorer = _FakeScorer({"wire-1": 0.5, "wire-2": -0.9})

        with patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
            builder = DatasetBuilder(scorer, news_client)
            example = builder.build_example("NVDA", "2026-06-03", lookback_days=3, horizon_days=1)

        self.assertEqual(example["features"]["article_count"], 1)
        self.assertEqual(example["features"]["mean_sentiment"], 0.5)


class TrainingExampleStoreTests(unittest.TestCase):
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

    def test_training_example_store_keeps_benchmark_variants_separate(self):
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
            # Same ticker/date/lookback/horizon/model_id, but one is the raw
            # direction label and the other is relative to QQQ -- must not
            # collide, since benchmark is part of the key.
            store.save(base_example)
            store.save({**base_example, "benchmark": "QQQ", "label": "down", "actual_return": -0.03})

            direction_only = store.load(ticker="NVDA")
            relative_only = store.load(ticker="NVDA", benchmark="QQQ")

            self.assertEqual(len(direction_only), 1)
            self.assertEqual(direction_only[0]["label"], "up")
            self.assertEqual(direction_only[0]["benchmark"], "")
            self.assertEqual(len(relative_only), 1)
            self.assertEqual(relative_only[0]["label"], "down")
            self.assertEqual(relative_only[0]["benchmark"], "QQQ")

    def test_reconcile_removes_stale_rows_for_dates_that_stopped_succeeding(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "dataset.db")
            store = TrainingExampleStore(db_path)
            example = {
                "ticker": "NVDA",
                "decision_date": "2023-05-01",
                "lookback_days": 2,
                "horizon_days": 1,
                "model_id": "ProsusAI/finbert",
                "features": {"mean_sentiment": 0.2},
                "label": "up",
                "actual_return": 0.01,
            }
            # Two dates both had valid examples in a prior run.
            store.save(example)
            store.save({**example, "decision_date": "2023-05-02"})

            # This run attempted both dates again, but only one still
            # succeeds (e.g. the other's articles all got filtered out by a
            # stricter relevance filter added since the last run).
            store.reconcile(
                "NVDA", 2, 1, "ProsusAI/finbert",
                attempted_dates=["2023-05-01", "2023-05-02"],
                successful_dates=["2023-05-01"],
            )

            remaining = store.load(ticker="NVDA")
            self.assertEqual([row["decision_date"] for row in remaining], ["2023-05-01"])

    def test_reconcile_leaves_dates_outside_the_attempted_span_untouched(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "dataset.db")
            store = TrainingExampleStore(db_path)
            example = {
                "ticker": "NVDA",
                "decision_date": "2023-05-01",
                "lookback_days": 2,
                "horizon_days": 1,
                "model_id": "ProsusAI/finbert",
                "features": {"mean_sentiment": 0.2},
                "label": "up",
                "actual_return": 0.01,
            }
            store.save(example)

            # This date was never part of the attempted span (e.g. a
            # narrower rebuild that doesn't cover the full history) --
            # reconcile must not touch it.
            store.reconcile(
                "NVDA", 2, 1, "ProsusAI/finbert",
                attempted_dates=["2024-01-01", "2024-01-02"],
                successful_dates=[],
            )

            remaining = store.load(ticker="NVDA")
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["decision_date"], "2023-05-01")

    def test_reconcile_only_touches_the_given_benchmark(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "dataset.db")
            store = TrainingExampleStore(db_path)
            example = {
                "ticker": "NVDA",
                "decision_date": "2023-05-01",
                "lookback_days": 2,
                "horizon_days": 1,
                "model_id": "ProsusAI/finbert",
                "features": {"mean_sentiment": 0.2},
                "label": "up",
                "actual_return": 0.01,
            }
            # Same key otherwise, but one row is raw-direction and the other
            # is relative to QQQ.
            store.save(example)
            store.save({**example, "benchmark": "QQQ"})

            # Reconciling the raw-direction rows (benchmark="") for a rebuild
            # where this date stopped succeeding must not touch the QQQ row.
            store.reconcile(
                "NVDA", 2, 1, "ProsusAI/finbert",
                attempted_dates=["2023-05-01"],
                successful_dates=[],
                benchmark="",
            )

            self.assertEqual(store.load(ticker="NVDA"), [])
            self.assertEqual(len(store.load(ticker="NVDA", benchmark="QQQ")), 1)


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
