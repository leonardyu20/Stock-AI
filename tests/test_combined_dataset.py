"""
Tests for phase 2b's combination layer.

Uses fakes for the quant builder, news client and scorer rather than touching
pipeline.db or the network: what is being tested here is the MERGE -- split
resolution, sentiment-missing handling, feature stacking -- not the upstream
builders, which have their own tests and are reused unchanged.
"""

import unittest

import config
import pipeline.combined_dataset as swing_module
from pipeline.aggregation import recency_half_life_hours
from pipeline.combined_dataset import (
    COLLINEAR_SENTIMENT_KEYS,
    SENTIMENT_FEATURE_KEYS,
    CombinedDatasetBuilder,
    resolve_phase2b_split,
)


class FakeQuantBuilder:
    """Returns a fixed quant row, or None for dates in `unavailable`."""

    def __init__(self, unavailable=()):
        self.unavailable = set(unavailable)
        self.calls = []

    def build_example(self, ticker, decision_date, pool_tickers=None, horizon_days=1):
        self.calls.append((ticker, decision_date, tuple(pool_tickers or ()), horizon_days))
        if decision_date in self.unavailable:
            return None
        return {
            "ticker": ticker,
            "decision_date": decision_date,
            "split": "SHOULD_BE_OVERWRITTEN",
            "features": {"momentum_1d": 0.01, "rsi_14d": 55.0},
            "label_direction": "up",
            "return": 0.012,
        }


class FakeNewsClient:
    def __init__(self, articles_by_date=None, default=()):
        self.articles_by_date = articles_by_date or {}
        self.default = list(default)
        self.windows = []

    def fetch(self, ticker, start, end, run_mode=None):
        self.windows.append((ticker, start, end))
        return list(self.articles_by_date.get(end, self.default))


class FakeScorer:
    model_id = "fake-scorer"

    def score_all(self, articles):
        return [dict(a, sentiment=0.5, sentiment_probs={
            "score": 0.5, "positive_prob": 0.6,
            "negative_prob": 0.1, "neutral_prob": 0.3}) for a in articles]


def _article(article_id, ticker="AAPL"):
    # Titles must differ per article: dedupe_articles keys on (publish date,
    # normalized title), so same-titled fixtures collapse into one row and
    # quietly weaken any count-based assertion.
    return {"id": article_id, "time": None, "title": f"{ticker} news {article_id}",
            "description": "d", "tickers": [ticker]}


class SplitResolutionTests(unittest.TestCase):
    def test_resolves_against_phase2b_blocks_not_phase2a(self):
        # 2022-08-01 sits in 2b's train block but inside 2a's *validation*
        # block -- if this ever resolved against PHASE2_DATE_BLOCKS, rows would
        # be filed into the wrong split with no other visible symptom.
        self.assertEqual(resolve_phase2b_split("2022-08-01"), "train")
        self.assertEqual(resolve_phase2b_split("2023-10-02"), "validation")
        self.assertEqual(resolve_phase2b_split("2024-05-01"), "test")

    def test_dates_outside_every_block_resolve_to_none(self):
        self.assertIsNone(resolve_phase2b_split("2019-01-02"))
        self.assertIsNone(resolve_phase2b_split("2025-06-02"))

    def test_builder_overwrites_the_base_builders_own_split(self):
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[_article("a1")]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")
        self.assertEqual(example["split"], "train")


class SentimentPresenceTests(unittest.TestCase):
    def test_row_survives_an_empty_sentiment_window(self):
        # The decision that keeps baselines comparable: a quant row with no
        # news is kept and flagged, not dropped. Dropping would make the
        # combined dataset a sentiment-filtered subset, so "beats the
        # price-only baseline" would compare two different samples.
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")

        self.assertIsNotNone(example)
        self.assertFalse(example["has_sentiment"])
        self.assertIsNone(example["sentiment_features"])
        self.assertEqual(example["label_direction"], "up")  # quant half intact

    def test_row_is_dropped_only_when_the_quant_half_is_missing(self):
        builder = CombinedDatasetBuilder(
            FakeScorer(), FakeNewsClient(default=[_article("a1")]),
            base_builder=FakeQuantBuilder(unavailable={"2022-08-02"}))

        self.assertIsNone(builder.build_example("AAPL", "2022-08-02"))
        self.assertIsNotNone(builder.build_example("AAPL", "2022-08-01"))

    def test_sentiment_features_are_populated_when_articles_exist(self):
        builder = CombinedDatasetBuilder(
            FakeScorer(), FakeNewsClient(default=[_article("a1"), _article("a2")]),
            base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")

        self.assertTrue(example["has_sentiment"])
        self.assertEqual(example["sentiment_features"]["article_count"], 2)
        self.assertEqual(example["model_id"], "fake-scorer")

    def test_irrelevant_articles_are_filtered_before_scoring(self):
        # A roundup tagged with many tickers must not reach the aggregator --
        # phase 1's strict rule, applied here unchanged.
        roundup = {"id": "r1", "time": None, "title": "Big Tech roundup",
                   "description": "d", "tickers": ["AAPL", "MSFT", "NVDA", "AMZN"]}
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[roundup]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")
        self.assertFalse(example["has_sentiment"])


class LookbackThreadingTests(unittest.TestCase):
    def test_lookback_defaults_to_config_and_is_recorded_on_the_row(self):
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[_article("a1")]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")
        self.assertEqual(example["lookback_days"], config.LOOKBACK_DAYS)

    def test_explicit_lookback_widens_the_fetched_news_window(self):
        # The window start must move with the lookback -- this is what carries
        # the scaled recency half-life into the aggregator.
        news = FakeNewsClient(default=[_article("a1")])
        builder = CombinedDatasetBuilder(FakeScorer(), news, base_builder=FakeQuantBuilder())

        builder.build_example("AAPL", "2022-08-10", lookback_days=2)
        builder.build_example("AAPL", "2022-08-10", lookback_days=20)

        narrow_start, wide_start = news.windows[0][1], news.windows[1][1]
        self.assertLess(wide_start, narrow_start)


class StackedFeatureTests(unittest.TestCase):
    def test_stacking_concatenates_quant_and_non_collinear_sentiment(self):
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[_article("a1")]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")
        stacked = CombinedDatasetBuilder.stacked_features(example)

        self.assertIn("momentum_1d", stacked)
        for key in SENTIMENT_FEATURE_KEYS:
            self.assertIn(key, stacked)

    def test_exactly_collinear_probability_features_are_excluded(self):
        # mean_sentiment == mean_positive_prob - mean_negative_prob exactly, so
        # feeding all three to an L1 model makes the surviving coefficient
        # arbitrary among them. They stay on the row for inspection.
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[_article("a1")]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")
        stacked = CombinedDatasetBuilder.stacked_features(example)

        for key in COLLINEAR_SENTIMENT_KEYS:
            self.assertNotIn(key, stacked)
            self.assertIn(key, example["sentiment_features"])

    def test_stacking_returns_none_rather_than_imputing_missing_sentiment(self):
        # Zero-filling would be a lie as well as an unregistered modelling
        # choice: mean_sentiment 0.0 means "neutral coverage", not "no news".
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[]),
                                         base_builder=FakeQuantBuilder())
        example = builder.build_example("AAPL", "2022-08-01")
        self.assertIsNone(CombinedDatasetBuilder.stacked_features(example))

    def test_name_collision_raises_instead_of_silently_overwriting(self):
        example = {
            "features": {"mean_sentiment": 0.9, "momentum_1d": 0.01},
            "sentiment_features": {key: 0.0 for key in SENTIMENT_FEATURE_KEYS},
        }
        with self.assertRaises(ValueError):
            CombinedDatasetBuilder.stacked_features(example)


class BuildManyTests(unittest.TestCase):
    def test_pool_defaults_to_the_ticker_list_itself(self):
        quant = FakeQuantBuilder()
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[_article("a1")]),
                                         base_builder=quant)
        builder.build_many(["AAPL", "MSFT"], ["2022-08-01"])

        for _, _, pool, _ in quant.calls:
            self.assertEqual(pool, ("AAPL", "MSFT"))

    def test_every_ticker_date_pair_is_attempted_and_gaps_are_skipped(self):
        quant = FakeQuantBuilder(unavailable={"2022-08-02"})
        builder = CombinedDatasetBuilder(FakeScorer(), FakeNewsClient(default=[_article("a1")]),
                                         base_builder=quant)
        rows = builder.build_many(["AAPL", "MSFT"], ["2022-08-01", "2022-08-02"])

        self.assertEqual(len(quant.calls), 4)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["decision_date"] == "2022-08-01" for r in rows))


class FakeSwingBuilder:
    """Mirrors SwingDatasetBuilder's signature: horizon_days is required and
    the label deadband is horizon-matched, so a caller passing the wrong
    horizon would be a real bug, not a no-op."""

    def __init__(self):
        self.calls = []

    def build_example(self, ticker, decision_date, horizon_days, pool_tickers=None):
        self.calls.append((ticker, decision_date, horizon_days, tuple(pool_tickers or ())))
        return {
            "ticker": ticker,
            "decision_date": decision_date,
            "split": "SHOULD_BE_OVERWRITTEN",
            "features": {"swing_momentum_5d": 0.02},
            "label_direction": "up",
            "return": 0.03,
            "horizon_days": horizon_days,
        }


class SwingConfigurationTests(unittest.TestCase):
    def test_swing_lookback_matches_the_horizon(self):
        # Not an arbitrary pairing: decision dates are spaced `horizon` apart so
        # adjacent rows aren't near-duplicates, and a news lookback wider than
        # that spacing would reintroduce the same defect through the sentiment
        # side (at lookback 20 with spacing 5, consecutive rows would share 15
        # of 20 days of articles).
        self.assertEqual(swing_module.SWING_LOOKBACK_DAYS, config.PHASE2B_SWING_HORIZON)

    def test_swing_lookback_puts_the_half_life_at_half_the_window(self):
        # The Section 8 step 3 fix doing its job: under the old hardcoded
        # 24-hour constant a 5-day-old article would have weighed ~0.03.
        self.assertEqual(recency_half_life_hours(swing_module.SWING_LOOKBACK_DAYS), 60.0)

    def test_swing_builder_uses_the_swing_blocks_not_the_next_day_ones(self):
        builder = swing_module.build_swing_combined_builder(
            FakeScorer(), FakeNewsClient(default=[_article("a1")]),
            base_builder=FakeSwingBuilder())
        # 2025-03-04 is inside swing's validation block and outside every
        # next-day block -- resolving against the wrong set would return None.
        example = builder.build_example("AAPL", "2025-03-04",
                                        horizon_days=config.PHASE2B_SWING_HORIZON)
        self.assertEqual(example["split"], "validation")

    def test_swing_horizon_is_threaded_to_the_underlying_builder(self):
        # The horizon selects config.SWING_DEADBAND[h] inside the real builder,
        # so passing the default 1 would silently label with the wrong scale.
        swing = FakeSwingBuilder()
        builder = swing_module.build_swing_combined_builder(
            FakeScorer(), FakeNewsClient(default=[_article("a1")]), base_builder=swing)
        builder.build_many(["AAPL"], ["2025-03-04"],
                           horizon_days=config.PHASE2B_SWING_HORIZON,
                           lookback_days=swing_module.SWING_LOOKBACK_DAYS)

        self.assertEqual(swing.calls[0][2], config.PHASE2B_SWING_HORIZON)

    def test_swing_rows_carry_the_swing_lookback(self):
        builder = swing_module.build_swing_combined_builder(
            FakeScorer(), FakeNewsClient(default=[_article("a1")]),
            base_builder=FakeSwingBuilder())
        example = builder.build_example(
            "AAPL", "2025-03-04", horizon_days=config.PHASE2B_SWING_HORIZON,
            lookback_days=swing_module.SWING_LOOKBACK_DAYS)
        self.assertEqual(example["lookback_days"], config.PHASE2B_SWING_HORIZON)


if __name__ == "__main__":
    unittest.main()
