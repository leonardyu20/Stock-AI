import unittest
from datetime import datetime, timedelta, timezone

from pipeline.aggregation import (
    RECENCY_HALF_LIFE_HOURS,
    SentimentAggregator,
    _recency_weight,
    recency_half_life_hours,
)


def _scored_article(article_id, positive, negative, neutral, time=None):
    return {
        "id": article_id,
        "time": time,
        "title": "t",
        "description": "d",
        "sentiment": positive - negative,
        "sentiment_probs": {
            "score": positive - negative,
            "positive_prob": positive,
            "negative_prob": negative,
            "neutral_prob": neutral,
        },
    }


class SentimentAggregatorProbabilityTests(unittest.TestCase):
    def test_mean_sentiment_equals_mean_positive_minus_mean_negative(self):
        # Algebraic identity, not just a correlation -- mean_sentiment must
        # exactly equal mean_positive_prob - mean_negative_prob by linearity
        # of the mean, regardless of which articles are included.
        articles = [
            _scored_article("a1", 0.9, 0.05, 0.05, datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc)),
            _scored_article("a2", 0.5, 0.45, 0.05, datetime(2026, 6, 3, 12, 0, tzinfo=timezone.utc)),
            _scored_article("a3", 0.2, 0.7, 0.1, datetime(2026, 6, 3, 14, 0, tzinfo=timezone.utc)),
        ]

        features = SentimentAggregator().aggregate(articles, "2026-06-03")

        self.assertAlmostEqual(
            features["mean_sentiment"],
            features["mean_positive_prob"] - features["mean_negative_prob"],
        )

    def test_mean_confidence_distinguishes_peaked_from_uncertain_distributions(self):
        # Both articles have the identical net score (0.7-0.3 = 0.45-0.05 =
        # 0.4), so mean_sentiment can't tell them apart -- but their
        # confidence (how peaked the distribution is) genuinely differs.
        peaked = [_scored_article("peaked", 0.7, 0.3, 0.0)]
        uncertain = [_scored_article("uncertain", 0.45, 0.05, 0.5)]

        peaked_features = SentimentAggregator().aggregate(peaked, "2026-06-03")
        uncertain_features = SentimentAggregator().aggregate(uncertain, "2026-06-03")

        self.assertAlmostEqual(peaked_features["mean_sentiment"], uncertain_features["mean_sentiment"])
        self.assertAlmostEqual(peaked_features["mean_confidence"], 0.7)
        self.assertAlmostEqual(uncertain_features["mean_confidence"], 0.5)
        self.assertGreater(peaked_features["mean_confidence"], uncertain_features["mean_confidence"])

    def test_probability_features_are_none_when_scorer_does_not_provide_them(self):
        # A lightweight/fake scorer (as used elsewhere in tests) may only
        # provide "sentiment", not "sentiment_probs" -- aggregation must
        # degrade gracefully, not crash.
        articles = [{"id": "a1", "time": None, "title": "t", "description": "d", "sentiment": 0.5}]

        features = SentimentAggregator().aggregate(articles, "2026-06-03")

        self.assertEqual(features["mean_sentiment"], 0.5)
        self.assertIsNone(features["mean_positive_prob"])
        self.assertIsNone(features["mean_negative_prob"])
        self.assertIsNone(features["mean_neutral_prob"])
        self.assertIsNone(features["mean_confidence"])


class RecencyHalfLifeScalingTests(unittest.TestCase):
    def test_two_day_lookback_reproduces_phase1_locked_half_life_exactly(self):
        # The whole reason lookback/2 was chosen: at phase 1's locked 2-day
        # window it must equal the hardcoded 24.0 it replaces, so no phase 1
        # or phase 2a next-day result shifts. If this fails, the scaling rule
        # changed and every existing next-day number is invalidated.
        self.assertEqual(recency_half_life_hours(2), RECENCY_HALF_LIFE_HOURS)

    def test_half_life_scales_with_swing_lookbacks(self):
        self.assertEqual(recency_half_life_hours(5), 60.0)
        self.assertEqual(recency_half_life_hours(10), 120.0)
        self.assertEqual(recency_half_life_hours(20), 240.0)

    def test_unknown_or_degenerate_lookback_falls_back_to_default(self):
        # A zero lookback would divide by zero inside _recency_weight.
        for lookback in (None, 0, -1):
            self.assertEqual(recency_half_life_hours(lookback), RECENCY_HALF_LIFE_HOURS)

    def test_article_at_window_edge_weighs_the_same_at_every_lookback(self):
        # The invariance the rule exists to provide: an article a full lookback
        # old always weighs 0.25, so recency_weighted_sentiment means the same
        # thing on the next-day and swing tracks.
        reference = datetime(2026, 6, 20, 20, 0, tzinfo=timezone.utc)
        for lookback in (2, 5, 10, 20):
            weight = _recency_weight(
                reference - timedelta(days=lookback), reference,
                half_life_hours=recency_half_life_hours(lookback),
            )
            self.assertAlmostEqual(weight, 0.25, places=9)

    def test_swing_window_does_not_collapse_to_only_the_newest_articles(self):
        # The bug being fixed: under the hardcoded 24-hour half-life, a
        # 10-day-old article in a 20-day window weighs 0.5^10 ~ 0.001, so a
        # swing aggregation silently becomes "just today's news".
        reference = datetime(2026, 6, 20, 20, 0, tzinfo=timezone.utc)
        mid_window = reference - timedelta(days=10)

        unfixed = _recency_weight(mid_window, reference,
                                  half_life_hours=RECENCY_HALF_LIFE_HOURS)
        fixed = _recency_weight(mid_window, reference,
                                half_life_hours=recency_half_life_hours(20))

        self.assertLess(unfixed, 0.002)
        self.assertAlmostEqual(fixed, 0.5, places=9)

    def test_aggregate_respects_lookback_and_defaults_to_unchanged_behaviour(self):
        # Same articles, same reference: a swing-scale lookback must weight the
        # older article more heavily than the next-day default does, and
        # omitting lookback_days must reproduce the default exactly.
        recent = _scored_article("recent", 0.9, 0.05, 0.05,
                                 datetime(2026, 6, 19, 18, 0, tzinfo=timezone.utc))
        old = _scored_article("old", 0.1, 0.8, 0.1,
                              datetime(2026, 6, 5, 18, 0, tzinfo=timezone.utc))

        default = SentimentAggregator().aggregate([recent, old], "2026-06-19")
        explicit_next_day = SentimentAggregator().aggregate([recent, old], "2026-06-19", lookback_days=2)
        swing = SentimentAggregator().aggregate([recent, old], "2026-06-19", lookback_days=20)

        self.assertAlmostEqual(default["recency_weighted_sentiment"],
                               explicit_next_day["recency_weighted_sentiment"])
        # The negative older article barely registers at next-day scale but
        # pulls the swing-scale mean down measurably.
        self.assertLess(swing["recency_weighted_sentiment"],
                        default["recency_weighted_sentiment"])
        # Unweighted features are untouched by the half-life either way.
        self.assertAlmostEqual(default["mean_sentiment"], swing["mean_sentiment"])


if __name__ == "__main__":
    unittest.main()
