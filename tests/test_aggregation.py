import unittest
from datetime import datetime, timezone

from pipeline.aggregation import SentimentAggregator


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


if __name__ == "__main__":
    unittest.main()
