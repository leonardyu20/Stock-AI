"""
Stage 2/3 of the sentiment pipeline: feature aggregation and classification.
"""


class SentimentAggregator:
    """Stage 2: turns scored articles into a fixed-size feature vector.

    Currently just the mean sentiment score (barebones per project_summary.md).
    Recency weighting, dispersion, and article volume plug in here later
    without touching scoring (Stage 1) or classification (Stage 3).
    """

    def aggregate(self, scored_articles):
        """Returns a feature dict, or None if no article had a usable score."""
        scores = [a["sentiment"] for a in scored_articles if a["sentiment"] is not None]
        if not scores:
            return None
        return {
            "mean_sentiment": sum(scores) / len(scores),
            "article_count": len(scores),
        }


class DirectionClassifier:
    """Stage 3: turns a feature vector into an up/down prediction.

    Currently a zero-threshold rule on mean sentiment (barebones). This is the
    swap point for a trained classifier (logistic regression / XGBoost) later
    -- callers only depend on the predict(features) interface.
    """

    def predict(self, features):
        return "up" if features["mean_sentiment"] > 0 else "down"
