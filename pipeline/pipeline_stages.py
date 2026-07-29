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


class TrainedClassifier:
    """Stage 3: wraps a fitted scikit-learn-style classifier (anything with
    .predict()) behind the same predict(features) interface as
    DirectionClassifier, so a trained model is a drop-in replacement.

    feature_keys fixes the vector layout explicitly -- the same key order
    used to build the training matrix must be used here, since the model has
    no other way to know which column is which.
    """

    def __init__(self, model, feature_keys):
        self.model = model
        self.feature_keys = feature_keys

    def predict(self, features):
        vector = [[features[key] for key in self.feature_keys]]
        prediction = self.model.predict(vector)[0]
        return "up" if prediction == 1 else "down"
