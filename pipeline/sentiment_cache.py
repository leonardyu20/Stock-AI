"""
SQLite-backed cache for sentiment scores.
"""

import database


class SentimentCache:
    """Persists sentiment scores keyed by (article_id, model_id).

    Single responsibility: read/write scores by (article, model) -- no model
    inference, no HTTP. Keying by model_id (rather than article_id alone)
    means fine-tuning or swapping the scoring model doesn't silently serve
    stale scores from a different model, and multiple models' scores for the
    same article can coexist for comparison.

    Stores the full 3-way probability distribution alongside the collapsed
    scalar score, not just the scalar -- see pipeline/aggregation.py for why
    (a peaked 0.9/0.05/0.05 split and a barely-decided 0.5/0.45/0.05 split
    produce the same scalar but very different confidence).
    """

    def __init__(self, path=None):
        self.conn = database.connect(path)

    def get(self, article_id, model_id):
        """Returns a dict {"score", "positive_prob", "negative_prob",
        "neutral_prob"}, or None if this (article, model) pair hasn't been
        scored -- including legacy rows cached before probabilities were
        tracked (positive_prob IS NULL), which are treated as incomplete so
        they get naturally re-scored rather than silently missing the new
        fields forever."""
        row = self.conn.execute(
            "SELECT score, positive_prob, negative_prob, neutral_prob "
            "FROM sentiment_scores WHERE article_id = ? AND model_id = ?",
            (article_id, model_id),
        ).fetchone()
        if row is None or row["positive_prob"] is None:
            return None
        return {
            "score": row["score"],
            "positive_prob": row["positive_prob"],
            "negative_prob": row["negative_prob"],
            "neutral_prob": row["neutral_prob"],
        }

    def set(self, article_id, model_id, score, positive_prob, negative_prob, neutral_prob):
        self.conn.execute(
            "INSERT OR REPLACE INTO sentiment_scores "
            "(article_id, model_id, score, positive_prob, negative_prob, neutral_prob) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (article_id, model_id, score, positive_prob, negative_prob, neutral_prob),
        )

    def save(self):
        self.conn.commit()
