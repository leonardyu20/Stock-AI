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
    """

    def __init__(self, path=None):
        self.conn = database.connect(path)

    def get(self, article_id, model_id):
        """Returns the cached score, or None if this (article, model) pair
        hasn't been scored."""
        row = self.conn.execute(
            "SELECT score FROM sentiment_scores WHERE article_id = ? AND model_id = ?",
            (article_id, model_id),
        ).fetchone()
        return row["score"] if row is not None else None

    def set(self, article_id, model_id, score):
        self.conn.execute(
            "INSERT OR REPLACE INTO sentiment_scores (article_id, model_id, score) VALUES (?, ?, ?)",
            (article_id, model_id, score),
        )

    def save(self):
        self.conn.commit()
