"""
SQLite-backed caches used by the data-acquisition layer.

ArticleCache persists Polygon article metadata into the `articles` table;
SentimentCache persists FinBERT (or any future model's) scores into
`sentiment_scores`. Neither knows about HTTP or the model -- that's
news_client.py and sentiment_scorer.py respectively. Schema lives in
database.py, shared by both (and by prices.py's price_bars table) so
articles/sentiment_scores/price_bars can eventually be joined directly.
"""

from datetime import datetime, timezone

import database
from .time_windows import build_polygon_window_bounds


def _row_to_article(row):
    time_value = row["time"]
    if time_value is not None:
        time_value = datetime.fromisoformat(time_value)
        if time_value.tzinfo is None:
            time_value = time_value.replace(tzinfo=timezone.utc)
    return {
        "id": row["id"],
        "time": time_value,
        "title": row["title"],
        "description": row["description"],
    }


class ArticleCache:
    """Persists Polygon article metadata, keyed by article ID.

    Single responsibility: answer "do I already have articles for this
    ticker+window" and store newly fetched articles -- no HTTP, no scoring.
    """

    def __init__(self, path=None):
        self.conn = database.connect(path)

    def get_window(self, ticker, start, end):
        """Cached articles for `ticker` inside [start, end], or None if the
        ticker has no cached data at all (as opposed to an empty window)."""
        if not self.has_any(ticker):
            return None

        start_dt, end_dt = build_polygon_window_bounds(start, end)
        rows = self.conn.execute(
            "SELECT id, time, title, description FROM articles "
            "WHERE ticker = ? AND (time IS NULL OR (time >= ? AND time <= ?))",
            (ticker, start_dt.isoformat(), end_dt.isoformat()),
        ).fetchall()
        return [_row_to_article(row) for row in rows]

    def has_any(self, ticker):
        """Whether any article has ever been cached for this ticker."""
        row = self.conn.execute("SELECT 1 FROM articles WHERE ticker = ? LIMIT 1", (ticker,)).fetchone()
        return row is not None

    def store(self, ticker, articles):
        rows = []
        for index, article in enumerate(articles):
            article_id = article.get("id") or f"article-{ticker}-{index}"
            time_value = article.get("time")
            if isinstance(time_value, datetime):
                time_value = time_value.isoformat()
            rows.append((article_id, ticker, time_value, article.get("title", ""), article.get("description", "")))

        self.conn.executemany(
            "INSERT OR REPLACE INTO articles (id, ticker, time, title, description) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()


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
