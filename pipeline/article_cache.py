"""
SQLite-backed cache for Polygon article metadata.
"""

import json
from datetime import datetime, timezone

import database
from .time_windows import build_polygon_window_bounds


def _row_to_article(row):
    time_value = row["time"]
    if time_value is not None:
        time_value = datetime.fromisoformat(time_value)
        if time_value.tzinfo is None:
            time_value = time_value.replace(tzinfo=timezone.utc)
    # NULL means this article was cached before Polygon's tickers tag was
    # captured -- pipeline.relevance treats that as "unknown" and falls back
    # to its title-text proxy, rather than treating it as "tagged with
    # nothing" (which would wrongly exclude every pre-existing article).
    tickers_value = row["tickers"]
    tickers = json.loads(tickers_value) if tickers_value is not None else None
    return {
        "id": row["id"],
        "time": time_value,
        "title": row["title"],
        "description": row["description"],
        "tickers": tickers,
    }


class ArticleCache:
    """Persists Polygon article metadata, keyed by article ID, plus a ledger
    of which (ticker, window) ranges have actually been fetched.

    Single responsibility: answer "do I already have articles for this
    ticker+window" and store newly fetched articles -- no HTTP, no scoring.

    Coverage is tracked explicitly via record_fetch(), not inferred from the
    articles themselves -- news is sparse, so a window with real data spanning
    only 2 of its 15 days would look "covered" for just those 2 days if
    coverage were guessed from article timestamps alone (the way price_bars
    infers coverage from MIN/MAX bar dates, which works there because price
    data is dense/contiguous).
    """

    def __init__(self, path=None):
        self.conn = database.connect(path)

    def get_window(self, ticker, start, end):
        """Cached articles for `ticker` inside [start, end], or None if this
        window was never actually fetched (as opposed to fetched-and-empty)."""
        start_dt, end_dt = build_polygon_window_bounds(start, end)

        covered = self.conn.execute(
            "SELECT 1 FROM fetched_article_windows WHERE ticker = ? AND start_time <= ? AND end_time >= ? LIMIT 1",
            (ticker, start_dt.isoformat(), end_dt.isoformat()),
        ).fetchone()
        if covered is None:
            return None

        rows = self.conn.execute(
            "SELECT id, time, title, description, tickers FROM articles "
            "WHERE ticker = ? AND (time IS NULL OR (time >= ? AND time <= ?))",
            (ticker, start_dt.isoformat(), end_dt.isoformat()),
        ).fetchall()
        return [_row_to_article(row) for row in rows]

    def record_fetch(self, ticker, start, end):
        """Record that this window was actually queried against Polygon.

        Merges with any existing overlapping/adjacent recorded window for
        this ticker, so the ledger stays a small set of disjoint covered
        spans instead of growing one row per fetch call.
        """
        start_dt, end_dt = build_polygon_window_bounds(start, end)

        rows = self.conn.execute(
            "SELECT rowid, start_time, end_time FROM fetched_article_windows WHERE ticker = ?",
            (ticker,),
        ).fetchall()

        merged_start, merged_end = start_dt, end_dt
        to_delete = []
        for row in rows:
            row_start = datetime.fromisoformat(row["start_time"])
            row_end = datetime.fromisoformat(row["end_time"])
            if row_start <= merged_end and row_end >= merged_start:
                merged_start = min(merged_start, row_start)
                merged_end = max(merged_end, row_end)
                to_delete.append((row["rowid"],))

        if to_delete:
            self.conn.executemany("DELETE FROM fetched_article_windows WHERE rowid = ?", to_delete)
        self.conn.execute(
            "INSERT INTO fetched_article_windows (ticker, start_time, end_time) VALUES (?, ?, ?)",
            (ticker, merged_start.isoformat(), merged_end.isoformat()),
        )
        self.conn.commit()

    def store(self, ticker, articles):
        rows = []
        for index, article in enumerate(articles):
            article_id = article.get("id") or f"article-{ticker}-{index}"
            time_value = article.get("time")
            if isinstance(time_value, datetime):
                time_value = time_value.isoformat()
            tickers = article.get("tickers")
            tickers_value = json.dumps(tickers) if tickers is not None else None
            rows.append((
                article_id, ticker, time_value, article.get("title", ""),
                article.get("description", ""), tickers_value,
            ))

        self.conn.executemany(
            "INSERT OR REPLACE INTO articles (id, ticker, time, title, description, tickers) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()
