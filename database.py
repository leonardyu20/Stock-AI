"""
Shared SQLite connection + schema for the project's caches.

articles, sentiment_scores, and price_bars all live in one database file
(config.DATABASE_PATH by default) so they can eventually be joined directly --
e.g. building a labeled training dataset from articles + sentiment_scores +
price_bars in a single query, instead of hand-written export code.

No foreign key from sentiment_scores to articles is declared or enforced.
That would otherwise be the natural relationship, but ArticleCache and
SentimentCache are deliberately independent, separately-testable collaborators
(see pipeline/caches.py) -- a unit test scoring a fabricated article shouldn't
first have to populate the articles table for an FK check to pass.
"""

import sqlite3

import config

_CONNECTIONS = {}


def connect(path=None):
    """Return a cached connection to the database at `path`, creating the
    schema on first use. The same path always returns the same connection
    object, so callers sharing a path share one open connection."""
    path = path or config.DATABASE_PATH
    if path not in _CONNECTIONS:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        _init_schema(conn)
        _CONNECTIONS[path] = conn
    return _CONNECTIONS[path]


def _init_schema(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS articles (
            id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            time TEXT,
            title TEXT,
            description TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_articles_ticker_time ON articles (ticker, time);

        CREATE TABLE IF NOT EXISTS sentiment_scores (
            article_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            score REAL NOT NULL,
            PRIMARY KEY (article_id, model_id)
        );

        CREATE TABLE IF NOT EXISTS price_bars (
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            close REAL,
            PRIMARY KEY (ticker, date)
        );
        """
    )
    conn.commit()
