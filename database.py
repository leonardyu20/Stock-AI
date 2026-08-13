"""
Shared SQLite connection + schema for the project's caches and datasets.

articles, sentiment_scores, price_bars, and training_examples all live in one
database file (config.DATABASE_PATH by default) so they can eventually be
joined directly -- e.g. building training_examples from articles +
sentiment_scores + price_bars in a single query, instead of hand-written
export code that duplicates the join logic.

No foreign key from sentiment_scores to articles is declared or enforced.
That would otherwise be the natural relationship, but ArticleCache and
SentimentCache are deliberately independent, separately-testable collaborators
(see pipeline/article_cache.py and pipeline/sentiment_cache.py) -- a unit
test scoring a fabricated article shouldn't first have to populate the
articles table for an FK check to pass.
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
            description TEXT,
            tickers TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_articles_ticker_time ON articles (ticker, time);

        -- Records which (ticker, window) ranges have actually been queried
        -- against Polygon, merged into disjoint spans on write (see
        -- ArticleCache.record_fetch). Articles are sparse, so unlike
        -- price_bars, MIN/MAX of article timestamps can't tell you what range
        -- was actually fetched -- a 15-day fetch with only 2 days of real news
        -- would look like a 2-day covered span if inferred from the data
        -- alone. This ledger tracks fetch history explicitly instead.
        CREATE TABLE IF NOT EXISTS fetched_article_windows (
            ticker TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_fetched_article_windows_ticker ON fetched_article_windows (ticker);

        CREATE TABLE IF NOT EXISTS sentiment_scores (
            article_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            score REAL NOT NULL,
            positive_prob REAL,
            negative_prob REAL,
            neutral_prob REAL,
            PRIMARY KEY (article_id, model_id)
        );

        CREATE TABLE IF NOT EXISTS price_bars (
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (ticker, date)
        );

        CREATE TABLE IF NOT EXISTS training_examples (
            ticker TEXT NOT NULL,
            decision_date TEXT NOT NULL,
            lookback_days INTEGER NOT NULL,
            horizon_days INTEGER NOT NULL,
            model_id TEXT NOT NULL DEFAULT 'ProsusAI/finbert',
            benchmark TEXT NOT NULL DEFAULT '',
            split TEXT,
            features TEXT NOT NULL,
            label TEXT NOT NULL,
            actual_return REAL,
            PRIMARY KEY (ticker, decision_date, lookback_days, horizon_days, model_id, benchmark)
        );
        """
    )
    conn.commit()
    _migrate_training_examples_model_id(conn)
    _migrate_training_examples_add_benchmark(conn)
    _migrate_sentiment_scores_add_probability_columns(conn)
    _migrate_articles_add_tickers_column(conn)
    _migrate_price_bars_add_volume_column(conn)


def _migrate_articles_add_tickers_column(conn):
    """Adds a nullable tickers column to articles for databases created
    before Polygon's per-article tickers tag was captured (previously
    discarded by _parse_articles). Existing rows are left with a NULL
    tickers value rather than backfilled -- the raw field was never
    persisted, so there's nothing to backfill from without re-fetching live.
    pipeline.relevance treats a NULL tickers value as "unknown" and falls
    back to its older title-text proxy for that article, rather than
    silently excluding every pre-existing article.
    """
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(articles)").fetchall()]
    if "tickers" in columns:
        return

    conn.execute("ALTER TABLE articles ADD COLUMN tickers TEXT")
    conn.commit()


def _migrate_price_bars_add_volume_column(conn):
    """Adds a nullable volume column to price_bars for databases created
    before daily volume was captured (previously only open/close). Existing
    rows are left with a NULL volume rather than backfilled -- the raw field
    was never persisted, so there's nothing to backfill from without
    re-fetching live. `_get_cached_daily_frame`'s coverage check stays
    Open/Close-only (unchanged), so legacy rows are not forced to re-fetch on
    every read -- that would defeat caching for the many existing callers
    that never asked for volume. A legacy row's volume is filled in the next
    time its (ticker, date) is fetched live, which happens whenever
    `warm_price_cache` (always live) is re-run for that ticker/range --
    `INSERT OR REPLACE` overwrites the existing row with the now-complete one.
    """
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(price_bars)").fetchall()]
    if "volume" in columns:
        return

    conn.execute("ALTER TABLE price_bars ADD COLUMN volume INTEGER")
    conn.commit()


def _migrate_training_examples_add_benchmark(conn):
    """One-time migration for databases created before `benchmark` was part
    of training_examples' primary key. Without it, a relative-return label
    variant (sign(stock_return - benchmark_return), see prices/labels.py's
    get_relative_price_label) would collide with the existing raw-direction
    rows for the same (ticker, decision_date, lookback_days, horizon_days,
    model_id) -- the same problem model_id already solves for a second
    sentiment model's rows.

    `benchmark` defaults to `''` (empty string), not NULL: SQLite doesn't
    treat two NULLs as equal for uniqueness purposes, so a nullable column
    in a composite primary key would break INSERT OR REPLACE's ability to
    detect an existing raw-direction row to overwrite. `''` means "raw
    direction, no benchmark"; a real ticker string (e.g. "QQQ") means
    "labeled relative to that benchmark instead." Existing rows are all
    raw-direction, so they're backfilled with `''`.
    """
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(training_examples)").fetchall()]
    if "benchmark" in columns:
        return

    conn.executescript(
        """
        ALTER TABLE training_examples RENAME TO training_examples_pre_benchmark;
        CREATE TABLE training_examples (
            ticker TEXT NOT NULL,
            decision_date TEXT NOT NULL,
            lookback_days INTEGER NOT NULL,
            horizon_days INTEGER NOT NULL,
            model_id TEXT NOT NULL DEFAULT 'ProsusAI/finbert',
            benchmark TEXT NOT NULL DEFAULT '',
            split TEXT,
            features TEXT NOT NULL,
            label TEXT NOT NULL,
            actual_return REAL,
            PRIMARY KEY (ticker, decision_date, lookback_days, horizon_days, model_id, benchmark)
        );
        INSERT INTO training_examples
            (ticker, decision_date, lookback_days, horizon_days, model_id, benchmark, split, features, label, actual_return)
        SELECT ticker, decision_date, lookback_days, horizon_days, model_id, '', split, features, label, actual_return
        FROM training_examples_pre_benchmark;
        DROP TABLE training_examples_pre_benchmark;
        """
    )
    conn.commit()


def _migrate_sentiment_scores_add_probability_columns(conn):
    """Adds nullable per-class probability columns to sentiment_scores for
    databases created before FinBERT's full 3-way distribution was tracked
    (previously only the collapsed P(positive)-P(negative) scalar was
    stored). Plain ADD COLUMN is enough here -- unlike the training_examples
    migration, the primary key isn't changing, just adding columns.

    Existing rows are left with NULL probabilities rather than backfilled
    (the raw distribution was never persisted, so there's nothing to
    backfill from) -- SentimentCache.get treats a NULL positive_prob as an
    incomplete/legacy row and returns None, so the next time that article is
    scored it gets naturally recomputed (cheap local inference, no API
    cost) instead of silently missing the new fields forever.
    """
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(sentiment_scores)").fetchall()]
    if "positive_prob" in columns:
        return

    conn.executescript(
        """
        ALTER TABLE sentiment_scores ADD COLUMN positive_prob REAL;
        ALTER TABLE sentiment_scores ADD COLUMN negative_prob REAL;
        ALTER TABLE sentiment_scores ADD COLUMN neutral_prob REAL;
        """
    )
    conn.commit()


def _migrate_training_examples_model_id(conn):
    """One-time migration for databases created before model_id was part of
    training_examples' primary key. Without model_id in the key, building a
    second sentiment model's examples (same ticker/date/lookback/horizon)
    would silently overwrite the first model's rows -- the same problem
    model_id already solves for sentiment_scores. Existing rows all came from
    the original ProsusAI/finbert scorer, so they're backfilled with that id.
    """
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(training_examples)").fetchall()]
    if "model_id" in columns:
        return

    conn.executescript(
        """
        ALTER TABLE training_examples RENAME TO training_examples_pre_model_id;
        CREATE TABLE training_examples (
            ticker TEXT NOT NULL,
            decision_date TEXT NOT NULL,
            lookback_days INTEGER NOT NULL,
            horizon_days INTEGER NOT NULL,
            model_id TEXT NOT NULL DEFAULT 'ProsusAI/finbert',
            split TEXT,
            features TEXT NOT NULL,
            label TEXT NOT NULL,
            actual_return REAL,
            PRIMARY KEY (ticker, decision_date, lookback_days, horizon_days, model_id)
        );
        INSERT INTO training_examples
            (ticker, decision_date, lookback_days, horizon_days, model_id, split, features, label, actual_return)
        SELECT ticker, decision_date, lookback_days, horizon_days, 'ProsusAI/finbert', split, features, label, actual_return
        FROM training_examples_pre_model_id;
        DROP TABLE training_examples_pre_model_id;
        """
    )
    conn.commit()
