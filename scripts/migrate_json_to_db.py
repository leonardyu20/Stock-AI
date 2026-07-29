"""
One-off migration: backfill the existing JSON caches into the new SQLite
database (config.DATABASE_PATH), so previously-fetched Polygon articles,
FinBERT scores, and yfinance price bars don't have to be re-fetched/re-scored.

Idempotent -- every insert is INSERT OR REPLACE keyed by the same primary key
the live code uses, so re-running this is harmless.

Run once:
    python -m scripts.migrate_json_to_db
"""

import json
import os
from datetime import datetime

import config
import database
from pipeline.article_cache import ArticleCache
from pipeline.sentiment_cache import SentimentCache

ARTICLE_CACHE_JSON = "data/caches/article_cache.json"
SENTIMENT_CACHE_JSON = "data/caches/finbert_score_cache.json"
PRICE_CACHE_JSON = "data/caches/price_cache.json"

# The only model this project has ever scored with. If you're migrating a
# cache produced by a different checkpoint, change this before running.
LEGACY_MODEL_ID = "ProsusAI/finbert"


def migrate_articles(path=ARTICLE_CACHE_JSON):
    if not os.path.exists(path):
        print(f"  {path} not found, skipping")
        return 0

    with open(path, "r") as handle:
        payload = json.load(handle)

    cache = ArticleCache()
    total = 0
    for ticker, ticker_entry in payload.get("articles", {}).items():
        articles = list(ticker_entry.get("by_id", {}).values())
        if not articles:
            continue
        cache.store(ticker, articles)
        total += len(articles)

        # Backfill a coverage record so these migrated articles aren't
        # treated as "unfetched" by the ledger-based coverage check. This is
        # a pragmatic approximation -- we don't have the original historical
        # fetch-call log -- spanning the migrated data's own MIN/MAX date per
        # ticker. Articles with no timestamp don't contribute a bound.
        times = [
            datetime.fromisoformat(str(a["time"]).replace("Z", "+00:00"))
            for a in articles if a.get("time")
        ]
        if times:
            cache.record_fetch(ticker, min(times).date().isoformat(), max(times).date().isoformat())

        print(f"  {ticker}: {len(articles)} articles")

    print(f"Migrated {total} articles from {path}")
    return total


def migrate_sentiment_scores(path=SENTIMENT_CACHE_JSON):
    if not os.path.exists(path):
        print(f"  {path} not found, skipping")
        return 0

    with open(path, "r") as handle:
        payload = json.load(handle)

    cache = SentimentCache()
    scores = payload.get("scores", {})
    for article_id, score in scores.items():
        cache.set(article_id, LEGACY_MODEL_ID, score)
    cache.save()

    print(f"Migrated {len(scores)} sentiment scores from {path} (model_id={LEGACY_MODEL_ID!r})")
    return len(scores)


def migrate_price_bars(path=PRICE_CACHE_JSON):
    if not os.path.exists(path):
        print(f"  {path} not found, skipping")
        return 0

    with open(path, "r") as handle:
        payload = json.load(handle)

    conn = database.connect()
    total = 0
    for ticker, ticker_entry in payload.get("tickers", {}).items():
        rows = []
        for window in ticker_entry.get("windows", []):
            for date_str, bar in window.get("bars", {}).items():
                rows.append((ticker, date_str, bar.get("open"), bar.get("close")))

        if not rows:
            continue

        conn.executemany(
            "INSERT OR REPLACE INTO price_bars (ticker, date, open, close) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        # Multiple overlapping windows can repeat the same date -- report the
        # deduplicated count actually sitting in the table now, not len(rows).
        stored = conn.execute("SELECT COUNT(*) AS n FROM price_bars WHERE ticker = ?", (ticker,)).fetchone()["n"]
        print(f"  {ticker}: {stored} distinct price bars ({len(rows)} rows across all cached windows)")
        total += stored

    print(f"Migrated price bars from {path}")
    return total


if __name__ == "__main__":
    print(f"Migrating JSON caches into {config.DATABASE_PATH} ...")
    migrate_articles()
    migrate_sentiment_scores()
    migrate_price_bars()
    print("Done. The original JSON files were not modified or deleted.")
