"""
Collapses near-duplicate syndicated copies of the same story before scoring/
aggregation. Distinct from ArticleCache: that persists raw articles keyed by
Polygon ID (so exact re-fetches upsert cleanly); this filters the in-memory
list handed to the scorer/aggregator, where a story appearing under several
IDs would otherwise inflate article_count and skew mean_sentiment/
sentiment_dispersion.
"""

import re


def _normalize_title(title):
    normalized = (title or "").lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.rstrip(".…")
    return normalized


def dedupe_articles(articles):
    """Keeps the first-seen article per (publish date, normalized title),
    dropping later copies. Deliberately simple exact-match keying, not fuzzy
    matching -- see project_summary.md's dedup discussion for why."""
    seen = set()
    deduped = []
    for article in articles:
        date_key = article["time"].date() if article.get("time") else None
        key = (date_key, _normalize_title(article.get("title")))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(article)
    return deduped
