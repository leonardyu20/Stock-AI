"""
Generic on-disk JSON caches used by the data-acquisition layer.

ArticleCache persists Polygon article metadata; SentimentCache persists
FinBERT scores. Neither knows about HTTP or the model -- that's news_client.py
and sentiment_scorer.py respectively.
"""

import json
import os
from datetime import datetime, timezone

from time_windows import build_polygon_window_bounds


def _load_json_cache(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _save_json_cache(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def _serialize_article(article):
    payload = dict(article)
    if isinstance(payload.get("time"), datetime):
        payload["time"] = payload["time"].isoformat()
    return payload


def _deserialize_article(article):
    payload = dict(article)
    if isinstance(payload.get("time"), str):
        try:
            payload["time"] = datetime.fromisoformat(payload["time"].replace("Z", "+00:00"))
        except ValueError:
            payload["time"] = None
    elif isinstance(payload.get("time"), datetime) and payload["time"].tzinfo is None:
        payload["time"] = payload["time"].replace(tzinfo=timezone.utc)
    return payload


def _normalize_article_cache_payload(payload):
    if isinstance(payload, dict) and payload.get("version") == 2 and isinstance(payload.get("articles"), dict):
        return payload

    normalized = {"version": 2, "articles": {}}

    def ensure_entry(ticker):
        if ticker not in normalized["articles"]:
            normalized["articles"][ticker] = {"by_id": {}}
        return normalized["articles"][ticker]

    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "version":
                continue
            if not isinstance(value, list):
                continue

            ticker = key.split(":", 1)[0] if ":" in key else key
            entry = ensure_entry(ticker)
            for index, article in enumerate(value):
                article_payload = _serialize_article(article)
                article_id = article_payload.get("id") or f"article-{ticker}-{index}"
                article_payload["id"] = article_id
                entry["by_id"][article_id] = article_payload

    return normalized


def _get_cached_articles_for_window(cache, ticker, start, end):
    normalized_cache = _normalize_article_cache_payload(cache)
    ticker_cache = normalized_cache.get("articles", {}).get(ticker)
    if not ticker_cache:
        return None

    start_dt, end_dt = build_polygon_window_bounds(start, end)
    article_ids = list(ticker_cache.get("by_id", {}).keys())
    if not article_ids:
        return None

    articles = []
    for article_id in article_ids:
        article = ticker_cache.get("by_id", {}).get(article_id)
        if article is None:
            continue

        article_payload = _deserialize_article(article)
        article_time = article_payload.get("time")
        if article_time is None:
            articles.append(article_payload)
            continue

        if isinstance(article_time, datetime):
            parsed_time = article_time
            if parsed_time.tzinfo is None:
                parsed_time = parsed_time.replace(tzinfo=timezone.utc)
            else:
                parsed_time = parsed_time.astimezone(timezone.utc)
        else:
            try:
                parsed_time = datetime.fromisoformat(str(article_time).replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed_time.tzinfo is None:
                parsed_time = parsed_time.replace(tzinfo=timezone.utc)
            else:
                parsed_time = parsed_time.astimezone(timezone.utc)

        if start_dt <= parsed_time <= end_dt:
            articles.append({**article_payload, "time": parsed_time})

    if not articles:
        return []
    return articles


class ArticleCache:
    """Persists Polygon article metadata to disk, keyed by ticker and article ID.

    Single responsibility: answer "do I already have articles for this
    ticker+window" and store newly fetched articles -- no HTTP, no scoring.
    """

    def __init__(self, path):
        self.path = path

    def _load(self):
        return _normalize_article_cache_payload(_load_json_cache(self.path))

    def get_window(self, ticker, start, end):
        """Cached articles for `ticker` inside [start, end], or None if the
        ticker has no cached data at all (as opposed to an empty window)."""
        return _get_cached_articles_for_window(self._load(), ticker, start, end)

    def has_any(self, ticker):
        """Whether any article has ever been cached for this ticker."""
        return bool(self._load().get("articles", {}).get(ticker, {}).get("by_id"))

    def store(self, ticker, articles):
        cache = self._load()
        ticker_entry = cache["articles"].setdefault(ticker, {"by_id": {}})
        for article in articles:
            article_payload = _serialize_article(article)
            article_id = article_payload.get("id") or f"article-{ticker}-{len(ticker_entry['by_id'])}"
            article_payload["id"] = article_id
            ticker_entry["by_id"][article_id] = article_payload
        _save_json_cache(self.path, cache)


class SentimentCache:
    """Persists FinBERT sentiment scores to disk, keyed by article ID (with a
    ticker-namespaced fallback for legacy payload formats).

    Single responsibility: read/write scores by ID -- no model, no HTTP.
    """

    def __init__(self, path):
        self.path = path
        self.scores = {}
        self.ticker_scores = {}
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    payload = json.load(f)
                self._load_payload(payload)
            except (json.JSONDecodeError, OSError):
                self.scores = {}
                self.ticker_scores = {}

    def _load_payload(self, payload):
        if isinstance(payload, dict):
            if "scores" in payload and isinstance(payload["scores"], dict):
                self.scores = payload["scores"]
            elif payload and all(isinstance(value, (int, float)) for value in payload.values()):
                self.scores = payload
            else:
                self.scores = {}
                for key, value in payload.items():
                    if isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict) and "id" in item and "sentiment" in item:
                                self.scores[item["id"]] = item["sentiment"]
                    elif isinstance(value, dict) and "id" in value and "sentiment" in value:
                        self.scores[value["id"]] = value["sentiment"]

            ticker_payload = payload.get("tickers") if isinstance(payload, dict) else None
            if isinstance(ticker_payload, dict):
                self.ticker_scores = ticker_payload
            elif isinstance(payload, dict):
                self.ticker_scores = {}
                for key, value in payload.items():
                    if isinstance(value, list):
                        self.ticker_scores[key] = {
                            item["id"]: item["sentiment"] for item in value if isinstance(item, dict) and "id" in item and "sentiment" in item
                        }

    def get(self, article_id, ticker=None):
        """Returns the cached score, or None if this article hasn't been scored."""
        if article_id in self.scores:
            return self.scores[article_id]

        ticker_scores = self.ticker_scores.get(ticker, {}) if ticker else {}
        if article_id in ticker_scores:
            return ticker_scores[article_id]
        return None

    def set(self, article_id, score, ticker=None):
        self.scores[article_id] = score
        if ticker:
            self.ticker_scores[ticker] = dict(self.ticker_scores.get(ticker, {}))
            self.ticker_scores[ticker][article_id] = score

    def save(self):
        with open(self.path, "w") as f:
            json.dump({"version": 2, "scores": self.scores, "tickers": self.ticker_scores}, f)
