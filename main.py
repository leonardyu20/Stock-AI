"""
Fetch news from Polygon.io and score each article with FinBERT.

Pipeline:
  Polygon news API --> FinBERT sentiment --> cached scores keyed by article ID

Install once:
  pip install requests transformers torch --break-system-packages

Run:
  python polygon_finbert.py
"""

import random
import requests
import json
import os
from datetime import datetime, time, timedelta, timezone
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

from prices import MARKET_CLOSE, MARKET_TZ, PRICE_CACHE_PATH, get_price_label, get_price_momentum_signal, warm_price_cache

# ----------------------------- CONFIG -------------------------------------
STOCK = "AAPL"
WINDOW_START = "2023-01-01"
WINDOW_END = "2023-4-30"
POLYGON_KEY = "n03_AfJWuwFV0gmpfCmgTghXuL8Kn3wT"

CACHE_PATH = "finbert_score_cache.json"   # persists across reruns
ARTICLE_CACHE_PATH = "article_cache.json"
RUN_MODE = "multi"  # "single" or "multi"
RUN_GRID_SEARCH = True  # applies when RUN_MODE == "multi"
DECISION_DATE = "2024-01-10"  # used when RUN_MODE == "single"
LOOKBACK_DAYS = 5  # number of calendar days of news history to include before T
PREDICTION_HORIZON_DAYS = 6  # number of trading sessions ahead to compare
PRICE_CACHE_START_BUFFER_DAYS = 7
PRICE_CACHE_END_BUFFER_DAYS = 7
SKIP_CACHING_FOR_TESTING = False  # when True, skip article/FinBERT cache lookup and writing
RUN_BASELINES = True  # when True, run random/always-up/momentum baseline evaluations
# --------------------------------------------------------------------------


def resolve_price_cache_window(window_start, window_end, lookback_days=PRICE_CACHE_START_BUFFER_DAYS, horizon_days=PRICE_CACHE_END_BUFFER_DAYS):
    """Return a broad price window that covers the configured evaluation range."""
    start_date = datetime.strptime(window_start, "%Y-%m-%d").date()
    end_date = datetime.strptime(window_end, "%Y-%m-%d").date()
    cache_start = (start_date - timedelta(days=15 + lookback_days * 3)).isoformat()
    cache_end = (end_date + timedelta(days=horizon_days * 3 + 15)).isoformat()
    return cache_start, cache_end


def build_polygon_window_bounds(start, end):
    """Normalize window bounds to UTC datetimes, using market close for the end."""

    def _normalize(bound, end_of_day=False):
        if isinstance(bound, datetime):
            dt = bound if bound.tzinfo is not None else bound.replace(tzinfo=MARKET_TZ)
            return dt.astimezone(timezone.utc)

        if isinstance(bound, str):
            value = bound.strip()
            try:
                d = datetime.strptime(value, "%Y-%m-%d").date()
            except ValueError:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)

            clock_time = MARKET_CLOSE if end_of_day else time(0, 0)
            dt = datetime.combine(d, clock_time, tzinfo=MARKET_TZ)
            return dt.astimezone(timezone.utc)

        raise TypeError(f"Unsupported window bound type: {type(bound)}")

    return _normalize(start, end_of_day=False), _normalize(end, end_of_day=True)


def compare_prediction_to_actual(prediction, actual_label):
    """Compare a sentiment-based prediction to the realized price label."""
    normalized_prediction = (prediction or "").strip().lower()
    normalized_actual = (actual_label or "").strip().lower()

    if not normalized_actual:
        return {
            "prediction": normalized_prediction,
            "actual_label": None,
            "matched": None,
            "status": "no_price_label",
        }

    matched = normalized_prediction == normalized_actual
    return {
        "prediction": normalized_prediction,
        "actual_label": normalized_actual,
        "matched": matched,
        "status": "matched" if matched else "miss",
    }


def summarize_outcomes(outcomes):
    """Return aggregate success metrics for a list of comparison outcomes."""
    successes = sum(1 for outcome in outcomes if outcome.get("matched"))
    total = len(outcomes)
    success_rate = successes / total if total else 0.0
    return {
        "successes": successes,
        "total": total,
        "success_rate": success_rate,
    }


def resolve_decision_dates(run_mode="multi", decision_date=None, validation_dates=None):
    """Return the decision dates to evaluate for a single-T or multi-T run."""
    if run_mode == "single":
        if not decision_date:
            raise ValueError("decision_date is required when run_mode='single'")
        return [decision_date]

    if validation_dates:
        return list(validation_dates)

    if WINDOW_START and WINDOW_END:
        start_date = datetime.strptime(WINDOW_START, "%Y-%m-%d").date()
        end_date = datetime.strptime(WINDOW_END, "%Y-%m-%d").date()
        current_date = start_date
        dates = []
        while current_date <= end_date:
            dates.append(current_date.strftime("%Y-%m-%d"))
            current_date += timedelta(days=1)
        return dates

    return []


def resolve_news_window(start_date, lookback_days=LOOKBACK_DAYS):
    """Return a start date for the news window based on the configured lookback."""
    if isinstance(start_date, datetime):
        base_date = start_date.date()
    elif isinstance(start_date, str):
        base_date = datetime.strptime(start_date, "%Y-%m-%d").date()
    else:
        raise TypeError(f"Unsupported date type: {type(start_date)}")

    current_date = base_date - timedelta(days=max(0, lookback_days))

    return datetime.combine(current_date, time(0, 0), tzinfo=MARKET_TZ).astimezone(timezone.utc)


def _load_json_cache(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _save_json_cache(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def _cache_key(ticker, window_start, window_end):
    return f"{ticker}:{window_start}:{window_end}"


def _window_cache_key(window_start, window_end):
    return f"{window_start}:{window_end}"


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


# ---------- Stage A: fetch articles from Polygon --------------------------
def fetch_polygon_articles(ticker, start, end, api_key, limit=1000, cache_path=ARTICLE_CACHE_PATH, run_mode=None):
    """Returns a list of dicts: id, time (datetime), title, description."""
    resolved_run_mode = run_mode or RUN_MODE

    if SKIP_CACHING_FOR_TESTING:
        print(f"  Testing mode: skipping article cache lookup and write for {ticker} {start}..{end}")
    else:
        cache = _load_json_cache(cache_path)
        if resolved_run_mode == "multi":
            cached_articles = _get_cached_articles_for_window(cache, ticker, start, end)
            if cached_articles is not None:
                print(f"  Using cached articles for {ticker} {start}..{end}")
                return cached_articles

    cache = _load_json_cache(cache_path) if not SKIP_CACHING_FOR_TESTING else {}

    if resolved_run_mode == "multi" and not SKIP_CACHING_FOR_TESTING:
        normalized_cache = _normalize_article_cache_payload(cache)
        ticker_cache = normalized_cache.get("articles", {}).get(ticker, {})
        article_entries = ticker_cache.get("by_id", {})
        if not article_entries:
            print(f"  No cached article data for {ticker} {start}..{end}; skipping live Polygon API call in multi mode")
            return []

    start_dt, end_dt = build_polygon_window_bounds(start, end)
    r = requests.get(
        "https://api.polygon.io/v2/reference/news",
        params={
            "ticker": ticker,
            "published_utc.gte": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "published_utc.lte": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": limit,
            "apiKey": api_key,
        }, timeout=30)
    r.raise_for_status()
    results = r.json().get("results", [])

    articles = []
    for item in results:
        t = None
        if item.get("published_utc"):
            t = datetime.fromisoformat(item["published_utc"].replace("Z", "+00:00"))
        articles.append({
            "id": item.get("id"),          # Polygon's stable article ID -- our cache key
            "time": t,
            "title": item.get("title", "") or "",
            "description": item.get("description", "") or "",
        })

    if not SKIP_CACHING_FOR_TESTING:
        normalized_cache = _normalize_article_cache_payload(cache)
        ticker_entry = normalized_cache["articles"].setdefault(ticker, {"by_id": {}})

        for article in articles:
            article_payload = _serialize_article(article)
            article_id = article_payload.get("id") or f"article-{ticker}-{len(ticker_entry['by_id'])}"
            article_payload["id"] = article_id
            ticker_entry["by_id"][article_id] = article_payload

        _save_json_cache(cache_path, normalized_cache)
    return articles


# ---------- Stage B: FinBERT scoring, with caching -------------------------
class FinBertScorer:
    """Loads FinBERT once, scores text, caches results by article ID on disk."""

    def __init__(self, cache_path=CACHE_PATH):
        print("Loading FinBERT (first run downloads the model, ~400MB)...")
        model_name = "ProsusAI/finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        # FinBERT's label order for ProsusAI/finbert:
        self.labels = ["positive", "negative", "neutral"]

        self.cache_path = cache_path
        self.cache = {}
        self.ticker_cache = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                    payload = json.load(f)
                self._load_cache_payload(payload)
            except (json.JSONDecodeError, OSError):
                self.cache = {}
                self.ticker_cache = {}

    def _load_cache_payload(self, payload):
        if isinstance(payload, dict):
            if "scores" in payload and isinstance(payload["scores"], dict):
                self.cache = payload["scores"]
            elif payload and all(isinstance(value, (int, float)) for value in payload.values()):
                self.cache = payload
            else:
                self.cache = {}
                for key, value in payload.items():
                    if isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict) and "id" in item and "sentiment" in item:
                                self.cache[item["id"]] = item["sentiment"]
                    elif isinstance(value, dict) and "id" in value and "sentiment" in value:
                        self.cache[value["id"]] = value["sentiment"]

            ticker_payload = payload.get("tickers") if isinstance(payload, dict) else None
            if isinstance(ticker_payload, dict):
                self.ticker_cache = ticker_payload
            elif isinstance(payload, dict):
                self.ticker_cache = {}
                for key, value in payload.items():
                    if isinstance(value, list):
                        self.ticker_cache[key] = {
                            item["id"]: item["sentiment"] for item in value if isinstance(item, dict) and "id" in item and "sentiment" in item
                        }

    def _save_cache(self):
        with open(self.cache_path, "w") as f:
            json.dump({"version": 2, "scores": self.cache, "tickers": self.ticker_cache}, f)

    def _score_text(self, text):
        """Returns a signed score: P(positive) - P(negative), range [-1, 1]."""
        # FinBERT truncates at 512 tokens -- title+description is short
        # enough that this rarely matters, but be aware it's happening
        # if you ever feed in full article bodies.
        inputs = self.tokenizer(text, return_tensors="pt",
                                 truncation=True, max_length=512)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        scores = dict(zip(self.labels, probs))
        return scores["positive"] - scores["negative"]

    def score_article(self, article, ticker=None):
        """Scores one article, using a persistent cache keyed by Polygon article ID.
        Skips (returns None) if there's no ID or no text to score."""
        article_id = article.get("id")
        if not article_id:
            return None  # no stable key -- can't cache safely, skip

        if not SKIP_CACHING_FOR_TESTING:
            if article_id in self.cache:
                return self.cache[article_id]

            ticker_scores = self.ticker_cache.get(ticker, {}) if ticker else {}
            if ticker_scores and article_id in ticker_scores:
                return ticker_scores[article_id]

        text = (article["title"] + ". " + article["description"]).strip()
        if not text or text == ".":
            return None  # nothing to score

        score = self._score_text(text)
        if not SKIP_CACHING_FOR_TESTING:
            self.cache[article_id] = score
            if ticker:
                self.ticker_cache[ticker] = dict(self.ticker_cache.get(ticker, {}))
                self.ticker_cache[ticker][article_id] = score
        return score

    def score_all(self, articles, ticker=None):
        """Scores a list of articles, saving the cache once at the end
        (avoids hammering disk on every single article)."""
        results = []
        for a in articles:
            score = self.score_article(a, ticker=ticker)
            results.append({**a, "sentiment": score})
        if not SKIP_CACHING_FOR_TESTING:
            self._save_cache()
        return results


# ---------- Stage C: put it together ---------------------------------------
def evaluate_random_baseline(ticker, decision_dates, horizon_days=PREDICTION_HORIZON_DAYS, rng=None):
    """Run a random-up/down baseline across multiple decision dates and report aggregate success rate."""
    if rng is None:
        rng = random.choice

    return evaluate_directional_baseline(
        ticker,
        decision_dates,
        prediction_resolver=lambda *_: rng(["up", "down"]),
        horizon_days=horizon_days,
    )


def evaluate_price_momentum_baseline(ticker, decision_dates, horizon_days=PREDICTION_HORIZON_DAYS):
    """Run a momentum baseline across multiple decision dates and report aggregate success rate."""
    return evaluate_directional_baseline(
        ticker,
        decision_dates,
        prediction_resolver=lambda current_ticker, current_date: _resolve_momentum_prediction(current_ticker, current_date),
        horizon_days=horizon_days,
    )


def evaluate_always_up_baseline(ticker, decision_dates, horizon_days=PREDICTION_HORIZON_DAYS):
    """Run a deterministic always-up baseline across multiple decision dates and report aggregate success rate."""
    return evaluate_directional_baseline(
        ticker,
        decision_dates,
        prediction_resolver=lambda *_: "up",
        horizon_days=horizon_days,
    )


def _resolve_momentum_prediction(ticker, decision_date):
    signal = get_price_momentum_signal(ticker, decision_date, lookback_days=LOOKBACK_DAYS)
    if signal is None:
        return None
    return signal["label"]


def evaluate_directional_baseline(ticker, decision_dates, prediction_resolver, horizon_days=PREDICTION_HORIZON_DAYS):
    """Run a directional baseline where prediction_resolver returns up/down or None."""
    success_count = 0
    sample_count = 0
    for decision_date in decision_dates:
        prediction = prediction_resolver(ticker, decision_date)
        if prediction is None:
            continue

        price_info = get_price_label(ticker, decision_date, horizon_days=horizon_days)
        if price_info is None:
            continue

        comparison = compare_prediction_to_actual(prediction, price_info["label"])
        sample_count += 1
        if comparison.get("matched"):
            success_count += 1

    success_rate = (success_count / sample_count) if sample_count else 0.0
    return {
        "sample_count": sample_count,
        "success_count": success_count,
        "success_rate": success_rate,
    }


def run_baseline_evaluations(ticker, decision_dates, horizon_days=PREDICTION_HORIZON_DAYS):
    """Run and print all baseline evaluations for the current decision-date set."""
    if not decision_dates:
        print("\nSkipping baselines: no decision dates were resolved.")
        return

    random_summary = evaluate_random_baseline(
        ticker,
        decision_dates,
        horizon_days=horizon_days,
    )
    always_up_summary = evaluate_always_up_baseline(
        ticker,
        decision_dates,
        horizon_days=horizon_days,
    )
    momentum_summary = evaluate_price_momentum_baseline(
        ticker,
        decision_dates,
        horizon_days=horizon_days,
    )

    print("\nBaseline evaluation summary:")
    print(
        f"  Random (50/50)      : {random_summary['success_rate']:.2%} "
        f"({random_summary['success_count']}/{random_summary['sample_count']})"
    )
    print(
        f"  Always up           : {always_up_summary['success_rate']:.2%} "
        f"({always_up_summary['success_count']}/{always_up_summary['sample_count']})"
    )
    print(
        f"  Momentum            : {momentum_summary['success_rate']:.2%} "
        f"({momentum_summary['success_count']}/{momentum_summary['sample_count']})"
    )


def maybe_run_baselines(ticker, decision_dates, horizon_days=PREDICTION_HORIZON_DAYS):
    """Run configured baseline suite if enabled."""
    if RUN_BASELINES:
        run_baseline_evaluations(
            ticker,
            decision_dates,
            horizon_days=horizon_days,
        )
    else:
        print("\nBaseline evaluations are disabled (RUN_BASELINES=False).")


def run_single_window(ticker, window_end, scorer, horizon_days=PREDICTION_HORIZON_DAYS):
    """Run the single-window sentiment pipeline for one decision date."""
    print(f"\n=== Evaluating {ticker} at {window_end} ===")
    news_window_start = resolve_news_window(window_end, lookback_days=LOOKBACK_DAYS)
    articles = fetch_polygon_articles(ticker, news_window_start, window_end, POLYGON_KEY)
    print(f"  {len(articles)} articles returned")

    latest_article_time = max((a["time"] for a in articles if a.get("time") is not None), default=None)
    if latest_article_time is not None and RUN_MODE == "single":
        print(f"  Most recent article timestamp: {latest_article_time.isoformat()}")

    scored = scorer.score_all(articles, ticker=ticker)

    if RUN_MODE == "single":
        print("\nScored articles (sentiment: -1 = very negative, +1 = very positive):")
    skipped = 0
    for a in scored:
        if a["sentiment"] is None:
            skipped += 1
            continue
        t = a["time"].isoformat() if a["time"] else "NO TIME"
        if RUN_MODE == "single":
            print(f"  [{a['sentiment']:+.3f}] {t}  {a['title'][:80]}")

    if skipped:
        print(f"\n  ({skipped} articles skipped -- missing ID or empty text)")

    scores = [a["sentiment"] for a in scored if a["sentiment"] is not None]
    if not scores:
        return None

    mean_sentiment = sum(scores) / len(scores)
    prediction = "up" if mean_sentiment > 0 else "down"
    print(f"\nMean sentiment across window: {mean_sentiment:+.3f}")
    print(f"Barebones prediction: {prediction.upper()}")

    price_info = get_price_label(ticker, window_end, horizon_days=horizon_days)
    if price_info is None:
        print(f"Could not fetch price label for {ticker} at {window_end}")
        return None

    actual_label = price_info["label"]
    comparison = compare_prediction_to_actual(prediction, actual_label)
    print(
        f"Reference close on {price_info['ref_date']} "
        f"({price_info['T']}): {price_info['ref_close']:.2f}"
    )
    print(
        f"Future close on {price_info['future_date']}: {price_info['future_close']:.2f}"
    )
    print(
        f"Actual move label: {actual_label.upper()} "
        f"(return={price_info['return']:+.4f})"
    )
    print(
        f"Prediction vs actual: {comparison['status'].upper()}"
    )
    return comparison


def run_window_evaluations(ticker, decision_dates, scorer, horizon_days=PREDICTION_HORIZON_DAYS):
    """Evaluate a list of decision dates with a shared scorer instance."""
    outcomes = []
    for decision_date in decision_dates:
        outcome = run_single_window(ticker, decision_date, scorer, horizon_days=horizon_days)
        if outcome is not None:
            outcomes.append(outcome)
    return outcomes


def run_grid_search_evaluation(ticker, decision_dates, lookback_values=None, horizon_values=None, output_path="grid_search_results.json", run_mode="multi"):
    """Run a grid search across lookback and horizon values and save a readable JSON report."""
    if lookback_values is None:
        lookback_values = list(range(1, 8))
    if horizon_values is None:
        horizon_values = list(range(1, 8))

    results = []
    scorer = FinBertScorer()

    for lookback_days in lookback_values:
        for prediction_horizon_days in horizon_values:
            global LOOKBACK_DAYS, PREDICTION_HORIZON_DAYS
            LOOKBACK_DAYS = lookback_days
            PREDICTION_HORIZON_DAYS = prediction_horizon_days

            outcomes = run_window_evaluations(
                ticker,
                decision_dates,
                scorer,
                horizon_days=prediction_horizon_days,
            )
            summary = summarize_outcomes(outcomes)

            momentum_summary = None
            if run_mode == "multi":
                momentum_summary = evaluate_price_momentum_baseline(
                    ticker,
                    decision_dates,
                    horizon_days=prediction_horizon_days,
                )

            results.append({
                "lookback_days": lookback_days,
                "prediction_horizon_days": prediction_horizon_days,
                "successes": summary["successes"],
                "total": summary["total"],
                "success_rate": summary["success_rate"],
                "momentum_baseline_successes": momentum_summary["success_count"] if momentum_summary is not None else None,
                "momentum_baseline_total": momentum_summary["sample_count"] if momentum_summary is not None else None,
                "momentum_baseline_success_rate": momentum_summary["success_rate"] if momentum_summary is not None else None,
            })

    with open(output_path, "w") as handle:
        json.dump(results, handle, indent=2)

    return results


def run_multi_window_evaluation(ticker, decision_dates, horizon_days=PREDICTION_HORIZON_DAYS):
    """Evaluate all decision dates using the configured lookback/horizon (no grid search)."""
    scorer = FinBertScorer()
    outcomes = run_window_evaluations(ticker, decision_dates, scorer, horizon_days=horizon_days)
    summary = summarize_outcomes(outcomes)
    print(
        f"\nCompleted multi-window evaluation with LOOKBACK_DAYS={LOOKBACK_DAYS}, "
        f"PREDICTION_HORIZON_DAYS={horizon_days}."
    )
    print(f"Win rate: {summary['success_rate']:.2%} ({summary['successes']}/{summary['total']})")
    return outcomes


def main(run_mode=RUN_MODE, decision_date=DECISION_DATE, validation_dates=None):
    start_dt, end_dt = build_polygon_window_bounds(WINDOW_START, WINDOW_END)
    print(f"Fetching Polygon articles for {STOCK}, {WINDOW_START}..{WINDOW_END}")
    print(f"  Window bounds: {start_dt.isoformat()} -> {end_dt.isoformat()}")

    price_cache_start, price_cache_end = resolve_price_cache_window(WINDOW_START, WINDOW_END)
    print(f"Priming yfinance price cache for {STOCK}, {price_cache_start}..{price_cache_end} -> {PRICE_CACHE_PATH}")
    warm_price_cache(STOCK, price_cache_start, price_cache_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = resolve_decision_dates(
        run_mode=run_mode,
        decision_date=decision_date,
        validation_dates=validation_dates,
    )

    if run_mode == "single":
        scorer = FinBertScorer()
        results = run_window_evaluations(
            STOCK,
            decision_dates,
            scorer,
            horizon_days=PREDICTION_HORIZON_DAYS,
        )

        if results:
            summary = summarize_outcomes(results)
            print(f"\nCompleted single-T evaluation for {decision_dates[0]}.")
            print(
                f"Single-run win rate: {summary['success_rate']:.2%} "
                f"({summary['successes']}/{summary['total']})"
            )
        else:
            print("\nNo validation samples were evaluated.")

        maybe_run_baselines(
            STOCK,
            decision_dates,
            horizon_days=PREDICTION_HORIZON_DAYS,
        )
        return

    if RUN_GRID_SEARCH:
        output_path = "grid_search_results.json"
        print(f"Running grid search over lookback and horizon values -> {output_path}")
        run_grid_search_evaluation(
            STOCK,
            decision_dates=decision_dates,
            lookback_values=list(range(1, 8)),
            horizon_values=list(range(1, 8)),
            output_path=output_path,
            run_mode=run_mode,
        )
        print(f"Grid search results written to {output_path}")
    else:
        print(
            f"Running multi-window evaluation without grid search "
            f"(LOOKBACK_DAYS={LOOKBACK_DAYS}, PREDICTION_HORIZON_DAYS={PREDICTION_HORIZON_DAYS})"
        )
        run_multi_window_evaluation(
            STOCK,
            decision_dates=decision_dates,
            horizon_days=PREDICTION_HORIZON_DAYS,
        )

    maybe_run_baselines(
        STOCK,
        decision_dates,
        horizon_days=PREDICTION_HORIZON_DAYS,
    )


if __name__ == "__main__":
    main()