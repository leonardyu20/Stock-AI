"""
Wires the pipeline stages together and runs them for one or many decision
dates. Hyperparameter search (GridSearchRunner) is a different scale/purpose
of orchestration and lives in grid_search.py instead.
"""

import config
from .dedup import dedupe_articles
from .relevance import filter_relevant_articles
from .evaluation import PredictionEvaluator
from .aggregation import SentimentAggregator
from .classifiers import DirectionClassifier
from .price_service import PriceLabelService
from .time_windows import resolve_news_window


class SentimentPipeline:
    """Runs the full Stage A->B->C flow for one decision date: fetch articles,
    score them, aggregate a feature vector, classify a direction, and compare
    it to the realized price move.

    Each stage is a swappable collaborator -- e.g. dropping in an XGBoost
    classifier later only means passing a different `classifier`.
    """

    def __init__(self, scorer, news_client, aggregator=None, classifier=None, price_service=None):
        self.scorer = scorer
        self.news_client = news_client
        self.aggregator = aggregator or SentimentAggregator()
        self.classifier = classifier or DirectionClassifier()
        self.price_service = price_service or PriceLabelService()

    def run(self, ticker, window_end, horizon_days=config.PREDICTION_HORIZON_DAYS):
        """Run the pipeline for one decision date. Returns a comparison dict, or
        None if there weren't enough scored articles or no price label exists."""
        print(f"\n=== Evaluating {ticker} at {window_end} ===")
        news_window_start = resolve_news_window(window_end, lookback_days=config.LOOKBACK_DAYS)
        articles = self.news_client.fetch(ticker, news_window_start, window_end)
        articles = dedupe_articles(articles)
        articles = filter_relevant_articles(articles, ticker)
        print(f"  {len(articles)} articles returned")

        latest_article_time = max((a["time"] for a in articles if a.get("time") is not None), default=None)
        if latest_article_time is not None and config.RUN_MODE == "single":
            print(f"  Most recent article timestamp: {latest_article_time.isoformat()}")

        scored = self.scorer.score_all(articles)

        if config.RUN_MODE == "single":
            print("\nScored articles (sentiment: -1 = very negative, +1 = very positive):")
        skipped = 0
        for a in scored:
            if a["sentiment"] is None:
                skipped += 1
                continue
            t = a["time"].isoformat() if a["time"] else "NO TIME"
            if config.RUN_MODE == "single":
                print(f"  [{a['sentiment']:+.3f}] {t}  {a['title'][:80]}")

        if skipped:
            print(f"\n  ({skipped} articles skipped -- missing ID or empty text)")

        features = self.aggregator.aggregate(scored, window_end, lookback_days=config.LOOKBACK_DAYS)
        if features is None:
            return None

        prediction = self.classifier.predict(features)
        print(f"\nMean sentiment across window: {features['mean_sentiment']:+.3f}")
        print(f"Barebones prediction: {prediction.upper()}")

        price_info = self.price_service.get_label(ticker, window_end, horizon_days=horizon_days)
        if price_info is None:
            print(f"Could not fetch price label for {ticker} at {window_end}")
            return None

        actual_label = price_info["label"]
        comparison = PredictionEvaluator.compare(prediction, actual_label)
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


class BacktestRunner:
    """Evaluates a SentimentPipeline across many decision dates."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def run_many(self, ticker, decision_dates, horizon_days=config.PREDICTION_HORIZON_DAYS):
        outcomes = []
        for decision_date in decision_dates:
            outcome = self.pipeline.run(ticker, decision_date, horizon_days=horizon_days)
            if outcome is not None:
                outcomes.append(outcome)
        return outcomes

    def run_many_and_summarize(self, ticker, decision_dates, horizon_days=config.PREDICTION_HORIZON_DAYS):
        """Evaluate all decision dates and print a win-rate summary."""
        outcomes = self.run_many(ticker, decision_dates, horizon_days=horizon_days)
        summary = PredictionEvaluator.summarize(outcomes)
        print(
            f"\nCompleted multi-window evaluation with LOOKBACK_DAYS={config.LOOKBACK_DAYS}, "
            f"PREDICTION_HORIZON_DAYS={horizon_days}."
        )
        print(f"Win rate: {summary['success_rate']:.2%} ({summary['successes']}/{summary['total']})")
        return outcomes
