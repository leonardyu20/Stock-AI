"""
Stage C: wires the pipeline stages together and runs them across dates.
"""

import json

import config
from .baselines import BaselineEvaluator, MomentumBaseline
from .dedup import dedupe_articles
from .evaluation import PredictionEvaluator
from .news_client import PolygonNewsClient
from .pipeline_stages import DirectionClassifier, SentimentAggregator
from .price_service import PriceLabelService
from .sentiment_scorer import FinBertScorer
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

        features = self.aggregator.aggregate(scored, window_end)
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


class GridSearchRunner:
    """Sweeps lookback/horizon values for one ticker/date-set, evaluating a
    fresh BacktestRunner for each combination, and writes a JSON report."""

    def __init__(self, ticker, decision_dates):
        self.ticker = ticker
        self.decision_dates = decision_dates

    def run(self, lookback_values=None, horizon_values=None, output_path="grid_search_results.json", run_mode="multi"):
        if lookback_values is None:
            lookback_values = list(range(1, 8))
        if horizon_values is None:
            horizon_values = list(range(1, 8))

        results = []
        scorer = FinBertScorer()
        news_client = PolygonNewsClient(config.POLYGON_KEY)
        runner = BacktestRunner(SentimentPipeline(scorer, news_client))
        baseline_evaluator = BaselineEvaluator()

        for lookback_days in lookback_values:
            for prediction_horizon_days in horizon_values:
                config.LOOKBACK_DAYS = lookback_days
                config.PREDICTION_HORIZON_DAYS = prediction_horizon_days

                outcomes = runner.run_many(
                    self.ticker,
                    self.decision_dates,
                    horizon_days=prediction_horizon_days,
                )
                summary = PredictionEvaluator.summarize(outcomes)

                momentum_summary = None
                if run_mode == "multi":
                    momentum_summary = baseline_evaluator.evaluate(
                        MomentumBaseline(),
                        self.ticker,
                        self.decision_dates,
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
