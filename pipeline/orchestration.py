"""
Stage C: wires the pipeline stages together and runs them across dates.
"""

import json
import statistics

import config
from .baselines import AlwaysUpBaseline, BaselineEvaluator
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
    """Sweeps lookback/horizon values for one ticker/date-set, using
    sequential walk-forward folds rather than one pooled backtest number.

    DirectionClassifier is a fixed rule, not a fitted model, so there's
    nothing to "train" fold-by-fold in the usual walk-forward sense. What
    folds guard against here is different: picking a (lookback, horizon)
    that happens to fit one period's idiosyncratic price path when evaluated
    as a single flat number against a whole grid -- exactly the
    multiple-comparisons risk project_summary.md Section 9 warns about
    ("don't grid-search jointly against a single backtest number").

    Candidates are ranked by (min_delta, mean_delta) over the always-up
    baseline, computed on the same folds/dates -- not raw accuracy. A combo
    that only ties the baseline in every fold has "won" nothing; a combo
    that wins on average but craters in one fold is a fragile pick that
    should lose to a consistently-modest one (Section 9: "prefer
    stable-but-mediocre over spectacular-but-fragile").
    """

    def __init__(self, ticker, decision_dates):
        self.ticker = ticker
        self.decision_dates = sorted(decision_dates)

    def _make_folds(self, n_folds):
        """Splits self.decision_dates into n_folds sequential, contiguous,
        near-equal-size chunks, preserving chronological order -- folds must
        stay time-ordered for "does this hold up across different periods"
        to mean anything."""
        dates = self.decision_dates
        fold_count = max(1, min(n_folds, len(dates)))
        folds = [[] for _ in range(fold_count)]
        for index, date in enumerate(dates):
            folds[index * fold_count // len(dates)].append(date)
        return [fold for fold in folds if fold]

    def run(self, lookback_values=None, horizon_values=None, n_folds=5, output_path="grid_search_results.json"):
        if lookback_values is None:
            lookback_values = [1, 2, 3, 5, 7]
        if horizon_values is None:
            horizon_values = [1, 2, 3]

        folds = self._make_folds(n_folds)
        print(
            f"Evaluating {len(lookback_values) * len(horizon_values)} (lookback, horizon) combinations "
            f"across {len(folds)} sequential folds ({[len(fold) for fold in folds]} dates per fold)"
        )

        scorer = FinBertScorer()
        news_client = PolygonNewsClient(config.POLYGON_KEY)
        runner = BacktestRunner(SentimentPipeline(scorer, news_client))
        baseline_evaluator = BaselineEvaluator()

        results = []
        for lookback_days in lookback_values:
            for prediction_horizon_days in horizon_values:
                config.LOOKBACK_DAYS = lookback_days
                config.PREDICTION_HORIZON_DAYS = prediction_horizon_days

                fold_details = []
                deltas = []
                for fold_dates in folds:
                    outcomes = runner.run_many(self.ticker, fold_dates, horizon_days=prediction_horizon_days)
                    summary = PredictionEvaluator.summarize(outcomes)

                    always_up_summary = baseline_evaluator.evaluate(
                        AlwaysUpBaseline(), self.ticker, fold_dates, horizon_days=prediction_horizon_days,
                    )
                    delta = summary["success_rate"] - always_up_summary["success_rate"]
                    deltas.append(delta)

                    fold_details.append({
                        "fold_size": len(fold_dates),
                        "successes": summary["successes"],
                        "total": summary["total"],
                        "success_rate": summary["success_rate"],
                        "always_up_rate": always_up_summary["success_rate"],
                        "delta_over_always_up": delta,
                    })

                results.append({
                    "lookback_days": lookback_days,
                    "prediction_horizon_days": prediction_horizon_days,
                    "mean_delta_over_always_up": statistics.mean(deltas),
                    "min_delta_over_always_up": min(deltas),
                    "folds": fold_details,
                })

        # Best worst-case fold first, tie-broken by average fold performance --
        # not by pooled/overall accuracy (see class docstring).
        results.sort(key=lambda r: (r["min_delta_over_always_up"], r["mean_delta_over_always_up"]), reverse=True)

        with open(output_path, "w") as handle:
            json.dump(results, handle, indent=2)

        return results
