"""
Hyperparameter (lookback/horizon window) search, kept separate from
pipeline_runner.py: a different scale of orchestration (sweeping many
parameter combinations across folds) with its own, larger set of concerns
(fold construction, baseline-relative ranking, result serialization).
"""

import json
import statistics

import config
from .baselines import AlwaysUpBaseline, BaselineEvaluator
from .evaluation import PredictionEvaluator
from .news_client import PolygonNewsClient
from .pipeline_runner import BacktestRunner, SentimentPipeline
from .sentiment_scorer import FinBertScorer


class GridSearchRunner:
    """Sweeps lookback/horizon values for one ticker/date-set, using
    sequential walk-forward folds rather than one pooled backtest number.

    DirectionClassifier is a fixed rule, not a fitted model, so there's
    nothing to "train" fold-by-fold in the usual walk-forward sense. What
    folds guard against here is different: picking a (lookback, horizon)
    that happens to fit one period's idiosyncratic price path when evaluated
    as a single flat number against a whole grid -- exactly the
    multiple-comparisons risk phase_1_summary.md Section 9 warns about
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

    def run(self, lookback_values=None, horizon_values=None, n_folds=5, output_path="data/results/grid_search_results.json"):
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
