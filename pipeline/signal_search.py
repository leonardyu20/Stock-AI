"""
Generic walk-forward search over a single hyperparameter of a price-only
signal rule -- ranks candidates by delta over the always-up baseline across
sequential folds, mirroring GridSearchRunner's discipline (project_summary.md
Section 9: prefer stable-but-mediocre over spectacular-but-fragile).

Generalized out of the first rule-based signal search (momentum) once a
second signal (SMA-ratio) needed identical fold/ranking machinery and
differed only in which Baseline class is swept -- callers supply a
`baseline_factory(param_value)` and the values to sweep.
"""

import json
import statistics

from .baselines import AlwaysUpBaseline, BaselineEvaluator


class SignalSearch:
    """Sweeps one hyperparameter of a price-only signal for one ticker/
    date-set, using sequential walk-forward folds rather than one pooled
    backtest number."""

    def __init__(self, ticker, decision_dates):
        self.ticker = ticker
        self.decision_dates = sorted(decision_dates)

    def _make_folds(self, n_folds):
        """Splits self.decision_dates into n_folds sequential, contiguous,
        near-equal-size chunks, preserving chronological order."""
        dates = self.decision_dates
        fold_count = max(1, min(n_folds, len(dates)))
        folds = [[] for _ in range(fold_count)]
        for index, date in enumerate(dates):
            folds[index * fold_count // len(dates)].append(date)
        return [fold for fold in folds if fold]

    def run(self, baseline_factory, param_name, param_values, horizon_days=1, n_folds=5, output_path=None, benchmark=None):
        """baseline_factory(param_value) must return a Baseline (predict(ticker,
        decision_date) -> label or None). param_name is the key each result
        row is tagged with (e.g. "lookback_days", "window_days").

        benchmark: if given, both the signal and the always-up baseline are
        scored against the relative-return label (sign(stock_return -
        benchmark_return), config.RELATIVE_RETURN_DEADBAND) instead of raw
        direction -- see BaselineEvaluator.evaluate. Nets out shared market
        drift, which is what makes "always predict up" a strong baseline to
        begin with (project_summary.md Section 8)."""
        folds = self._make_folds(n_folds)
        evaluator = BaselineEvaluator()
        always_up = AlwaysUpBaseline()

        results = []
        for param_value in param_values:
            baseline = baseline_factory(param_value)

            fold_details = []
            deltas = []
            for fold_dates in folds:
                signal_summary = evaluator.evaluate(baseline, self.ticker, fold_dates, horizon_days=horizon_days, benchmark=benchmark)
                always_up_summary = evaluator.evaluate(always_up, self.ticker, fold_dates, horizon_days=horizon_days, benchmark=benchmark)
                delta = signal_summary["success_rate"] - always_up_summary["success_rate"]
                deltas.append(delta)

                fold_details.append({
                    "fold_size": len(fold_dates),
                    "sample_count": signal_summary["sample_count"],
                    "success_rate": signal_summary["success_rate"],
                    "always_up_rate": always_up_summary["success_rate"],
                    "delta_over_always_up": delta,
                })

            results.append({
                param_name: param_value,
                "mean_delta_over_always_up": statistics.mean(deltas),
                "min_delta_over_always_up": min(deltas),
                "folds": fold_details,
            })

        # Best worst-case fold first, tie-broken by average fold performance.
        results.sort(key=lambda r: (r["min_delta_over_always_up"], r["mean_delta_over_always_up"]), reverse=True)

        if output_path:
            with open(output_path, "w") as handle:
                json.dump(results, handle, indent=2)

        return results
