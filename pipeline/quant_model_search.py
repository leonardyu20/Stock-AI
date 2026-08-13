"""
Walk-forward evaluation harness for the main quant model (phase_2_summary.md
Section 8, step 5). Fits one given model against one given target column at
a time (decision C) -- looping over multiple targets/models is the calling
script's job (scripts/train_quant_model.py), not this harness's.

Operates directly on QuantDatasetBuilder's pre-built rows (decision B), not
by dynamically re-fetching per date the way SignalSearch/BaselineEvaluator
do -- model fitting needs feature vectors already extracted, and this also
sidesteps a real gap: BaselineEvaluator's `benchmark` param only knows how
to compare against one external ticker, not our pool's self-inclusive mean,
so it can't evaluate label_peer_relative at all. Reading everything
(features, labels, baseline inputs) from the same rows keeps every
comparison on the exact same dataset.

Embargo is horizon-driven, not lookback-driven (guardrail 1,
phase_2_summary.md Section 9): the last `embargo_days` dates immediately
before a fold are excluded from that fold's training set, because a
training sample's *label* -- not its feature lookback -- is what can spill
across the boundary. Built in from the start (decision A) so this harness
is already correct when the swing/long-horizon tracks reuse it, rather than
retrofitted the way SignalSearch's fold logic was left for next-day only.
"""

import json
import math
import random
import statistics

from .evaluation import PredictionEvaluator

LABEL_TO_INT = {"up": 1, "down": 0}


class RandomRowBaseline:
    def __init__(self, rng=None):
        self.rng = rng or random.choice

    def predict(self, row):
        return self.rng(["up", "down"])


class AlwaysUpRowBaseline:
    def predict(self, row):
        return "up"


class MomentumRowBaseline:
    """Reads the row's own momentum_10d feature -- the same window already
    used for relative_momentum_10d -- rather than re-fetching via
    price_service, so it's evaluated on the exact same rows as the model
    and every other baseline (decision F)."""

    def __init__(self, feature_key="momentum_10d", deadband=0.0):
        self.feature_key = feature_key
        self.deadband = deadband

    def predict(self, row):
        value = row["features"].get(self.feature_key)
        if value is None:
            return None
        if abs(value) < self.deadband:
            return "flat"
        return "up" if value > 0 else "down"


class QuantModelSearch:
    def __init__(self, rows):
        self._train_rows = [r for r in rows if r["split"] == "train"]
        self._validation_rows = [r for r in rows if r["split"] == "validation"]
        self._all_dates = sorted({r["decision_date"] for r in self._train_rows + self._validation_rows})
        self._validation_dates = sorted({r["decision_date"] for r in self._validation_rows})

    def _make_validation_folds(self, n_folds):
        """Splits validation dates into n_folds sequential, contiguous,
        near-equal-size chunks, preserving chronological order -- mirrors
        SignalSearch._make_folds exactly."""
        dates = self._validation_dates
        fold_count = max(1, min(n_folds, len(dates)))
        folds = [[] for _ in range(fold_count)]
        for index, date in enumerate(dates):
            folds[index * fold_count // len(dates)].append(date)
        return [fold for fold in folds if fold]

    def _embargo_cutoff(self, fold_start, embargo_days):
        """The last date eligible for training before this fold, per
        guardrail 1: excludes the embargo_days dates immediately preceding
        the fold, not just everything strictly before it."""
        fold_start_index = self._all_dates.index(fold_start)
        cutoff_index = max(0, fold_start_index - embargo_days)
        return self._all_dates[cutoff_index]

    def run(self, feature_keys, target_column, target_type, model, baselines=None, n_folds=5, embargo_days=1, min_samples_per_fold=1, output_path=None):
        """Evaluates one (target_column, model) pair across expanding-window
        walk-forward folds within the validation block.

        target_type: "classification" (target_column holds "up"/"down"/
        "flat" strings; "flat" rows are dropped, same binary-task convention
        as train_classifiers.py) or "regression" (target_column holds a
        continuous return).

        embargo_days: should equal the horizon_days used to build these
        rows' labels (decision A) -- defaults to 1 for the next-day track's
        rows; swing/long-horizon reusing this harness must pass their own
        horizon here, not the default.

        min_samples_per_fold: guardrail 8's minimum-sample floor, checked
        against each fold's *distinct decision-date count*, not its raw
        row count -- for a pooled multi-ticker dataset, same-date rows
        aren't independent samples (they share market-wide movement,
        which is exactly why peer-relative labels exist at all; for
        peer-relative specifically, deviations across the pool are also
        constrained to sum to zero each date). A fold's true sample size
        is how many distinct dates it covers, not tickers x dates -- a
        real gap caught via an end-to-end long-horizon run whose "20-row"
        floor was quietly clearing on folds with as few as 1-3 distinct
        dates. A fold below it is excluded from the reported result and
        flagged, not silently averaged in. Defaults to 1 (no real floor),
        same pattern as embargo_days: next-day's folds always cover
        100+ distinct dates, so no floor is needed there, but long-
        horizon/swing callers reusing this harness must pass their own
        floor explicitly (e.g. 20, matching SpacedSignalSearch's), not
        rely on this default.

        baselines: row-based baselines (predict(row) -> label or None),
        only meaningful for classification targets -- ignored for
        regression, which has no comparable "baseline accuracy" concept.
        """
        if target_type not in ("classification", "regression"):
            raise ValueError(f"Unknown target_type: {target_type!r}")

        folds = self._make_validation_folds(n_folds)
        baselines = baselines or []
        cumulative_pool = list(self._train_rows)

        fold_details = []
        excluded_folds = []
        for fold_dates in folds:
            fold_date_set = set(fold_dates)
            fold_rows = [r for r in self._validation_rows if r["decision_date"] in fold_date_set and target_column in r]
            cutoff_date = self._embargo_cutoff(fold_dates[0], embargo_days)
            train_rows = [r for r in cumulative_pool if r["decision_date"] < cutoff_date and target_column in r]

            fold_metric = None
            if target_type == "classification":
                fold_metric = self._evaluate_classification_fold(train_rows, fold_rows, feature_keys, target_column, model, baselines)
            elif train_rows and fold_rows:
                fold_metric = self._evaluate_regression_fold(train_rows, fold_rows, feature_keys, target_column, model)

            if fold_metric is not None:
                fold_metric["fold_size"] = len(fold_rows)
                if fold_metric["decision_date_count"] < min_samples_per_fold:
                    excluded_folds.append({
                        "fold_size": fold_metric["fold_size"],
                        "sample_count": fold_metric["sample_count"],
                        "decision_date_count": fold_metric["decision_date_count"],
                        "reason": f"below minimum sample floor ({min_samples_per_fold} distinct dates)",
                    })
                else:
                    fold_details.append(fold_metric)

            # Roll forward: this fold's rows join the training pool for the next one.
            cumulative_pool += [r for r in self._validation_rows if r["decision_date"] in fold_date_set]

        result = self._summarize(target_column, target_type, fold_details)
        result["excluded_folds"] = excluded_folds
        if output_path:
            with open(output_path, "w") as handle:
                json.dump(result, handle, indent=2)
        return result

    def _evaluate_classification_fold(self, train_rows, fold_rows, feature_keys, target_column, model, baselines):
        train_usable = [r for r in train_rows if r[target_column] in LABEL_TO_INT]
        test_usable = [r for r in fold_rows if r[target_column] in LABEL_TO_INT]
        if not train_usable or not test_usable:
            return None

        X_train = [[r["features"][key] for key in feature_keys] for r in train_usable]
        y_train = [LABEL_TO_INT[r[target_column]] for r in train_usable]
        X_test = [[r["features"][key] for key in feature_keys] for r in test_usable]

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        model_comparisons = [
            PredictionEvaluator.compare("up" if prediction == 1 else "down", row[target_column])
            for prediction, row in zip(predictions, test_usable)
        ]
        model_summary = PredictionEvaluator.summarize(model_comparisons)

        baseline_accuracies = {}
        for baseline in baselines:
            comparisons = []
            for row in test_usable:
                prediction = baseline.predict(row)
                if prediction is None:
                    continue
                comparisons.append(PredictionEvaluator.compare(prediction, row[target_column]))
            baseline_accuracies[type(baseline).__name__] = PredictionEvaluator.summarize(comparisons)["success_rate"]

        always_up_rate = baseline_accuracies.get("AlwaysUpRowBaseline", 0.0)
        return {
            "sample_count": model_summary["total"],
            "decision_date_count": len({r["decision_date"] for r in test_usable}),
            "model_accuracy": model_summary["success_rate"],
            "baseline_accuracies": baseline_accuracies,
            "delta_over_always_up": model_summary["success_rate"] - always_up_rate,
        }

    def _evaluate_regression_fold(self, train_rows, fold_rows, feature_keys, target_column, model):
        X_train = [[r["features"][key] for key in feature_keys] for r in train_rows]
        y_train = [r[target_column] for r in train_rows]
        X_test = [[r["features"][key] for key in feature_keys] for r in fold_rows]
        y_test = [r[target_column] for r in fold_rows]

        model.fit(X_train, y_train)
        # Cast to plain Python float at the source, not just the final
        # result -- some regressors (XGBRegressor) predict numpy.float32,
        # which propagates through statistics.correlation's output and
        # isn't JSON-serializable (unlike numpy.float64, which happens to
        # subclass Python's own float and serializes fine by accident).
        predictions = [float(p) for p in model.predict(X_test)]

        rmse = math.sqrt(sum((p - a) ** 2 for p, a in zip(predictions, y_test)) / len(y_test))
        try:
            information_coefficient = statistics.correlation(predictions, y_test)
            if math.isnan(information_coefficient):
                # statistics.correlation doesn't always raise StatisticsError
                # for a degenerate (near-zero-variance) input -- e.g. a
                # strongly regularized model predicting an effectively
                # constant value produces NaN via floating-point division
                # instead. Caught explicitly, not just via the except below,
                # since an uncaught NaN silently poisons every aggregate
                # (statistics.mean([nan, ...]) is nan) without ever raising.
                information_coefficient = None
        except statistics.StatisticsError:
            # Degenerate fold (e.g. exactly-constant predictions) -- some
            # variance-zero cases do raise this instead of returning NaN.
            information_coefficient = None

        return {
            "sample_count": len(y_test),
            "decision_date_count": len({r["decision_date"] for r in fold_rows}),
            "rmse": rmse,
            "information_coefficient": information_coefficient,
        }

    def _summarize(self, target_column, target_type, fold_details):
        result = {
            "target_column": target_column,
            "target_type": target_type,
            "folds": fold_details,
        }
        if not fold_details:
            return result

        if target_type == "classification":
            deltas = [f["delta_over_always_up"] for f in fold_details]
            result["mean_delta_over_always_up"] = statistics.mean(deltas)
            result["min_delta_over_always_up"] = min(deltas)
        else:
            rmses = [f["rmse"] for f in fold_details]
            ics = [f["information_coefficient"] for f in fold_details if f["information_coefficient"] is not None]
            result["mean_rmse"] = statistics.mean(rmses)
            if ics:
                result["mean_information_coefficient"] = statistics.mean(ics)
                result["min_information_coefficient"] = min(ics)

        return result
