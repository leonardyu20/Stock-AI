import math
import unittest

import numpy as np

from pipeline.quant_model_search import (
    AlwaysUpRowBaseline,
    MomentumRowBaseline,
    QuantModelSearch,
    RandomRowBaseline,
)


def _row(decision_date, split, momentum=0.0, label_direction="up", extra=None):
    row = {
        "decision_date": decision_date,
        "split": split,
        "features": {"f1": momentum, "momentum_10d": momentum},
        "label_direction": label_direction,
        "return": momentum,
    }
    if extra:
        row.update(extra)
    return row


class _FakeModel:
    """A stand-in model whose predictions are fixed in advance, so tests can
    verify QuantModelSearch's fold/embargo/comparison bookkeeping without
    needing a real fitted estimator. Records what it was last fit on."""

    def __init__(self, predictions):
        self.predictions = list(predictions)
        self.fit_X = None
        self.fit_y = None

    def fit(self, X, y):
        self.fit_X = X
        self.fit_y = y

    def predict(self, X):
        result = self.predictions[: len(X)]
        self.predictions = self.predictions[len(X):]
        return result


class RowBaselineTests(unittest.TestCase):
    def test_random_row_baseline_uses_injected_rng(self):
        baseline = RandomRowBaseline(rng=lambda choices: "up")
        self.assertEqual(baseline.predict({}), "up")

    def test_always_up_row_baseline(self):
        self.assertEqual(AlwaysUpRowBaseline().predict({}), "up")

    def test_momentum_row_baseline_reads_row_feature(self):
        baseline = MomentumRowBaseline(deadband=0.001)
        self.assertEqual(baseline.predict(_row("2020-01-01", "train", momentum=0.02)), "up")
        self.assertEqual(baseline.predict(_row("2020-01-01", "train", momentum=-0.02)), "down")
        self.assertEqual(baseline.predict(_row("2020-01-01", "train", momentum=0.0)), "flat")

    def test_momentum_row_baseline_none_when_feature_missing(self):
        baseline = MomentumRowBaseline(feature_key="missing_feature")
        self.assertIsNone(baseline.predict(_row("2020-01-01", "train")))


class EmbargoCutoffTests(unittest.TestCase):
    def test_embargo_excludes_exactly_embargo_days_dates_before_the_fold(self):
        rows = (
            [_row(f"2020-01-{d:02d}", "train") for d in range(1, 4)]
            + [_row(f"2020-02-{d:02d}", "validation") for d in range(1, 7)]
        )
        search = QuantModelSearch(rows)
        fold_start = "2020-02-04"  # 4th validation date -> overall index 6

        cutoff_1 = search._embargo_cutoff(fold_start, embargo_days=1)
        cutoff_2 = search._embargo_cutoff(fold_start, embargo_days=2)

        self.assertEqual(cutoff_1, "2020-02-03")  # excludes just 02-03
        self.assertEqual(cutoff_2, "2020-02-02")  # excludes 02-02 and 02-03

    def test_embargo_clamps_at_the_start_of_history(self):
        rows = [_row(f"2020-01-{d:02d}", "validation") for d in range(1, 4)]
        search = QuantModelSearch(rows)

        cutoff = search._embargo_cutoff("2020-01-01", embargo_days=5)

        self.assertEqual(cutoff, "2020-01-01")  # can't go before the first date


class ClassificationRunTests(unittest.TestCase):
    def test_run_reports_model_accuracy_and_baseline_deltas(self):
        train_rows = [_row(f"2020-01-{d:02d}", "train", momentum=0.01, label_direction="up") for d in range(1, 6)]
        validation_rows = [
            _row("2020-02-01", "validation", momentum=0.02, label_direction="up"),
            _row("2020-02-02", "validation", momentum=-0.02, label_direction="down"),
            _row("2020-02-03", "validation", momentum=0.03, label_direction="up"),
            _row("2020-02-04", "validation", momentum=-0.01, label_direction="up"),  # momentum wrong here
        ]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[1, 0, 1, 0])  # matches actual labels on 3/4 (wrong on 02-04)

        result = search.run(
            feature_keys=["f1"],
            target_column="label_direction",
            target_type="classification",
            model=model,
            baselines=[AlwaysUpRowBaseline(), MomentumRowBaseline(deadband=0.0)],
            n_folds=1,
            embargo_days=1,
        )

        self.assertEqual(result["target_type"], "classification")
        fold = result["folds"][0]
        self.assertEqual(fold["sample_count"], 4)
        self.assertEqual(fold["model_accuracy"], 0.75)  # 3/4 correct
        # always_up: predicts "up" every time -> correct on 3/4 (all but 02-02)
        self.assertAlmostEqual(fold["baseline_accuracies"]["AlwaysUpRowBaseline"], 0.75)
        # momentum: matches sign exactly except the deliberately-wrong 02-04 row -> 3/4
        self.assertAlmostEqual(fold["baseline_accuracies"]["MomentumRowBaseline"], 0.75)
        self.assertAlmostEqual(fold["delta_over_always_up"], 0.0)
        self.assertAlmostEqual(result["mean_delta_over_always_up"], 0.0)
        self.assertAlmostEqual(result["min_delta_over_always_up"], 0.0)

    def test_run_drops_flat_rows_from_both_train_and_test(self):
        train_rows = [
            _row("2020-01-01", "train", label_direction="up"),
            _row("2020-01-02", "train", label_direction="flat"),  # dropped
        ]
        validation_rows = [
            _row("2020-02-01", "validation", label_direction="down"),
            _row("2020-02-02", "validation", label_direction="flat"),  # dropped
        ]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[0])

        result = search.run(
            feature_keys=["f1"], target_column="label_direction", target_type="classification",
            model=model, n_folds=1, embargo_days=1,
        )

        self.assertEqual(len(model.fit_y), 1)  # only the one non-flat training row
        self.assertEqual(result["folds"][0]["sample_count"], 1)  # only the one non-flat test row

    def test_run_applies_embargo_to_the_training_set(self):
        # 5 training-block dates + 4 validation dates, single fold (n_folds=1)
        # covering all 4 validation dates -> fold start is the 1st validation
        # date. With embargo_days=2, the last 2 training-block dates should
        # be excluded from what the model is fit on.
        train_rows = [_row(f"2020-01-{d:02d}", "train") for d in range(1, 6)]
        validation_rows = [_row(f"2020-02-{d:02d}", "validation") for d in range(1, 5)]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[1, 1, 1, 1])

        search.run(
            feature_keys=["f1"], target_column="label_direction", target_type="classification",
            model=model, n_folds=1, embargo_days=2,
        )

        self.assertEqual(len(model.fit_y), 3)  # 5 training dates minus the 2 embargoed


class RegressionRunTests(unittest.TestCase):
    def test_run_computes_rmse_and_information_coefficient(self):
        train_rows = [_row(f"2020-01-{d:02d}", "train", extra={"return": 0.0}) for d in range(1, 4)]
        validation_rows = [
            _row("2020-02-01", "validation", extra={"return": 1.0}),
            _row("2020-02-02", "validation", extra={"return": 2.0}),
            _row("2020-02-03", "validation", extra={"return": 3.0}),
        ]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[2.0, 4.0, 6.0])  # perfectly correlated with actuals

        result = search.run(
            feature_keys=["f1"], target_column="return", target_type="regression",
            model=model, n_folds=1, embargo_days=1,
        )

        fold = result["folds"][0]
        expected_rmse = math.sqrt(((2 - 1) ** 2 + (4 - 2) ** 2 + (6 - 3) ** 2) / 3)
        self.assertAlmostEqual(fold["rmse"], expected_rmse)
        self.assertAlmostEqual(fold["information_coefficient"], 1.0)
        self.assertAlmostEqual(result["mean_information_coefficient"], 1.0)
        self.assertAlmostEqual(result["min_information_coefficient"], 1.0)

    def test_run_returns_plain_floats_even_when_the_model_predicts_float32(self):
        """Real bug caught via an end-to-end run with XGBRegressor, not by
        the mocked tests above: it predicts numpy.float32, which propagates
        through statistics.correlation's result and isn't JSON-serializable
        (unlike numpy.float64, which happens to subclass Python's own float
        and serializes fine by accident). json.dumps is the actual
        assertion here, not just the type check, since that's the failure
        this locks in."""
        import json

        train_rows = [_row(f"2020-01-{d:02d}", "train", extra={"return": 0.0}) for d in range(1, 4)]
        validation_rows = [
            _row("2020-02-01", "validation", extra={"return": 1.0}),
            _row("2020-02-02", "validation", extra={"return": 2.0}),
            _row("2020-02-03", "validation", extra={"return": 3.0}),
        ]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=np.array([2.0, 4.0, 6.0], dtype=np.float32))

        result = search.run(
            feature_keys=["f1"], target_column="return", target_type="regression",
            model=model, n_folds=1, embargo_days=1,
        )

        self.assertIsInstance(result["folds"][0]["information_coefficient"], float)
        self.assertIsInstance(result["folds"][0]["rmse"], float)
        json.dumps(result)  # raises TypeError if any numpy scalar slipped through

    def test_run_handles_degenerate_fold_without_crashing(self):
        # Plain Python floats: statistics.correlation raises StatisticsError
        # for a constant input, which the except clause already catches.
        train_rows = [_row(f"2020-01-{d:02d}", "train", extra={"return": 0.0}) for d in range(1, 4)]
        validation_rows = [_row(f"2020-02-{d:02d}", "validation", extra={"return": 0.0}) for d in range(1, 4)]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[0.01, 0.01, 0.01])  # constant -> correlation undefined

        result = search.run(
            feature_keys=["f1"], target_column="return", target_type="regression",
            model=model, n_folds=1, embargo_days=1,
        )

        self.assertIsNone(result["folds"][0]["information_coefficient"])
        self.assertNotIn("mean_information_coefficient", result)  # no usable folds to average

    def test_run_handles_numpy_constant_predictions_without_poisoning_the_average(self):
        # This is the failure mode a real regularized sklearn model actually
        # produces (caught via a real end-to-end run, not the mocked test
        # above): .predict() returns numpy.float64, and for a *constant*
        # numpy.float64 sequence statistics.correlation returns NaN via
        # floating-point division instead of raising StatisticsError -- an
        # uncaught NaN would silently poison statistics.mean(...) without
        # ever raising, unlike the plain-float case above.
        train_rows = [_row(f"2020-01-{d:02d}", "train", extra={"return": 0.0}) for d in range(1, 4)]
        validation_rows = [_row(f"2020-02-{d:02d}", "validation", extra={"return": 0.0}) for d in range(1, 4)]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=list(np.array([0.01, 0.01, 0.01])))

        result = search.run(
            feature_keys=["f1"], target_column="return", target_type="regression",
            model=model, n_folds=1, embargo_days=1,
        )

        self.assertIsNone(result["folds"][0]["information_coefficient"])
        self.assertNotIn("mean_information_coefficient", result)


class MinSamplesPerFoldTests(unittest.TestCase):
    def test_fold_below_minimum_sample_floor_is_excluded_not_reported(self):
        train_rows = [_row(f"2020-01-{d:02d}", "train", momentum=0.01, label_direction="up") for d in range(1, 6)]
        validation_rows = [
            _row("2020-02-01", "validation", momentum=0.02, label_direction="up"),
            _row("2020-02-02", "validation", momentum=-0.02, label_direction="down"),
        ]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[1, 0])

        result = search.run(
            feature_keys=["f1"], target_column="label_direction", target_type="classification",
            model=model, n_folds=1, embargo_days=1, min_samples_per_fold=100,
        )

        self.assertEqual(result["folds"], [])
        self.assertNotIn("mean_delta_over_always_up", result)
        self.assertEqual(len(result["excluded_folds"]), 1)
        self.assertEqual(result["excluded_folds"][0]["sample_count"], 2)

    def test_floor_checks_distinct_dates_not_raw_row_count(self):
        # Real gap caught via an end-to-end long-horizon run: a pooled
        # dataset with many tickers on the same date can clear a raw-row
        # floor while covering only a handful of genuinely independent
        # dates. 30 rows here span only 2 distinct dates (15 "tickers"
        # each) -- should be excluded at a floor of 3 despite comfortably
        # clearing a floor of 3 on row count alone.
        train_rows = [_row(f"2020-01-{d:02d}", "train", momentum=0.01, label_direction="up") for d in range(1, 6)]
        validation_rows = (
            [_row("2020-02-01", "validation", momentum=0.02, label_direction="up") for _ in range(15)]
            + [_row("2020-02-02", "validation", momentum=-0.02, label_direction="down") for _ in range(15)]
        )
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[1] * 15 + [0] * 15)

        result = search.run(
            feature_keys=["f1"], target_column="label_direction", target_type="classification",
            model=model, n_folds=1, embargo_days=1, min_samples_per_fold=3,
        )

        self.assertEqual(result["folds"], [])
        self.assertEqual(len(result["excluded_folds"]), 1)
        self.assertEqual(result["excluded_folds"][0]["sample_count"], 30)  # plenty of rows
        self.assertEqual(result["excluded_folds"][0]["decision_date_count"], 2)  # but only 2 dates

    def test_default_min_samples_per_fold_excludes_nothing(self):
        # Backward-compatible default: existing (next-day-scale) callers
        # that never pass min_samples_per_fold shouldn't have any fold
        # excluded just because this parameter now exists.
        train_rows = [_row(f"2020-01-{d:02d}", "train", momentum=0.01, label_direction="up") for d in range(1, 6)]
        validation_rows = [_row("2020-02-01", "validation", momentum=0.02, label_direction="up")]
        search = QuantModelSearch(train_rows + validation_rows)
        model = _FakeModel(predictions=[1])

        result = search.run(
            feature_keys=["f1"], target_column="label_direction", target_type="classification",
            model=model, n_folds=1, embargo_days=1,
        )

        self.assertEqual(len(result["folds"]), 1)
        self.assertEqual(result["excluded_folds"], [])


class ValidationTests(unittest.TestCase):
    def test_run_rejects_unknown_target_type(self):
        search = QuantModelSearch([_row("2020-01-01", "train")])
        with self.assertRaises(ValueError):
            search.run(feature_keys=["f1"], target_column="return", target_type="bogus", model=_FakeModel([]))


if __name__ == "__main__":
    unittest.main()
