"""
Tests for architecture B's gated evaluation.

The thing worth guarding here is the abstention fallacy: a filter that
declines its hard cases will look good against a baseline that was forced to
answer them. These assert that baselines are scored on the SAME traded subset
as the gated model, that coverage is reported, and that the gate's own
contribution is visible rather than folded into a headline number.
"""

import unittest

from pipeline.gated_model_search import GatedModelSearch, SentimentSignGate


class FakeModel:
    """Predicts a fixed sequence of 1/0 (up/down), ignoring the features."""

    def __init__(self, predictions):
        self.predictions = predictions

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.predictions[:len(X)]


class AlwaysUpRowBaseline:
    def predict(self, row):
        return "up"


def _row(date, label, sentiment, split="validation"):
    return {
        "ticker": "AAPL",
        "decision_date": date,
        "split": split,
        "features": {"momentum_10d": 0.01},
        "label_direction": label,
        "sentiment_features": None if sentiment is None else {"mean_sentiment": sentiment},
        "has_sentiment": sentiment is not None,
    }


class SentimentSignGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = SentimentSignGate()

    def test_agreement_passes_through(self):
        self.assertTrue(self.gate.allows("up", _row("d", "up", 0.4)))
        self.assertTrue(self.gate.allows("down", _row("d", "down", -0.4)))

    def test_contradiction_abstains(self):
        self.assertFalse(self.gate.allows("up", _row("d", "up", -0.4)))
        self.assertFalse(self.gate.allows("down", _row("d", "down", 0.4)))

    def test_absent_or_zero_sentiment_passes_through(self):
        # No reading is not a contradiction -- abstaining on it would silently
        # turn the gate into a coverage filter as well as a direction filter.
        self.assertTrue(self.gate.allows("up", _row("d", "up", None)))
        self.assertTrue(self.gate.allows("up", _row("d", "up", 0.0)))


class GatedFoldEvaluationTests(unittest.TestCase):
    def _evaluate(self, rows, predictions):
        search = GatedModelSearch(rows)
        return search._evaluate_classification_fold(
            train_rows=rows, fold_rows=rows, feature_keys=["momentum_10d"],
            target_column="label_direction", model=FakeModel(predictions),
            baselines=[AlwaysUpRowBaseline()])

    def test_baselines_are_scored_on_the_traded_subset_only(self):
        # Model predicts "up" on all four. Sentiment contradicts on the two
        # rows that actually went down, so the gate abstains on exactly the
        # rows the model would have got wrong.
        rows = [
            _row("2024-01-02", "up", 0.5),
            _row("2024-01-03", "up", 0.5),
            _row("2024-01-04", "down", -0.5),
            _row("2024-01-05", "down", -0.5),
        ]
        metric = self._evaluate(rows, [1, 1, 1, 1])

        self.assertEqual(metric["sample_count"], 2)
        self.assertAlmostEqual(metric["coverage"], 0.5)
        self.assertAlmostEqual(metric["model_accuracy"], 1.0)
        # The point of the test: always-up is 1.0 on the TRADED rows (both up),
        # not 0.5 as it would be over all four. Scoring it over all four would
        # manufacture a +0.5 edge out of nothing.
        self.assertAlmostEqual(metric["baseline_accuracies"]["AlwaysUpRowBaseline"], 1.0)
        self.assertAlmostEqual(metric["delta_over_always_up"], 0.0)

    def test_ungated_accuracy_exposes_the_gates_contribution(self):
        rows = [
            _row("2024-01-02", "up", 0.5),
            _row("2024-01-03", "down", -0.5),
        ]
        metric = self._evaluate(rows, [1, 1])

        self.assertAlmostEqual(metric["model_accuracy"], 1.0)      # traded row only
        self.assertAlmostEqual(metric["ungated_accuracy"], 0.5)    # both rows
        self.assertAlmostEqual(metric["coverage"], 0.5)

    def test_distinct_date_count_reflects_traded_rows(self):
        # The sample floor must see the post-gate sample, so a gate that
        # abstains below guardrail 8's minimum gets the fold excluded.
        rows = [
            _row("2024-01-02", "up", 0.5),
            _row("2024-01-03", "up", -0.5),
            _row("2024-01-04", "up", -0.5),
        ]
        metric = self._evaluate(rows, [1, 1, 1])
        self.assertEqual(metric["decision_date_count"], 1)

    def test_fold_with_no_traded_rows_returns_none(self):
        rows = [_row("2024-01-02", "up", -0.5), _row("2024-01-03", "up", -0.5)]
        self.assertIsNone(self._evaluate(rows, [1, 1]))

    def test_gate_never_changes_the_prediction_only_removes_it(self):
        # A filter may decline a trade; it may not flip one. If this ever
        # fails, architecture B has quietly become a different mechanism.
        rows = [_row("2024-01-02", "down", -0.5), _row("2024-01-03", "up", 0.5)]
        metric = self._evaluate(rows, [0, 1])
        self.assertAlmostEqual(metric["model_accuracy"], 1.0)
        self.assertAlmostEqual(metric["coverage"], 1.0)
        self.assertAlmostEqual(metric["ungated_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
