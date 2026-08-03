import unittest
from unittest.mock import patch

from pipeline.baselines import (
    AlwaysUpBaseline,
    BaselineEvaluator,
    MomentumBaseline,
    RandomBaseline,
    RsiContrarianBaseline,
    RsiMomentumBaseline,
    SmaRatioBaseline,
)


class BaselineEvaluatorTests(unittest.TestCase):
    def test_evaluate_random_baseline_reports_success_rate(self):
        with patch("pipeline.price_service.get_price_label") as price_label:
            price_label.side_effect = [
                {"label": "up", "return": 0.1},
                {"label": "down", "return": -0.1},
            ]

            baseline = RandomBaseline(rng=lambda choices: "up")
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_evaluate_price_momentum_baseline_reports_success_rate(self):
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
            momentum_signal.side_effect = [
                {"label": "up", "return": 0.02},
                {"label": "down", "return": -0.01},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "down", "return": -0.01},
            ]

            summary = BaselineEvaluator().evaluate(MomentumBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_evaluate_sma_ratio_baseline_reports_success_rate(self):
        with patch("pipeline.price_service.get_price_sma_ratio_signal") as sma_signal, patch("pipeline.price_service.get_price_label") as price_label:
            sma_signal.side_effect = [
                {"label": "up", "ratio": 0.02},
                {"label": "down", "ratio": -0.01},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "down", "return": -0.01},
            ]

            summary = BaselineEvaluator().evaluate(SmaRatioBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_rsi_contrarian_baseline_predicts_pullback_on_overbought_and_bounce_on_oversold(self):
        with patch("pipeline.price_service.get_price_rsi_signal") as rsi_signal, patch("pipeline.price_service.get_price_label") as price_label:
            rsi_signal.side_effect = [
                {"regime": "overbought", "rsi": 80.0},
                {"regime": "oversold", "rsi": 10.0},
                {"regime": "neutral", "rsi": 50.0},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "up", "return": 0.01},
                {"label": "up", "return": 0.01},
            ]

            summary = BaselineEvaluator().evaluate(
                RsiContrarianBaseline(), "NVDA", ["2026-06-03", "2026-06-04", "2026-06-05"],
            )

        # The neutral-regime day returns no prediction, so it's excluded
        # from the sample entirely, not scored as a miss.
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 2)
        self.assertEqual(summary["success_rate"], 1.0)

    def test_rsi_momentum_baseline_predicts_continuation_on_overbought_and_oversold(self):
        with patch("pipeline.price_service.get_price_rsi_signal") as rsi_signal, patch("pipeline.price_service.get_price_label") as price_label:
            rsi_signal.side_effect = [
                {"regime": "overbought", "rsi": 80.0},
                {"regime": "oversold", "rsi": 10.0},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "up", "return": 0.01},
            ]

            summary = BaselineEvaluator().evaluate(RsiMomentumBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        # RsiMomentumBaseline predicts the opposite direction of
        # RsiContrarianBaseline for the same regimes, so both mocked days miss.
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 0)
        self.assertEqual(summary["success_rate"], 0.0)

    def test_evaluate_uses_relative_label_when_benchmark_given(self):
        with patch("pipeline.price_service.get_price_label", side_effect=AssertionError("should use the relative path")), \
                patch("pipeline.price_service.get_relative_price_label") as relative_label:
            relative_label.side_effect = [
                {"label": "up", "return": 0.01},
                {"label": "down", "return": -0.02},
            ]

            baseline = AlwaysUpBaseline()
            summary = BaselineEvaluator().evaluate(
                baseline, "NVDA", ["2026-06-03", "2026-06-04"], benchmark="QQQ",
            )

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(relative_label.call_args.args[:3], ("NVDA", "QQQ", "2026-06-04"))


if __name__ == "__main__":
    unittest.main()
