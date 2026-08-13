import unittest
from unittest.mock import patch

from pipeline.technical_dataset import TechnicalDatasetBuilder
from pipeline.technical_features import TechnicalFeatureBuilder


class TechnicalFeatureBuilderTests(unittest.TestCase):
    def test_build_features_combines_all_three_signals(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}):
            features = TechnicalFeatureBuilder().build_features("NVDA", "2026-06-03")

        self.assertEqual(features, {"momentum_return": 0.02, "sma_ratio": 0.01, "rsi": 75.0})

    def test_build_features_none_when_any_signal_is_unavailable(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value=None), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}):
            features = TechnicalFeatureBuilder().build_features("NVDA", "2026-06-03")

        self.assertIsNone(features)


class TechnicalDatasetBuilderTests(unittest.TestCase):
    def test_build_example_pairs_features_with_realized_label(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}), \
                patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.015}):
            example = TechnicalDatasetBuilder().build_example("NVDA", "2026-06-03", horizon_days=1)

        self.assertEqual(example["ticker"], "NVDA")
        self.assertEqual(example["decision_date"], "2026-06-03")
        self.assertEqual(example["features"], {"momentum_return": 0.02, "sma_ratio": 0.01, "rsi": 75.0})
        self.assertEqual(example["label"], "up")
        self.assertEqual(example["actual_return"], 0.015)

    def test_build_example_returns_none_without_features(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value=None), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}):
            example = TechnicalDatasetBuilder().build_example("NVDA", "2026-06-03", horizon_days=1)

        self.assertIsNone(example)

    def test_build_example_returns_none_without_price_label(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}), \
                patch("pipeline.price_service.get_price_label", return_value=None):
            example = TechnicalDatasetBuilder().build_example("NVDA", "2026-06-03", horizon_days=1)

        self.assertIsNone(example)

    def test_build_example_uses_relative_label_when_benchmark_given(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}), \
                patch("pipeline.price_service.get_price_label", side_effect=AssertionError("should use the relative path")), \
                patch("pipeline.price_service.get_relative_price_label", return_value={"label": "down", "return": -0.005}):
            example = TechnicalDatasetBuilder().build_example("NVDA", "2026-06-03", horizon_days=1, benchmark="QQQ")

        self.assertEqual(example["label"], "down")

    def test_build_many_skips_missing_examples(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"label": "up", "ratio": 0.01}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"regime": "overbought", "rsi": 75.0}), \
                patch("pipeline.price_service.get_price_label", side_effect=[{"label": "up", "return": 0.01}, None]):
            examples = TechnicalDatasetBuilder().build_many("NVDA", ["2026-06-03", "2026-06-04"], horizon_days=1)

        self.assertEqual(len(examples), 1)


if __name__ == "__main__":
    unittest.main()
