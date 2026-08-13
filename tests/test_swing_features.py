import unittest
from unittest.mock import patch

from pipeline.swing_features import SwingFeatureBuilder


def _sma_side_effect(ticker, T, window_days, deadband=0.0):
    # Distinct sma per window so ma_ratio's arithmetic is checkable.
    smas = {10: 110.0, 20: 100.0, 50: 90.0}
    return {"sma": smas[window_days], "ratio": 0.0, "label": "up"}


class SwingFeatureBuilderTests(unittest.TestCase):
    def test_build_features_returns_all_fifteen_features(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", side_effect=_sma_side_effect), \
                patch("pipeline.price_service.get_price_macd_signal", return_value={"macd": 0.1, "signal_line": 0.05, "histogram_ratio": 0.01}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.6}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.2}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        expected_keys = {
            "momentum_5d", "momentum_10d", "momentum_20d",
            "ma_ratio_10_20", "ma_ratio_20_50",
            "macd_histogram_ratio",
            "extremes_proximity_5d", "extremes_proximity_10d", "extremes_proximity_20d",
            "volume_ratio_5d", "volume_ratio_10d", "volume_ratio_20d",
            "volatility_5d", "volatility_10d", "volatility_20d",
        }
        self.assertEqual(set(features.keys()), expected_keys)
        self.assertAlmostEqual(features["ma_ratio_10_20"], 110.0 / 100.0 - 1.0)
        self.assertAlmostEqual(features["ma_ratio_20_50"], 100.0 / 90.0 - 1.0)
        self.assertEqual(features["macd_histogram_ratio"], 0.01)
        self.assertEqual(features["extremes_proximity_5d"], 0.6)
        self.assertEqual(features["volume_ratio_5d"], 0.2)

    def test_build_features_returns_none_when_a_momentum_window_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", side_effect=[
                    {"return": 0.02, "label": "up"},
                    {"return": 0.02, "label": "up"},
                    None,  # 20d lacks enough settled history
                ]), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", side_effect=_sma_side_effect), \
                patch("pipeline.price_service.get_price_macd_signal", return_value={"histogram_ratio": 0.01}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.6}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.2}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_ma_crossover_pair_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value=None), \
                patch("pipeline.price_service.get_price_macd_signal", return_value={"histogram_ratio": 0.01}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.6}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.2}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_macd_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", side_effect=_sma_side_effect), \
                patch("pipeline.price_service.get_price_macd_signal", return_value=None), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.6}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.2}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_extremes_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", side_effect=_sma_side_effect), \
                patch("pipeline.price_service.get_price_macd_signal", return_value={"histogram_ratio": 0.01}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value=None), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.2}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_volume_ratio_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", side_effect=_sma_side_effect), \
                patch("pipeline.price_service.get_price_macd_signal", return_value={"histogram_ratio": 0.01}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.6}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value=None), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_a_volatility_window_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", side_effect=_sma_side_effect), \
                patch("pipeline.price_service.get_price_macd_signal", return_value={"histogram_ratio": 0.01}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.6}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.2}), \
                patch("pipeline.price_service.get_price_volatility_signal", side_effect=[
                    {"volatility": 0.01}, {"volatility": 0.012}, None,
                ]):
            features = SwingFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)


if __name__ == "__main__":
    unittest.main()
