import unittest
from unittest.mock import patch

from pipeline.long_horizon_features import LongHorizonFeatureBuilder


class LongHorizonFeatureBuilderTests(unittest.TestCase):
    def test_build_features_returns_all_eight_features(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.05, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.03, "label": "up"}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.7}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.12}):
            features = LongHorizonFeatureBuilder().build_features("AAPL", "2026-06-03")

        expected_keys = {
            "momentum_63d", "momentum_126d", "momentum_252d",
            "sma_ratio_200d",
            "extremes_proximity_252d",
            "volatility_63d", "volatility_126d", "volatility_252d",
        }
        self.assertEqual(set(features.keys()), expected_keys)
        self.assertEqual(features["extremes_proximity_252d"], 0.7)
        self.assertEqual(features["sma_ratio_200d"], 0.03)

    def test_build_features_returns_none_when_a_momentum_window_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", side_effect=[
                    {"return": 0.05, "label": "up"},
                    {"return": 0.05, "label": "up"},
                    None,  # 252d lacks enough settled history
                ]), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.03, "label": "up"}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.7}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.12}):
            features = LongHorizonFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_trend_filter_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.05, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value=None), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.7}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.12}):
            features = LongHorizonFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_extremes_signal_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.05, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.03, "label": "up"}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value=None), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.12}):
            features = LongHorizonFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_a_volatility_window_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.05, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.03, "label": "up"}), \
                patch("pipeline.price_service.get_price_52wk_extremes_signal", return_value={"proximity": 0.7}), \
                patch("pipeline.price_service.get_price_volatility_signal", side_effect=[
                    {"volatility": 0.1}, {"volatility": 0.12}, None,
                ]):
            features = LongHorizonFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)


if __name__ == "__main__":
    unittest.main()
