import unittest
from unittest.mock import patch

from pipeline.quant_features import QuantFeatureBuilder


class QuantFeatureBuilderTests(unittest.TestCase):
    def test_build_features_returns_all_sixteen_features_with_degenerate_pool(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.01, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"rsi": 55.0, "regime": "neutral"}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.1}):
            features = QuantFeatureBuilder().build_features("AAPL", "2026-06-03")

        expected_keys = {
            "momentum_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
            "sma_ratio_5d", "sma_ratio_10d", "sma_ratio_20d", "sma_ratio_50d",
            "rsi_7d", "rsi_14d", "rsi_21d",
            "volatility_10d", "volatility_20d",
            "volume_ratio_20d",
            "relative_momentum_10d",
        }
        self.assertEqual(set(features.keys()), expected_keys)
        # No pool given -> defaults to [ticker] alone, so relative momentum
        # against "the pool" is exactly zero by construction.
        self.assertEqual(features["relative_momentum_10d"], 0.0)

    def test_build_features_returns_none_when_a_momentum_window_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", side_effect=[
                    {"return": 0.01, "label": "up"},
                    {"return": 0.01, "label": "up"},
                    None,  # 3rd lookback (5d) lacks enough settled history
                ]), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"rsi": 55.0, "regime": "neutral"}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.1}):
            features = QuantFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_build_features_returns_none_when_volume_ratio_is_missing(self):
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"return": 0.01, "label": "up"}), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"rsi": 55.0, "regime": "neutral"}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value=None):
            features = QuantFeatureBuilder().build_features("AAPL", "2026-06-03")

        self.assertIsNone(features)

    def test_relative_momentum_pools_per_date_across_the_given_tickers(self):
        """Guardrail 14 (phase_2_summary.md Section 9): the pool average must
        be computed fresh per date, from this date's own per-ticker momentum
        -- not a precomputed/global average. This test pins down the actual
        arithmetic, which is the closest a unit test can get to verifying
        that without a second, independent date to compare against."""
        momentum_by_ticker = {"AAPL": 0.05, "MSFT": 0.01, "NVDA": -0.03}

        def momentum_side_effect(ticker, T, lookback_days=3, deadband=None):
            return {"return": momentum_by_ticker[ticker] if lookback_days == 10 else 0.0, "label": "up"}

        with patch("pipeline.price_service.get_price_momentum_signal", side_effect=momentum_side_effect), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"rsi": 55.0, "regime": "neutral"}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.1}):
            features = QuantFeatureBuilder().build_features("AAPL", "2026-06-03", pool_tickers=["AAPL", "MSFT", "NVDA"])

        pool_mean = (0.05 + 0.01 - 0.03) / 3
        self.assertAlmostEqual(features["relative_momentum_10d"], 0.05 - pool_mean)

    def test_relative_momentum_skips_pool_tickers_with_no_signal_without_treating_them_as_zero(self):
        def momentum_side_effect(ticker, T, lookback_days=3, deadband=None):
            if ticker == "NVDA":
                return None  # NVDA has no settled history for this date
            momentum_by_ticker = {"AAPL": 0.05, "MSFT": 0.01}
            return {"return": momentum_by_ticker[ticker] if lookback_days == 10 else 0.0, "label": "up"}

        with patch("pipeline.price_service.get_price_momentum_signal", side_effect=momentum_side_effect), \
                patch("pipeline.price_service.get_price_sma_ratio_signal", return_value={"ratio": 0.02, "label": "up"}), \
                patch("pipeline.price_service.get_price_rsi_signal", return_value={"rsi": 55.0, "regime": "neutral"}), \
                patch("pipeline.price_service.get_price_volatility_signal", return_value={"volatility": 0.015}), \
                patch("pipeline.price_service.get_price_volume_ratio_signal", return_value={"ratio": 0.1}):
            features = QuantFeatureBuilder().build_features("AAPL", "2026-06-03", pool_tickers=["AAPL", "MSFT", "NVDA"])

        pool_mean = (0.05 + 0.01) / 2  # NVDA excluded entirely, not averaged in as 0.0
        self.assertAlmostEqual(features["relative_momentum_10d"], 0.05 - pool_mean)


if __name__ == "__main__":
    unittest.main()
