import unittest
from unittest.mock import patch

import config
from pipeline.quant_dataset import QuantDatasetBuilder, resolve_phase2_split


class ResolvePhase2SplitTests(unittest.TestCase):
    def test_resolve_phase2_split_matches_locked_date_blocks(self):
        self.assertEqual(resolve_phase2_split("2015-01-01"), "train")
        self.assertEqual(resolve_phase2_split("2023-06-01"), "validation")
        self.assertEqual(resolve_phase2_split("2025-06-01"), "test")
        self.assertIsNone(resolve_phase2_split("2012-01-01"))  # before META's IPO


class _FakeFeatureBuilder:
    def __init__(self, features):
        self.features = features

    def build_features(self, ticker, decision_date, pool_tickers=None):
        return self.features


class QuantDatasetBuilderTests(unittest.TestCase):
    def test_build_example_returns_none_without_features(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder(None))

        example = builder.build_example("AAPL", "2023-06-01")

        self.assertIsNone(example)

    def test_build_example_returns_none_without_price_label(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        with patch("pipeline.price_service.get_price_label", return_value=None):
            example = builder.build_example("AAPL", "2023-06-01")

        self.assertIsNone(example)

    def test_build_example_builds_raw_direction_and_return(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        with patch("pipeline.price_service.get_price_label", return_value={
                    "label": "up", "return": 0.01, "ref_close": 100.0,
                    "future_open": 100.5, "future_close": 101.0,
                }):
            example = builder.build_example("AAPL", "2023-06-01")

        self.assertEqual(example["ticker"], "AAPL")
        self.assertEqual(example["decision_date"], "2023-06-01")
        self.assertEqual(example["split"], "validation")
        self.assertEqual(example["features"], {"momentum_1d": 0.01})
        self.assertEqual(example["label_direction"], "up")
        self.assertEqual(example["return"], 0.01)
        # No pool given -> no peer-relative columns at all.
        self.assertNotIn("label_peer_relative", example)
        self.assertNotIn("peer_relative_return", example)

    def test_build_example_computes_overnight_and_intraday_returns(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        with patch("pipeline.price_service.get_price_label", return_value={
                    "label": "up", "return": 0.01, "ref_close": 100.0,
                    "future_open": 102.0, "future_close": 101.0,
                }):
            example = builder.build_example("AAPL", "2023-06-01")

        self.assertAlmostEqual(example["overnight_return"], 102.0 / 100.0 - 1.0)
        self.assertAlmostEqual(example["intraday_return"], 101.0 / 102.0 - 1.0)

    def test_build_example_omits_overnight_intraday_when_future_open_missing(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        with patch("pipeline.price_service.get_price_label", return_value={
                    "label": "up", "return": 0.01, "ref_close": 100.0,
                    "future_open": None, "future_close": 101.0,
                }):
            example = builder.build_example("AAPL", "2023-06-01")

        # Row still gets built -- only these two columns are missing.
        self.assertIsNotNone(example)
        self.assertNotIn("overnight_return", example)
        self.assertNotIn("intraday_return", example)

    def test_build_example_computes_peer_relative_with_self_inclusive_pool_mean(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        def side_effect(ticker, T, horizon_days=1, deadband=None):
            returns = {"AAPL": 0.05, "MSFT": 0.01, "NVDA": -0.03}
            return {"label": "up", "return": returns[ticker], "ref_close": 100.0}

        with patch("pipeline.price_service.get_price_label", side_effect=side_effect):
            example = builder.build_example("AAPL", "2023-06-01", pool_tickers=["AAPL", "MSFT", "NVDA"])

        pool_mean = (0.05 + 0.01 - 0.03) / 3  # includes AAPL itself -- decision A
        expected = 0.05 - pool_mean
        self.assertAlmostEqual(example["peer_relative_return"], expected)
        self.assertGreater(abs(expected), config.PEER_RELATIVE_DEADBAND)
        self.assertEqual(example["label_peer_relative"], "up")

    def test_build_example_peer_relative_skips_pool_tickers_with_no_signal(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        def side_effect(ticker, T, horizon_days=1, deadband=None):
            if ticker == "NVDA":
                return None
            returns = {"AAPL": 0.05, "MSFT": 0.01}
            return {"label": "up", "return": returns[ticker], "ref_close": 100.0}

        with patch("pipeline.price_service.get_price_label", side_effect=side_effect):
            example = builder.build_example("AAPL", "2023-06-01", pool_tickers=["AAPL", "MSFT", "NVDA"])

        pool_mean = (0.05 + 0.01) / 2  # NVDA excluded, not averaged in as 0.0
        self.assertAlmostEqual(example["peer_relative_return"], 0.05 - pool_mean)

    def test_build_example_peer_relative_flat_within_deadband(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        def side_effect(ticker, T, horizon_days=1, deadband=None):
            # AAPL sits almost exactly at the pool mean -> tiny peer-relative return.
            returns = {"AAPL": 0.0100, "MSFT": 0.0099, "NVDA": 0.0101}
            return {"label": "up", "return": returns[ticker], "ref_close": 100.0}

        with patch("pipeline.price_service.get_price_label", side_effect=side_effect):
            example = builder.build_example("AAPL", "2023-06-01", pool_tickers=["AAPL", "MSFT", "NVDA"])

        self.assertLess(abs(example["peer_relative_return"]), config.PEER_RELATIVE_DEADBAND)
        self.assertEqual(example["label_peer_relative"], "flat")

    def test_build_many_skips_missing_examples(self):
        builder = QuantDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_1d": 0.01}))

        with patch("pipeline.price_service.get_price_label", side_effect=[
                    {"label": "up", "return": 0.01, "ref_close": 100.0},
                    None,
                ]):
            examples = builder.build_many(["AAPL"], ["2023-06-01", "2023-06-02"])

        self.assertEqual(len(examples), 1)


if __name__ == "__main__":
    unittest.main()
