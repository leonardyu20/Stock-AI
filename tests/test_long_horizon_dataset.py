import unittest
from unittest.mock import patch

import config
from pipeline.long_horizon_dataset import LongHorizonDatasetBuilder, resolve_phase2_split


class ResolvePhase2SplitTests(unittest.TestCase):
    def test_resolve_phase2_split_matches_locked_date_blocks(self):
        self.assertEqual(resolve_phase2_split("2015-01-01"), "train")
        self.assertEqual(resolve_phase2_split("2023-06-01"), "validation")
        self.assertEqual(resolve_phase2_split("2025-06-01"), "test")
        self.assertIsNone(resolve_phase2_split("2012-01-01"))  # before META's IPO


class _FakeFeatureBuilder:
    def __init__(self, features):
        self.features = features

    def build_features(self, ticker, decision_date):
        return self.features


class LongHorizonDatasetBuilderTests(unittest.TestCase):
    def test_build_example_returns_none_without_features(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder(None))

        example = builder.build_example("AAPL", "2023-06-01", horizon_days=63)

        self.assertIsNone(example)

    def test_build_example_returns_none_without_price_label(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))

        with patch("pipeline.price_service.get_price_label", return_value=None):
            example = builder.build_example("AAPL", "2023-06-01", horizon_days=63)

        self.assertIsNone(example)

    def test_build_example_uses_horizon_matched_deadband_for_the_raw_label(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))

        with patch("pipeline.price_service.get_price_label") as price_label:
            price_label.return_value = {"label": "up", "return": 0.05, "ref_close": 100.0}
            example = builder.build_example("AAPL", "2023-06-01", horizon_days=63)

        price_label.assert_called_once_with("AAPL", "2023-06-01", horizon_days=63, deadband=config.LONG_HORIZON_DEADBAND[63])
        self.assertEqual(example["ticker"], "AAPL")
        self.assertEqual(example["horizon_days"], 63)
        self.assertEqual(example["split"], "validation")
        self.assertEqual(example["features"], {"momentum_63d": 0.05})
        self.assertEqual(example["label_direction"], "up")
        self.assertEqual(example["return"], 0.05)
        self.assertNotIn("label_peer_relative", example)
        self.assertNotIn("peer_relative_return", example)
        self.assertNotIn("overnight_return", example)  # never built for long-horizon

    def test_build_example_computes_peer_relative_with_self_inclusive_pool_mean(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))

        def side_effect(ticker, T, horizon_days=63, deadband=None):
            returns = {"AAPL": 0.20, "MSFT": 0.05, "NVDA": -0.10}
            return {"label": "up", "return": returns[ticker], "ref_close": 100.0}

        with patch("pipeline.price_service.get_price_label", side_effect=side_effect):
            example = builder.build_example("AAPL", "2023-06-01", horizon_days=63, pool_tickers=["AAPL", "MSFT", "NVDA"])

        pool_mean = (0.20 + 0.05 - 0.10) / 3  # includes AAPL itself
        expected = 0.20 - pool_mean
        self.assertAlmostEqual(example["peer_relative_return"], expected)
        self.assertGreater(abs(expected), config.LONG_HORIZON_PEER_RELATIVE_DEADBAND[63])
        self.assertEqual(example["label_peer_relative"], "up")

    def test_build_example_peer_relative_skips_pool_tickers_with_no_signal(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))

        def side_effect(ticker, T, horizon_days=63, deadband=None):
            if ticker == "NVDA":
                return None
            returns = {"AAPL": 0.20, "MSFT": 0.05}
            return {"label": "up", "return": returns[ticker], "ref_close": 100.0}

        with patch("pipeline.price_service.get_price_label", side_effect=side_effect):
            example = builder.build_example("AAPL", "2023-06-01", horizon_days=63, pool_tickers=["AAPL", "MSFT", "NVDA"])

        pool_mean = (0.20 + 0.05) / 2  # NVDA excluded, not averaged in as 0.0
        self.assertAlmostEqual(example["peer_relative_return"], 0.20 - pool_mean)

    def test_build_example_peer_relative_flat_within_horizon_matched_deadband(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))

        def side_effect(ticker, T, horizon_days=63, deadband=None):
            # AAPL sits almost exactly at the pool mean -> tiny peer-relative return.
            returns = {"AAPL": 0.0500, "MSFT": 0.0499, "NVDA": 0.0501}
            return {"label": "up", "return": returns[ticker], "ref_close": 100.0}

        with patch("pipeline.price_service.get_price_label", side_effect=side_effect):
            example = builder.build_example("AAPL", "2023-06-01", horizon_days=63, pool_tickers=["AAPL", "MSFT", "NVDA"])

        self.assertLess(abs(example["peer_relative_return"]), config.LONG_HORIZON_PEER_RELATIVE_DEADBAND[63])
        self.assertEqual(example["label_peer_relative"], "flat")

    def test_build_many_uses_non_overlapping_horizon_spaced_dates(self):
        # Real bug caught via an end-to-end run, not a mocked test: without
        # spacing, adjacent daily rows for the same ticker have labels
        # overlapping ~98% of a 252-day window, inflating an ML model's
        # apparent skill (session notes). Pins down that build_many only
        # ever calls get_price_label on the horizon-spaced subset -- here,
        # every other date, not all four.
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))
        dates = ["2023-06-01", "2023-06-02", "2023-06-03", "2023-06-04"]

        with patch.dict(config.LONG_HORIZON_DEADBAND, {2: 0.05}), \
                patch.dict(config.LONG_HORIZON_PEER_RELATIVE_DEADBAND, {2: 0.05}), \
                patch("pipeline.price_service.get_price_label") as price_label:
            price_label.return_value = {"label": "up", "return": 0.05, "ref_close": 100.0}
            builder.build_many(["AAPL"], dates, horizon_days=2)

        called_dates = [call.args[1] for call in price_label.call_args_list]
        self.assertEqual(called_dates, ["2023-06-01", "2023-06-03"])  # every other date, not all four

    def test_build_many_skips_missing_examples(self):
        builder = LongHorizonDatasetBuilder(feature_builder=_FakeFeatureBuilder({"momentum_63d": 0.05}))
        dates = ["2023-06-01", "2023-06-02", "2023-06-03", "2023-06-04"]  # spaced (horizon_days=2) -> 2 dates

        with patch.dict(config.LONG_HORIZON_DEADBAND, {2: 0.05}), \
                patch.dict(config.LONG_HORIZON_PEER_RELATIVE_DEADBAND, {2: 0.05}), \
                patch("pipeline.price_service.get_price_label", side_effect=[
                    {"label": "up", "return": 0.05, "ref_close": 100.0},
                    None,
                ]):
            examples = builder.build_many(["AAPL"], dates, horizon_days=2)

        self.assertEqual(len(examples), 1)


if __name__ == "__main__":
    unittest.main()
