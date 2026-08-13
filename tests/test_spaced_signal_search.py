import os
import tempfile
import unittest
from unittest.mock import patch

from pipeline.baselines import MomentumBaseline
from pipeline.spaced_signal_search import SpacedSignalSearch


class SpacedSignalSearchTests(unittest.TestCase):
    def test_spaced_dates_are_non_overlapping_by_horizon(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 11)]  # 10 dates
        search = SpacedSignalSearch(["NVDA"], dates, horizon_days=3)

        self.assertEqual(search.decision_dates, ["2026-01-01", "2026-01-04", "2026-01-07", "2026-01-10"])

    def test_folds_are_sequential_and_cover_all_spaced_dates(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 31)]  # 30 dates
        search = SpacedSignalSearch(["NVDA"], dates, horizon_days=5)  # 6 spaced dates
        folds = search._make_folds(n_folds=3)

        self.assertEqual(sum(len(fold) for fold in folds), len(search.decision_dates))
        self.assertEqual([date for fold in folds for date in fold], search.decision_dates)  # order preserved

    def test_run_pools_success_and_sample_counts_across_tickers(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 3)]  # 2 spaced dates at horizon_days=1
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.08}), \
                patch("pipeline.price_service.get_price_label") as price_label:
            # NVDA hits both dates, AAPL misses both -- pooled rate should be
            # 2/4, not an average of 1.0/0.0. run() evaluates the signal
            # baseline and always-up over the same (ticker, date) pairs, in
            # the same ticker/date order, so the same 4 labels repeat twice.
            per_ticker_labels = [
                {"label": "up", "return": 0.1}, {"label": "up", "return": 0.1},      # NVDA: 2 hits
                {"label": "down", "return": -0.1}, {"label": "down", "return": -0.1},  # AAPL: 2 misses
            ]
            price_label.side_effect = per_ticker_labels + per_ticker_labels

            search = SpacedSignalSearch(["NVDA", "AAPL"], dates, horizon_days=1)
            result = search.run(
                baseline=MomentumBaseline(lookback_days=63, deadband=0.067),
                deadband=0.067,
                param_name="lookback_days",
                param_value=63,
                n_folds=1,
                min_samples_per_fold=1,
            )

        fold = result["folds"][0]
        self.assertEqual(fold["sample_count"], 4)
        self.assertEqual(fold["success_rate"], 0.5)
        self.assertEqual(result["excluded_folds"], [])

    def test_fold_below_minimum_sample_floor_is_excluded_not_reported(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 3)]
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.08}), \
                patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.1}):
            search = SpacedSignalSearch(["NVDA"], dates, horizon_days=1)
            result = search.run(
                baseline=MomentumBaseline(lookback_days=63, deadband=0.067),
                deadband=0.067,
                param_name="lookback_days",
                param_value=63,
                n_folds=1,
                min_samples_per_fold=100,  # far above the 2 samples actually available
            )

        self.assertEqual(result["folds"], [])
        self.assertNotIn("mean_delta_over_always_up", result)
        self.assertEqual(len(result["excluded_folds"]), 1)
        self.assertEqual(result["excluded_folds"][0]["sample_count"], 2)

    def test_run_writes_output_path_when_given(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "long_horizon_results.json")
            dates = ["2026-01-01"]
            with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.08}), \
                    patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.1}):
                search = SpacedSignalSearch(["NVDA"], dates, horizon_days=1)
                search.run(
                    baseline=MomentumBaseline(lookback_days=63, deadband=0.067),
                    deadband=0.067,
                    param_name="lookback_days",
                    param_value=63,
                    n_folds=1,
                    min_samples_per_fold=1,
                    output_path=output_path,
                )

            self.assertTrue(os.path.exists(output_path))


if __name__ == "__main__":
    unittest.main()
