import os
import tempfile
import unittest
from unittest.mock import patch

from pipeline.baselines import MomentumBaseline
from pipeline.signal_search import SignalSearch


class SignalSearchTests(unittest.TestCase):
    def test_run_signal_search_writes_walk_forward_folds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "signal_results.json")
            decision_dates = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                    patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
                results = SignalSearch("NVDA", decision_dates).run(
                    baseline_factory=lambda lookback_days: MomentumBaseline(lookback_days=lookback_days),
                    param_name="lookback_days",
                    param_values=[5],
                    horizon_days=1,
                    n_folds=2,
                    output_path=output_path,
                )

            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(len(results), 1)

            result = results[0]
            self.assertEqual(result["lookback_days"], 5)
            self.assertEqual(len(result["folds"]), 2)
            self.assertEqual(sum(fold["fold_size"] for fold in result["folds"]), len(decision_dates))
            # Momentum always predicts "up" (mocked) and always-up predicts "up"
            # too -- both match the mocked "up" label in every fold, so this
            # candidate shows zero edge over the baseline.
            self.assertEqual(result["mean_delta_over_always_up"], 0.0)
            self.assertEqual(result["min_delta_over_always_up"], 0.0)

    def test_signal_search_folds_are_sequential_and_cover_all_dates(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 11)]  # 10 dates
        folds = SignalSearch("NVDA", dates)._make_folds(n_folds=3)

        self.assertEqual(sum(len(fold) for fold in folds), len(dates))
        self.assertEqual([date for fold in folds for date in fold], dates)  # order preserved, no shuffling
        self.assertLessEqual(len(folds), 3)

    def test_run_with_benchmark_scores_against_relative_label(self):
        decision_dates = ["2026-06-01", "2026-06-02"]
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_relative_price_label", return_value={"label": "down", "return": -0.01}), \
                patch("pipeline.price_service.get_price_label", side_effect=AssertionError("should use the relative path")):
            results = SignalSearch("NVDA", decision_dates).run(
                baseline_factory=lambda lookback_days: MomentumBaseline(lookback_days=lookback_days),
                param_name="lookback_days",
                param_values=[5],
                horizon_days=1,
                n_folds=1,
                benchmark="QQQ",
            )

        # Momentum predicts "up" every time (mocked); the relative label is
        # "down" every time -- both the signal and always-up baseline miss
        # every sample, so this is a real assertion the benchmark path fired
        # (not a fallback to the raw-direction path, which would raise).
        self.assertEqual(results[0]["folds"][0]["success_rate"], 0.0)
        self.assertEqual(results[0]["folds"][0]["always_up_rate"], 0.0)

    def test_run_without_output_path_skips_write(self):
        decision_dates = ["2026-06-01", "2026-06-02"]
        with patch("pipeline.price_service.get_price_momentum_signal", return_value={"label": "up", "return": 0.02}), \
                patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
            results = SignalSearch("NVDA", decision_dates).run(
                baseline_factory=lambda lookback_days: MomentumBaseline(lookback_days=lookback_days),
                param_name="lookback_days",
                param_values=[3],
                horizon_days=1,
                n_folds=1,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["lookback_days"], 3)


if __name__ == "__main__":
    unittest.main()
