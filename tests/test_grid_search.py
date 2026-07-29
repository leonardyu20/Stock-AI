import os
import tempfile
import unittest
from unittest.mock import patch

from pipeline.grid_search import GridSearchRunner


class GridSearchRunnerTests(unittest.TestCase):
    def test_run_grid_search_evaluation_writes_walk_forward_folds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "grid_results.json")
            decision_dates = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            with patch("pipeline.pipeline_runner.SentimentPipeline.run", return_value={"matched": True}) as mocked_run, \
                    patch("pipeline.price_service.get_price_label", return_value={"label": "up", "return": 0.01}):
                results = GridSearchRunner("NVDA", decision_dates).run(
                    lookback_values=[2],
                    horizon_values=[3],
                    n_folds=2,
                    output_path=output_path,
                )

            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(mocked_run.call_count, len(decision_dates))
            self.assertEqual(len(results), 1)

            result = results[0]
            self.assertEqual(result["lookback_days"], 2)
            self.assertEqual(result["prediction_horizon_days"], 3)
            self.assertEqual(len(result["folds"]), 2)
            self.assertEqual(sum(fold["fold_size"] for fold in result["folds"]), len(decision_dates))
            # SentimentPipeline always "matches" and always-up always predicts
            # the mocked "up" label -- both score 100% in every fold, so this
            # (lookback, horizon) combo shows zero edge over the baseline.
            self.assertEqual(result["mean_delta_over_always_up"], 0.0)
            self.assertEqual(result["min_delta_over_always_up"], 0.0)

    def test_grid_search_folds_are_sequential_and_cover_all_dates(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 11)]  # 10 dates
        folds = GridSearchRunner("NVDA", dates)._make_folds(n_folds=3)

        self.assertEqual(sum(len(fold) for fold in folds), len(dates))
        self.assertEqual([date for fold in folds for date in fold], dates)  # order preserved, no shuffling
        self.assertLessEqual(len(folds), 3)


if __name__ == "__main__":
    unittest.main()
