import unittest

from pipeline.evaluation import PredictionEvaluator


class PredictionEvaluatorTests(unittest.TestCase):
    def test_match_when_labels_are_the_same(self):
        result = PredictionEvaluator.compare("up", "up")
        self.assertTrue(result["matched"])
        self.assertEqual(result["status"], "matched")

    def test_miss_when_labels_differ(self):
        result = PredictionEvaluator.compare("up", "down")
        self.assertFalse(result["matched"])
        self.assertEqual(result["status"], "miss")

    def test_no_price_label_when_actual_is_unknown(self):
        result = PredictionEvaluator.compare("up", None)
        self.assertIsNone(result["matched"])
        self.assertEqual(result["status"], "no_price_label")


if __name__ == "__main__":
    unittest.main()
