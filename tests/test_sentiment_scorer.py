import os
import tempfile
import unittest
from unittest.mock import patch

from pipeline.sentiment_scorer import FinBertScorer


class FinBertScorerTests(unittest.TestCase):
    def test_finbert_scores_are_reused_for_the_same_ticker_and_article(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "cache.db")

            with patch("pipeline.sentiment_scorer.AutoTokenizer") as tokenizer_cls, patch("pipeline.sentiment_scorer.AutoModelForSequenceClassification") as model_cls:
                tokenizer_cls.from_pretrained.return_value = object()
                fake_config = type("Config", (), {"id2label": {0: "positive", 1: "negative", 2: "neutral"}})()
                model_cls.from_pretrained.return_value = type("Model", (), {"eval": lambda self: None, "config": fake_config})()

                article = {"id": "article-1", "title": "Great news", "description": "Everything looks positive"}

                fake_probs = {"positive": 0.7, "negative": 0.1, "neutral": 0.2}
                scorer = FinBertScorer(cache_path=cache_path)
                with patch.object(FinBertScorer, "_score_text", return_value=fake_probs):
                    first_score = scorer.score_all([article])
                self.assertEqual(len(first_score), 1)
                self.assertAlmostEqual(first_score[0]["sentiment"], 0.6)
                self.assertEqual(first_score[0]["sentiment_probs"]["positive_prob"], 0.7)
                self.assertEqual(first_score[0]["sentiment_probs"]["negative_prob"], 0.1)
                self.assertEqual(first_score[0]["sentiment_probs"]["neutral_prob"], 0.2)

                with patch.object(FinBertScorer, "_score_text", side_effect=AssertionError("_score_text should not be called again")):
                    second_scorer = FinBertScorer(cache_path=cache_path)
                    second_score = second_scorer.score_all([article])

                self.assertEqual(second_score[0]["sentiment"], first_score[0]["sentiment"])
                self.assertEqual(second_score[0]["sentiment_probs"], first_score[0]["sentiment_probs"])


if __name__ == "__main__":
    unittest.main()
