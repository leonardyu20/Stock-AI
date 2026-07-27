"""
Stage B: FinBERT sentiment scoring, with caching.

Install once:
  pip install transformers torch --break-system-packages
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

import config
from .caches import SentimentCache


class FinBertScorer:
    """Loads FinBERT once and scores text; delegates all caching to SentimentCache.

    Scores are cached by (article_id, model_id) rather than article_id alone,
    so fine-tuning or swapping the base checkpoint doesn't silently return a
    stale score from a different model -- see SentimentCache.
    """

    def __init__(self, cache_path=config.CACHE_PATH):
        print("Loading FinBERT (first run downloads the model, ~400MB)...")
        model_name = "ProsusAI/finbert"
        self.model_id = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        # FinBERT's label order for ProsusAI/finbert:
        self.labels = ["positive", "negative", "neutral"]

        self.cache = SentimentCache(cache_path)

    def _score_text(self, text):
        """Returns a signed score: P(positive) - P(negative), range [-1, 1]."""
        # FinBERT truncates at 512 tokens -- title+description is short
        # enough that this rarely matters, but be aware it's happening
        # if you ever feed in full article bodies.
        inputs = self.tokenizer(text, return_tensors="pt",
                                 truncation=True, max_length=512)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        scores = dict(zip(self.labels, probs))
        return scores["positive"] - scores["negative"]

    def score_article(self, article):
        """Scores one article, using a persistent cache keyed by (article ID,
        model ID). Skips (returns None) if there's no ID or no text to score."""
        article_id = article.get("id")
        if not article_id:
            return None  # no stable key -- can't cache safely, skip

        if not config.SKIP_CACHING_FOR_TESTING:
            cached = self.cache.get(article_id, self.model_id)
            if cached is not None:
                return cached

        text = (article["title"] + ". " + article["description"]).strip()
        if not text or text == ".":
            return None  # nothing to score

        score = self._score_text(text)
        if not config.SKIP_CACHING_FOR_TESTING:
            self.cache.set(article_id, self.model_id, score)
        return score

    def score_all(self, articles):
        """Scores a list of articles, saving the cache once at the end
        (avoids hammering disk on every single article)."""
        results = []
        for a in articles:
            score = self.score_article(a)
            results.append({**a, "sentiment": score})
        if not config.SKIP_CACHING_FOR_TESTING:
            self.cache.save()
        return results
