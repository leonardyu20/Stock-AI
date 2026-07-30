"""
Stage B: FinBERT sentiment scoring, with caching.

Install once:
  pip install transformers torch --break-system-packages
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

import config
from .sentiment_cache import SentimentCache


class FinBertScorer:
    """Loads FinBERT once and scores text; delegates all caching to SentimentCache.

    Scores are cached by (article_id, model_id) rather than article_id alone,
    so fine-tuning or swapping the base checkpoint doesn't silently return a
    stale score from a different model -- see SentimentCache.
    """

    def __init__(self, model_name="ProsusAI/finbert", cache_path=config.CACHE_PATH):
        print(f"Loading {model_name} (first run downloads the model)...")
        self.model_id = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        # Read the model's own id2label rather than assume an order -- a
        # fixed ["positive", "negative", "neutral"] list only happened to
        # work for ProsusAI/finbert; it broke the moment a second checkpoint
        # (e.g. models/finbert-finetuned-sentiment) needed to share this code.
        self.labels = [self.model.config.id2label[i].lower() for i in range(len(self.model.config.id2label))]

        self.cache = SentimentCache(cache_path)

    def _score_text(self, text):
        """Returns the full class-probability distribution, e.g.
        {"positive": 0.7, "negative": 0.1, "neutral": 0.2}."""
        # FinBERT truncates at 512 tokens -- title+description is short
        # enough that this rarely matters, but be aware it's happening
        # if you ever feed in full article bodies.
        inputs = self.tokenizer(text, return_tensors="pt",
                                 truncation=True, max_length=512)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        return dict(zip(self.labels, probs))

    def score_article(self, article):
        """Scores one article, using a persistent cache keyed by (article ID,
        model ID). Returns a dict {"score", "positive_prob", "negative_prob",
        "neutral_prob"}, or None if there's no ID or no text to score.

        "score" is the collapsed P(positive) - P(negative) scalar, kept
        alongside the full distribution since most of the pipeline (the live
        DirectionClassifier, dispersion/recency-weighting) only needs a
        single signed number.
        """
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

        probs = self._score_text(text)
        result = {
            "score": probs["positive"] - probs["negative"],
            "positive_prob": probs["positive"],
            "negative_prob": probs["negative"],
            "neutral_prob": probs["neutral"],
        }
        if not config.SKIP_CACHING_FOR_TESTING:
            self.cache.set(article_id, self.model_id, **result)
        return result

    def score_all(self, articles):
        """Scores a list of articles, saving the cache once at the end
        (avoids hammering disk on every single article). Each article gets
        "sentiment" (the scalar score, for existing consumers) and
        "sentiment_probs" (the full distribution dict, or None), or both
        None if the article couldn't be scored."""
        results = []
        for a in articles:
            scored = self.score_article(a)
            if scored is None:
                results.append({**a, "sentiment": None, "sentiment_probs": None})
            else:
                results.append({**a, "sentiment": scored["score"], "sentiment_probs": scored})
        if not config.SKIP_CACHING_FOR_TESTING:
            self.cache.save()
        return results
