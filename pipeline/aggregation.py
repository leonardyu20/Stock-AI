"""
Stage 2 of the sentiment pipeline: feature aggregation.
"""

import statistics

from .time_windows import build_polygon_window_bounds

# An article's recency weight halves every this many hours before the
# reference time T -- "financial news decays fast" (project_summary.md
# Section 3). Chosen to give a meaningful gradient even within the locked
# 2-day lookback window, not tuned against validation results.
RECENCY_HALF_LIFE_HOURS = 24.0


def _recency_weight(article_time, reference_dt, half_life_hours=RECENCY_HALF_LIFE_HOURS):
    """Exponential decay weight based on how long before reference_dt this
    article was published. Articles with no timestamp get full weight --
    there's no basis to discount them, and it's a rare edge case."""
    if article_time is None:
        return 1.0
    elapsed_hours = max((reference_dt - article_time).total_seconds() / 3600.0, 0.0)
    return 0.5 ** (elapsed_hours / half_life_hours)


class SentimentAggregator:
    """Stage 2: turns scored articles into a fixed-size feature vector.

    Features:
      - mean_sentiment, article_count: barebones (per project_summary.md).
      - sentiment_dispersion: population std of sentiment across the window's
        scored articles. Low dispersion (sources agreeing) is a more
        trustworthy signal than the same mean produced by wildly disagreeing
        articles.
      - recency_weighted_sentiment: mean sentiment weighted by exponential
        decay from each article's timestamp to the reference time T (see
        RECENCY_HALF_LIFE_HOURS).
    """

    def aggregate(self, scored_articles, reference_time):
        """Returns a feature dict, or None if no article had a usable score.

        reference_time: decision time T (str 'YYYY-MM-DD' or datetime) that
        recency weights are computed relative to.
        """
        usable = [a for a in scored_articles if a["sentiment"] is not None]
        if not usable:
            return None

        scores = [a["sentiment"] for a in usable]
        reference_dt = build_polygon_window_bounds(reference_time, reference_time)[1]
        weights = [_recency_weight(a.get("time"), reference_dt) for a in usable]
        weight_total = sum(weights)
        weighted_mean = (
            sum(w * s for w, s in zip(weights, scores)) / weight_total
            if weight_total
            else sum(scores) / len(scores)
        )

        return {
            "mean_sentiment": sum(scores) / len(scores),
            "article_count": len(scores),
            "sentiment_dispersion": statistics.pstdev(scores),
            "recency_weighted_sentiment": weighted_mean,
        }
