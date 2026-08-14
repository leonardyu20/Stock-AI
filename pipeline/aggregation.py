"""
Stage 2 of the sentiment pipeline: feature aggregation.
"""

import statistics

from .time_windows import build_polygon_window_bounds

# An article's recency weight halves every this many hours before the
# reference time T -- "financial news decays fast" (phase_1_summary.md
# Section 3). Chosen to give a meaningful gradient even within the locked
# 2-day lookback window, not tuned against validation results. Retained as
# the fallback for callers that don't state a lookback; recency_half_life_hours
# below derives it from the lookback instead.
RECENCY_HALF_LIFE_HOURS = 24.0

# The half-life is half the lookback window (phase_2b_summary.md Section 8
# step 3). Two reasons this specific fraction, not a tuned number:
#
#   1. It reproduces the locked 24.0 EXACTLY at the 2-day next-day window
#      (2 days x 24h x 0.5 = 24h), so no phase 1 or phase 2a result changes.
#      The fix is a generalization of the existing constant, not a new value.
#   2. It makes the weight at the far edge of the window invariant across
#      lookbacks: an article a full lookback old always weighs 0.5^2 = 0.25,
#      whatever the horizon. That matters because recency_weighted_sentiment
#      is one feature name fed to models on both tracks -- under a fixed
#      24-hour half-life it would mean "the last day of news" at next-day
#      scale and "today only, the rest crushed to ~0" at swing scale (a
#      10-day-old article in a 20-day window weighs 0.5^10 ~ 0.001), i.e.
#      the same column would silently describe different things per track.
HALF_LIFE_LOOKBACK_FRACTION = 0.5


def recency_half_life_hours(lookback_days=None):
    """Half-life in hours for a given lookback window, in days.

    Falls back to RECENCY_HALF_LIFE_HOURS when the lookback is unknown or
    non-positive -- a zero lookback would otherwise divide by zero in
    _recency_weight, and silently returning a degenerate weight is worse than
    using the documented default.
    """
    if not lookback_days or lookback_days <= 0:
        return RECENCY_HALF_LIFE_HOURS
    return lookback_days * 24.0 * HALF_LIFE_LOOKBACK_FRACTION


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
      - mean_sentiment, article_count: barebones (per phase_1_summary.md).
      - sentiment_dispersion: population std of sentiment across the window's
        scored articles. Low dispersion (sources agreeing) is a more
        trustworthy signal than the same mean produced by wildly disagreeing
        articles.
      - recency_weighted_sentiment: mean sentiment weighted by exponential
        decay from each article's timestamp to the reference time T, with a
        half-life scaled to the caller's lookback window (see
        recency_half_life_hours).
      - mean_positive_prob/mean_negative_prob/mean_neutral_prob: FinBERT's
        raw 3-way distribution, averaged across the window. NOTE:
        mean_sentiment == mean_positive_prob - mean_negative_prob EXACTLY (by
        linearity of the mean, not just correlated) -- these two are kept
        for completeness/inspection but are redundant with mean_sentiment
        and should not both be fed to a model alongside it.
      - mean_confidence: mean per-article max(positive, negative, neutral)
        probability -- how peaked each article's classification was,
        independent of which class won. This is the genuinely new signal
        mean_sentiment can't see: a 0.9/0.05/0.05 split and a barely-decided
        0.5/0.45/0.05 split produce the same mean_sentiment contribution but
        very different confidence.

    A Polygon-native sentiment feature (mean_polygon_sentiment, from
    Polygon's per-article `insights` field) was tried and reverted: Polygon
    only started generating `insights` around mid-2024, so the locked
    training block (all of 2023) has zero coverage -- there's nothing for a
    classifier to learn from, and evaluating it would mean reaching into the
    sealed test block early. Not viable under the current date-block split;
    worth revisiting once enough time passes for full-block coverage.
    """

    def aggregate(self, scored_articles, reference_time, lookback_days=None):
        """Returns a feature dict, or None if no article had a usable score.

        reference_time: decision time T (str 'YYYY-MM-DD' or datetime) that
        recency weights are computed relative to.

        lookback_days: the window the caller gathered articles over, used to
        scale the recency half-life (recency_half_life_hours). Deliberately a
        per-call argument rather than a constructor one: GridSearchRunner
        mutates config.LOOKBACK_DAYS mid-run (pipeline/grid_search.py) while a
        DatasetBuilder holds one aggregator for its whole lifetime, so a
        half-life fixed at construction would keep the pre-sweep value and
        silently desync from the window actually being aggregated -- the same
        stale-copy trap config.py's own module docstring warns about. Omitting
        it falls back to RECENCY_HALF_LIFE_HOURS.
        """
        usable = [a for a in scored_articles if a["sentiment"] is not None]
        if not usable:
            return None

        scores = [a["sentiment"] for a in usable]
        reference_dt = build_polygon_window_bounds(reference_time, reference_time)[1]
        half_life = recency_half_life_hours(lookback_days)
        weights = [_recency_weight(a.get("time"), reference_dt, half_life_hours=half_life) for a in usable]
        weight_total = sum(weights)
        weighted_mean = (
            sum(w * s for w, s in zip(weights, scores)) / weight_total
            if weight_total
            else sum(scores) / len(scores)
        )

        prob_articles = [a["sentiment_probs"] for a in usable if a.get("sentiment_probs") is not None]
        if prob_articles:
            mean_positive_prob = statistics.mean(p["positive_prob"] for p in prob_articles)
            mean_negative_prob = statistics.mean(p["negative_prob"] for p in prob_articles)
            mean_neutral_prob = statistics.mean(p["neutral_prob"] for p in prob_articles)
            mean_confidence = statistics.mean(
                max(p["positive_prob"], p["negative_prob"], p["neutral_prob"]) for p in prob_articles
            )
        else:
            mean_positive_prob = mean_negative_prob = mean_neutral_prob = mean_confidence = None

        return {
            "mean_sentiment": sum(scores) / len(scores),
            "article_count": len(scores),
            "sentiment_dispersion": statistics.pstdev(scores),
            "recency_weighted_sentiment": weighted_mean,
            "mean_positive_prob": mean_positive_prob,
            "mean_negative_prob": mean_negative_prob,
            "mean_neutral_prob": mean_neutral_prob,
            "mean_confidence": mean_confidence,
        }
