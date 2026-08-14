"""
Phase 2b's combination layer (phase_2b_summary.md Section 2 / Section 8 step 4):
one row per (ticker, decision_date) carrying BOTH phase 2a's quant features and
phase 1's sentiment features, assembled so that architecture A
(feature-stacking) and architecture B (sentiment-as-filter) read from the same
rows rather than from two separately-built datasets.

Serves BOTH tracks (Section 8 steps 4 and 5). The swing track needs no second
implementation -- SwingDatasetBuilder takes the same call and brings its own
horizon-matched deadbands, so swing is a *configuration* of this layer, wired
by build_swing_dataset() at the bottom of this module.

WHAT IS NEW HERE, AND WHAT IS NOT. This is the only new code the phase needs:
the underlying dataset builder (QuantDatasetBuilder or SwingDatasetBuilder)
produces the price-feature half AND every label variant unchanged (delegated,
not reimplemented -- peer-relative pooling, overnight/intraday splits and
horizon-matched deadbands are subtle enough that a second copy would drift),
and the sentiment half runs phase 1's own path (fetch -> dedup -> relevance ->
score -> aggregate) in exactly that order. Only the split resolution is
overridden, onto whichever of the two phase-2b block sets applies.

TWO DESIGN DECISIONS WORTH KNOWING:

1. A row is built whenever the QUANT half exists, even if the sentiment window
   is empty; `has_sentiment` records which. Phase 1's DatasetBuilder drops
   sentiment-less dates entirely, and inheriting that here would be a quiet
   methodological error: Section 5 requires a combined model to beat the
   price-only baseline, and if the combined rows are a sentiment-filtered
   subset then the two are measured on different samples and the comparison
   means nothing. Keeping every quant row lets the evaluation restrict all
   architectures AND all baselines to one identical row set (Section 6's third
   check). In the next-day dense era this is near-formality -- ~99% of rows
   have sentiment -- but it is the formality that keeps the baselines honest.

2. Quant and sentiment features stay in SEPARATE dicts on the row.
   Architecture A wants them concatenated; architecture B wants the quant
   vector modelled with sentiment held aside as a gate. Storing them merged
   would force B to unpick A's concatenation, and storing them as two datasets
   would break the "same rows" guarantee. `stacked_features()` produces A's
   input on demand; B reads the two dicts directly.
"""

import config
from .aggregation import SentimentAggregator
from .decision_dates import phase2b_decision_dates
from .dedup import dedupe_articles
from .quant_dataset import QuantDatasetBuilder
from .relevance import filter_relevant_articles
from .swing_dataset import SwingDatasetBuilder
from .time_windows import resolve_news_window

# The sentiment features fed to a model, deliberately NOT all eight
# SentimentAggregator emits. mean_positive_prob and mean_negative_prob are
# excluded because they are EXACTLY collinear with what is already here:
# per article the three probabilities sum to 1, so {positive, negative,
# neutral} carries two degrees of freedom, and mean_sentiment ==
# mean_positive_prob - mean_negative_prob is an algebraic identity (see
# SentimentAggregator's own docstring, and the test asserting it). Keeping
# mean_sentiment + mean_neutral_prob spans the same space; adding the other
# two would hand an L1 model perfectly collinear columns, which makes the
# surviving coefficient arbitrary among them and the selection unreadable --
# the opposite of the interpretability this project keeps choosing.
SENTIMENT_FEATURE_KEYS = (
    "mean_sentiment",
    "article_count",
    "sentiment_dispersion",
    "recency_weighted_sentiment",
    "mean_neutral_prob",
    "mean_confidence",
)

# Emitted on the row for inspection, never fed to a model. See above.
COLLINEAR_SENTIMENT_KEYS = ("mean_positive_prob", "mean_negative_prob")


def resolve_phase2b_split(decision_date, date_blocks=None):
    """Which phase-2b block a decision date falls into, or None if outside all
    three. Mirrors quant_dataset.resolve_phase2_split, against 2b's own blocks
    -- phase 1's and 2a's splits are untouched by this."""
    blocks = date_blocks if date_blocks is not None else config.PHASE2B_NEXT_DAY_DATE_BLOCKS
    for split_name, (start, end) in blocks.items():
        if start <= decision_date <= end:
            return split_name
    return None


class CombinedDatasetBuilder:
    def __init__(self, scorer, news_client, base_builder=None, aggregator=None,
                 date_blocks=None):
        self.scorer = scorer
        self.news_client = news_client
        self.base_builder = base_builder or QuantDatasetBuilder()
        self.aggregator = aggregator or SentimentAggregator()
        self.date_blocks = date_blocks

    def build_example(self, ticker, decision_date, pool_tickers=None, horizon_days=1,
                      lookback_days=None):
        """One combined row, or None if the quant half or the price label is
        unavailable (the same conditions QuantDatasetBuilder already drops on).

        A missing sentiment window is NOT a drop condition -- see this module's
        docstring, decision 1.
        """
        example = self.base_builder.build_example(
            ticker, decision_date, pool_tickers=pool_tickers, horizon_days=horizon_days)
        if example is None:
            return None

        # QuantDatasetBuilder stamps 2a's split; this phase has its own blocks.
        example["split"] = resolve_phase2b_split(decision_date, self.date_blocks)

        resolved_lookback = lookback_days if lookback_days is not None else config.LOOKBACK_DAYS
        sentiment = self._build_sentiment_features(ticker, decision_date, resolved_lookback)

        example["sentiment_features"] = sentiment
        example["has_sentiment"] = sentiment is not None
        example["lookback_days"] = resolved_lookback
        example["model_id"] = self.scorer.model_id
        return example

    def _build_sentiment_features(self, ticker, decision_date, lookback_days):
        """Phase 1's Stage A->B->2 path, in phase 1's order, with nothing
        reimplemented: fetch the window, collapse syndicated duplicates,
        drop multi-company roundups, score, aggregate.

        lookback_days is threaded through to aggregate() so the recency
        half-life scales to the window (phase_2b_summary.md Section 8 step 3) --
        at the next-day track's 2-day window this reproduces phase 1's locked
        24-hour half-life exactly.
        """
        window_start = resolve_news_window(decision_date, lookback_days=lookback_days)
        articles = self.news_client.fetch(ticker, window_start, decision_date)
        articles = dedupe_articles(articles)
        articles = filter_relevant_articles(articles, ticker)
        if not articles:
            return None

        scored = self.scorer.score_all(articles)
        return self.aggregator.aggregate(scored, decision_date, lookback_days=lookback_days)

    def build_many(self, tickers, decision_dates, pool_tickers=None, horizon_days=1,
                   lookback_days=None):
        """Every (ticker, decision_date) pair. pool_tickers defaults to
        `tickers`, matching QuantDatasetBuilder's own pooled-model convention."""
        pool = pool_tickers or tickers
        examples = []
        for ticker in tickers:
            for decision_date in decision_dates:
                example = self.build_example(
                    ticker, decision_date, pool_tickers=pool,
                    horizon_days=horizon_days, lookback_days=lookback_days)
                if example is not None:
                    examples.append(example)
        return examples

    @staticmethod
    def stacked_features(example, sentiment_keys=SENTIMENT_FEATURE_KEYS):
        """Architecture A's input: the quant vector concatenated with the
        non-collinear sentiment features. Returns None for a row with no
        sentiment -- a stacked model cannot consume a half-empty vector, and
        silently substituting zeros would be an imputation decision smuggled
        in at the wrong layer (it would also be a lie: zero mean_sentiment
        means "neutral coverage", not "no coverage").

        Raises on a name collision rather than letting one feature silently
        overwrite the other -- the two builders were written independently and
        nothing structurally prevents a future feature from clashing.
        """
        sentiment = example.get("sentiment_features")
        if sentiment is None:
            return None

        quant = example["features"]
        collisions = set(quant) & set(sentiment_keys)
        if collisions:
            raise ValueError(
                f"quant and sentiment feature names collide: {sorted(collisions)}")

        stacked = dict(quant)
        stacked.update({key: sentiment[key] for key in sentiment_keys})
        return stacked


# ---------------------------------------------------------------------------
# Swing track (phase_2b_summary.md Section 8 step 5)
# ---------------------------------------------------------------------------
# The swing track needs no new builder class: SwingDatasetBuilder.build_example
# already accepts the same (ticker, decision_date, pool_tickers, horizon_days)
# call CombinedDatasetBuilder makes, and produces its own horizon-matched
# labels (config.SWING_DEADBAND / SWING_PEER_RELATIVE_DEADBAND). So the swing
# dataset is a CONFIGURATION of the same combination layer, not a parallel
# implementation -- which is what phase_2b_summary.md Section 2 meant by "the
# only new code this phase needs is the combination layer itself".
#
# What the configuration has to get right is four coupled settings that are
# easy to mismatch by hand, which is the entire reason these helpers exist
# rather than a docstring telling callers to remember them:
#   1. date blocks  -> config.PHASE2B_SWING_DATE_BLOCKS (not the next-day ones)
#   2. horizon      -> config.PHASE2B_SWING_HORIZON (5; h=10/h=20 can't clear
#                      the distinct-date floor on any range Polygon supports)
#   3. lookback     -> SWING_LOOKBACK_DAYS, see below
#   4. decision dates -> spaced, anchored at the track start, early closes out

# Sentiment lookback for the swing track: MATCHED TO THE HORIZON, not widened.
#
# This is the non-obvious one. Decision dates are spaced `horizon` apart
# specifically so adjacent rows aren't near-duplicates (swing_dataset.py's own
# docstring: overlapping labels inflate apparent skill without being leakage).
# A news lookback wider than that spacing would reintroduce exactly the same
# defect through the sentiment side -- at a 20-day lookback with 5-day
# spacing, consecutive rows would share 15 of 20 days of articles, so their
# sentiment features would be near-copies of each other even though their
# labels are disjoint. Matching lookback to spacing keeps consecutive news
# windows adjacent rather than overlapping, so both halves of the row respect
# the same independence argument.
#
# At 5 days this also puts the recency half-life at 60 hours (2.5 days) via
# recency_half_life_hours -- which is precisely the fix from Section 8 step 3
# doing its job: the old hardcoded 24-hour constant would have weighted a
# 5-day-old article at 0.03 and collapsed the window to "the last day or two".
SWING_LOOKBACK_DAYS = config.PHASE2B_SWING_HORIZON


def build_swing_combined_builder(scorer, news_client, base_builder=None,
                                 aggregator=None):
    """A CombinedDatasetBuilder wired for the swing track's blocks."""
    return CombinedDatasetBuilder(
        scorer,
        news_client,
        base_builder=base_builder or SwingDatasetBuilder(),
        aggregator=aggregator,
        date_blocks=config.PHASE2B_SWING_DATE_BLOCKS,
    )


def swing_decision_dates(ticker, block, date_blocks=None):
    """Spaced, early-close-filtered decision dates for one swing block.

    Spacing is anchored at the TRACK's start rather than the block's, so all
    three blocks sit on one shared grid and each block's first decision date
    lands a full horizon after the previous block's last -- see
    phase2b_decision_dates for why that matters.
    """
    blocks = date_blocks if date_blocks is not None else config.PHASE2B_SWING_DATE_BLOCKS
    block_start, block_end = blocks[block]
    return phase2b_decision_dates(
        ticker, block_start, block_end,
        horizon_days=config.PHASE2B_SWING_HORIZON,
        range_start=blocks["train"][0],
    )


def build_swing_dataset(scorer, news_client, tickers, block, base_builder=None,
                        aggregator=None, date_blocks=None):
    """Every combined swing row for one block, with all four coupled settings
    applied together so a caller can't half-configure it."""
    builder = build_swing_combined_builder(
        scorer, news_client, base_builder=base_builder, aggregator=aggregator)
    dates = swing_decision_dates(tickers[0], block, date_blocks=date_blocks)
    return builder.build_many(
        tickers, dates,
        horizon_days=config.PHASE2B_SWING_HORIZON,
        lookback_days=SWING_LOOKBACK_DAYS,
    )
