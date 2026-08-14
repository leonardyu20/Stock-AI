"""
Builds and stores labeled training examples: aggregated sentiment features
paired with the realized price label. This is what a Stage 3 classifier
(logistic regression / XGBoost) trains on -- see phase_1_summary.md Section 8,
step 8, and the locked date-block split in Section 4 / config.DATE_BLOCKS.
"""

import json

import config
import database
from .dedup import dedupe_articles
from .relevance import filter_relevant_articles
from .aggregation import SentimentAggregator
from .price_service import PriceLabelService
from .time_windows import resolve_news_window


def resolve_split(decision_date):
    """Return which locked date block ("train"/"validation"/"test") a decision
    date falls into, or None if it's outside all three."""
    for split_name, (start, end) in config.DATE_BLOCKS.items():
        if start <= decision_date <= end:
            return split_name
    return None


class DatasetBuilder:
    """Builds one labeled example per decision date: aggregated sentiment
    features + the realized price label. Deliberately skips DirectionClassifier
    -- a training example needs the raw features, not a prediction.
    """

    def __init__(self, scorer, news_client, aggregator=None, price_service=None):
        self.scorer = scorer
        self.news_client = news_client
        self.aggregator = aggregator or SentimentAggregator()
        self.price_service = price_service or PriceLabelService()

    def build_example(self, ticker, decision_date, lookback_days, horizon_days, benchmark=None):
        """Returns a labeled example dict, or None if there weren't enough
        scored articles or no leakage-safe price label exists for this date.

        benchmark: if given (e.g. "QQQ"), the label is computed relative to
        that benchmark's return over the same window (sign(stock_return -
        benchmark_return), see prices/labels.py's get_relative_price_label)
        instead of the stock's raw direction. Sentiment features are
        unaffected either way -- only the label/return differ.
        """
        news_window_start = resolve_news_window(decision_date, lookback_days=lookback_days)
        articles = self.news_client.fetch(ticker, news_window_start, decision_date)
        articles = dedupe_articles(articles)
        articles = filter_relevant_articles(articles, ticker)
        scored = self.scorer.score_all(articles)

        features = self.aggregator.aggregate(scored, decision_date, lookback_days=lookback_days)
        if features is None:
            return None

        if benchmark:
            price_info = self.price_service.get_relative_label(
                ticker, benchmark, decision_date, horizon_days=horizon_days,
                deadband=config.RELATIVE_RETURN_DEADBAND,
            )
        else:
            price_info = self.price_service.get_label(ticker, decision_date, horizon_days=horizon_days)
        if price_info is None:
            return None

        return {
            "ticker": ticker,
            "decision_date": decision_date,
            "lookback_days": lookback_days,
            "horizon_days": horizon_days,
            "model_id": self.scorer.model_id,
            "benchmark": benchmark or "",
            "features": features,
            "label": price_info["label"],
            "actual_return": price_info["return"],
        }

    def build_many(self, ticker, decision_dates, lookback_days, horizon_days, benchmark=None):
        examples = []
        for decision_date in decision_dates:
            example = self.build_example(ticker, decision_date, lookback_days, horizon_days, benchmark=benchmark)
            if example is not None:
                examples.append(example)
        return examples


class TrainingExampleStore:
    """Persists labeled examples, keyed by (ticker, decision_date, lookback_days,
    horizon_days, model_id, benchmark) so the same date can be re-exported
    under a different lookback/horizon sweep, a different sentiment model, or
    a different label variant (raw direction vs. relative-to-benchmark)
    without colliding with a previous row.
    """

    def __init__(self, path=None):
        self.conn = database.connect(path)

    def _insert(self, example):
        self.conn.execute(
            "INSERT OR REPLACE INTO training_examples "
            "(ticker, decision_date, lookback_days, horizon_days, model_id, benchmark, split, features, label, actual_return) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                example["ticker"],
                example["decision_date"],
                example["lookback_days"],
                example["horizon_days"],
                example.get("model_id", "ProsusAI/finbert"),
                example.get("benchmark", ""),
                resolve_split(example["decision_date"]),
                json.dumps(example["features"]),
                example["label"],
                example["actual_return"],
            ),
        )

    def save(self, example):
        self._insert(example)
        self.conn.commit()

    def save_many(self, examples):
        for example in examples:
            self._insert(example)
        self.conn.commit()

    def reconcile(self, ticker, lookback_days, horizon_days, model_id, attempted_dates, successful_dates, benchmark=""):
        """Deletes any existing rows for this (ticker, lookback_days,
        horizon_days, model_id, benchmark) whose decision_date was attempted
        this run but no longer produces a valid example.

        Without this, a pipeline logic change (e.g. a stricter article
        filter that newly zeroes out a date's articles) leaves that date's
        pre-change row silently in place forever -- upserts only overwrite
        dates that still succeed, they never remove ones that stopped
        succeeding. Only dates actually attempted this run are considered;
        dates outside the attempted span are left untouched (this isn't a
        full-table wipe, just a reconciliation of the span just rebuilt).
        """
        stale_dates = set(attempted_dates) - set(successful_dates)
        if not stale_dates:
            return

        placeholders = ",".join("?" for _ in stale_dates)
        self.conn.execute(
            f"DELETE FROM training_examples WHERE ticker = ? AND lookback_days = ? AND horizon_days = ? "
            f"AND model_id = ? AND benchmark = ? AND decision_date IN ({placeholders})",
            (ticker, lookback_days, horizon_days, model_id, benchmark, *stale_dates),
        )
        self.conn.commit()

    def load(self, ticker=None, split=None, lookback_days=None, horizon_days=None, model_id=None, benchmark=""):
        """Returns matching rows as dicts, with `features` parsed back from JSON.

        benchmark defaults to "" (raw-direction rows), not "no filter" --
        unlike the other params, which default to None meaning "don't
        filter on this." A relative-return row (benchmark="QQQ", say) has a
        completely different label/return meaning than a raw-direction row
        for the same (ticker, decision_date, ...), so mixing them into one
        training matrix by accident would be silently wrong, not just messy.
        Pass benchmark explicitly to load the relative-return variant.
        """
        query = "SELECT * FROM training_examples WHERE benchmark = ?"
        params = [benchmark]
        if ticker is not None:
            query += " AND ticker = ?"
            params.append(ticker)
        if split is not None:
            query += " AND split = ?"
            params.append(split)
        if lookback_days is not None:
            query += " AND lookback_days = ?"
            params.append(lookback_days)
        if horizon_days is not None:
            query += " AND horizon_days = ?"
            params.append(horizon_days)
        if model_id is not None:
            query += " AND model_id = ?"
            params.append(model_id)
        query += " ORDER BY decision_date"

        rows = self.conn.execute(query, params).fetchall()
        return [
            {
                "ticker": row["ticker"],
                "decision_date": row["decision_date"],
                "lookback_days": row["lookback_days"],
                "horizon_days": row["horizon_days"],
                "model_id": row["model_id"],
                "benchmark": row["benchmark"],
                "split": row["split"],
                "features": json.loads(row["features"]),
                "label": row["label"],
                "actual_return": row["actual_return"],
            }
            for row in rows
        ]
