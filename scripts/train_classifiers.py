"""
Fit and evaluate LogisticRegression and XGBoost on SentimentAggregator's
feature vector (article_count, sentiment_dispersion,
recency_weighted_sentiment, mean_confidence), using the locked lookback/
horizon window (config.LOOKBACK_DAYS, config.PREDICTION_HORIZON_DAYS).

The first run of this script (mean_sentiment + article_count only) was a
pipeline-correctness check: it validated that loading training_examples,
fitting a model, wrapping it behind TrainedClassifier, and evaluating against
the baselines all worked correctly, before adding real features. Dispersion
and recency-weighted mean are the first two engineered features (project_
summary.md Section 8, step 8) -- this script doesn't need to change as the
feature set grows, only FEATURE_KEYS and training_examples' contents do.

"flat"-labeled rows (within the locked deadband) are dropped from training and
evaluation, per the project's stated intent for the deadband: "dropped/
labeled flat, not forced into up/down." This is a binary up/down task.

Install once:
    pip install scikit-learn xgboost joblib

Run:
    python -m scripts.train_classifiers [model_id] [lookback_days] [horizon_days] [tickers] [benchmark]

model_id selects which sentiment scorer's training_examples rows to train on
(defaults to ProsusAI/finbert); pass models/finbert-finetuned-sentiment to
evaluate the fine-tuned classifier's rows instead, once built via
build_training_dataset.py. lookback_days/horizon_days default to the locked
config values -- pass explicit values to evaluate a candidate window's rows
(also built via build_training_dataset.py) without touching the config lock.
tickers defaults to config.STOCK (AAPL) -- pass e.g. NVDA to train/evaluate on
that ticker's rows instead, or a comma-separated list (e.g. AAPL,NVDA) to pool
multiple tickers' rows into one shared model (each must already be built via
build_training_dataset.py). Pooling is a plain concatenation within the
existing date-based train/validation/test split -- see project_summary.md's
pooling/cross-sectional session for why that's leakage-safe (the split
boundary is date-based and ticker-agnostic already) and for the one real
caveat it doesn't remove: same-date rows across tickers are correlated in
outcome via shared market beta (~72% same-direction agreement, empirically,
between AAPL and NVDA), even though their sentiment features aren't. So a
pooled validation accuracy is reported alongside the distinct-date count, a
more honest effective sample size than the raw pooled row count. `ticker` is
deliberately NOT one of FEATURE_KEYS -- keeping the feature set ticker-
agnostic is what makes this a real test of whether the sentiment->price
relationship generalizes, rather than letting the model just memorize which
ticker tends to go up more.
benchmark is unset by default (raw direction label, config.DEADBAND); pass
e.g. QQQ to train/evaluate on the relative-return label variant instead
(sign(stock_return - benchmark_return), config.RELATIVE_RETURN_DEADBAND) --
must already be built via build_training_dataset.py. Baselines are scored
against whichever label variant is selected, via BaselineEvaluator's own
benchmark param, so a "no-news" comparison is always apples-to-apples with
what the classifier is being evaluated against.
"""

import os
import re
import sys

import joblib
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import config
from pipeline.baselines import AlwaysUpBaseline, BaselineEvaluator, MomentumBaseline, RandomBaseline
from pipeline.dataset import TrainingExampleStore
from pipeline.evaluation import PredictionEvaluator
from pipeline.classifiers import TrainedClassifier

FEATURE_KEYS = ["article_count", "sentiment_dispersion", "recency_weighted_sentiment", "mean_confidence"]
# mean_confidence added after confirming it's not redundant with the others:
# correlation with article_count/recency_weighted_sentiment ~0, with
# sentiment_dispersion 0.33 (well below the ~0.94 threshold that got
# mean_sentiment dropped as redundant). mean_positive_prob/mean_negative_prob
# are deliberately excluded -- mean_sentiment == mean_positive_prob -
# mean_negative_prob EXACTLY (algebraic identity, not correlation), so
# including them alongside mean_sentiment-derived features would just be
# redundant, not new information.
LABEL_TO_INT = {"up": 1, "down": 0}


def _rows_to_xy(rows):
    """Drops "flat" rows (outside the binary up/down task) and returns
    (X, y, usable_rows, dropped_count) for the remaining ones."""
    usable = [r for r in rows if r["label"] in LABEL_TO_INT]
    X = [[r["features"][key] for key in FEATURE_KEYS] for r in usable]
    y = [LABEL_TO_INT[r["label"]] for r in usable]
    return X, y, usable, len(rows) - len(usable)


def _evaluate(classifier, rows):
    comparisons = []
    for row in rows:
        if row["label"] not in LABEL_TO_INT:
            continue
        prediction = classifier.predict(row["features"])
        comparisons.append(PredictionEvaluator.compare(prediction, row["label"]))
    return PredictionEvaluator.summarize(comparisons)


def _confidence_buckets(model, X, usable_rows, n_bins=4):
    """Buckets validation rows by prediction confidence (the winning class's
    predicted probability) and reports accuracy per bucket.

    This is a descriptive calibration check -- does accuracy trend up in the
    higher-confidence buckets -- not a search for a "best" confidence
    threshold. Picking a cutoff by scanning many thresholds and keeping
    whichever looks best on this same validation set would be exactly the
    noise-chasing the project's guardrails warn about, especially once a
    bucket shrinks to a few dozen rows. If a threshold is ever adopted as an
    actual decision rule, it needs to be locked in advance and validated
    separately, the same as lookback/horizon/deadband were.
    """
    probabilities = model.predict_proba(X)
    predictions = model.predict(X)
    confidences = [max(p) for p in probabilities]

    triples = sorted(zip(confidences, predictions, usable_rows), key=lambda item: item[0])

    bucket_size = max(1, len(triples) // n_bins)
    buckets = [triples[i:i + bucket_size] for i in range(0, len(triples), bucket_size)]
    if len(buckets) > n_bins:
        buckets[-2].extend(buckets[-1])
        buckets.pop()

    results = []
    for bucket in buckets:
        comparisons = [
            PredictionEvaluator.compare("up" if prediction == 1 else "down", row["label"])
            for _, prediction, row in bucket
        ]
        summary = PredictionEvaluator.summarize(comparisons)
        results.append((bucket[0][0], bucket[-1][0], summary))
    return results


def _normalize_tickers(tickers):
    if not tickers:
        return [config.STOCK]
    if isinstance(tickers, str):
        return [tickers]
    return list(tickers)


def main(tickers=None, lookback_days=None, horizon_days=None, model_id="ProsusAI/finbert", benchmark=None):
    tickers = _normalize_tickers(tickers)
    lookback_days = lookback_days or config.LOOKBACK_DAYS
    horizon_days = horizon_days or config.PREDICTION_HORIZON_DAYS
    pooled = len(tickers) > 1
    label_desc = f"relative to {benchmark}" if benchmark else "raw direction"
    print(f"Training on training_examples rows built with model_id={model_id}, tickers={tickers}, label={label_desc}")

    store = TrainingExampleStore()
    train_rows = []
    validation_rows = []
    for ticker in tickers:
        ticker_train = store.load(ticker=ticker, split="train", lookback_days=lookback_days, horizon_days=horizon_days, model_id=model_id, benchmark=benchmark or "")
        ticker_validation = store.load(ticker=ticker, split="validation", lookback_days=lookback_days, horizon_days=horizon_days, model_id=model_id, benchmark=benchmark or "")
        print(f"  {ticker}: {len(ticker_train)} train rows, {len(ticker_validation)} validation rows")
        train_rows += ticker_train
        validation_rows += ticker_validation

    X_train, y_train, _, train_dropped = _rows_to_xy(train_rows)
    X_validation, y_validation, validation_usable_rows, validation_dropped = _rows_to_xy(validation_rows)

    print(f"Training rows: {len(X_train)} usable ({train_dropped} 'flat' dropped)")
    print(f"Validation rows: {len(X_validation)} usable ({validation_dropped} 'flat' dropped)")
    if pooled:
        # Same-date rows across tickers are correlated in outcome via shared
        # market beta even though their sentiment features aren't (see this
        # script's docstring) -- the distinct-date count is a more honest
        # effective sample size than the raw pooled row count.
        distinct_dates = len({row["decision_date"] for row in validation_usable_rows})
        print(f"  ({distinct_dates} distinct validation dates across {len(tickers)} tickers -- see docstring on pooling)")

    if not X_train or not X_validation:
        print("Not enough usable rows to train/evaluate. Run build_training_dataset.py first.")
        return

    models = {
        "logistic_regression": LogisticRegression(),
        # Small N (~100-200 rows per ticker) and only 4 features -- kept
        # shallow and regularized so it doesn't just memorize noise.
        "xgboost": XGBClassifier(
            max_depth=2,
            n_estimators=50,
            learning_rate=0.1,
            reg_lambda=5.0,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
        ),
    }

    model_id_slug = re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_")
    tickers_slug = "_".join(tickers)
    label_slug = f"vs_{benchmark}" if benchmark else "direction"
    os.makedirs("models/classifiers", exist_ok=True)

    print("\nModel results on validation split:")
    for name, model in models.items():
        model.fit(X_train, y_train)
        classifier = TrainedClassifier(model, FEATURE_KEYS)
        summary = _evaluate(classifier, validation_rows)
        print(f"  {name:20s}: {summary['success_rate']:.2%} ({summary['successes']}/{summary['total']})")
        if pooled:
            for ticker in tickers:
                ticker_rows = [row for row in validation_rows if row["ticker"] == ticker]
                ticker_summary = _evaluate(classifier, ticker_rows)
                print(
                    f"    {ticker:6s}: {ticker_summary['success_rate']:.2%} "
                    f"({ticker_summary['successes']}/{ticker_summary['total']})"
                )
        joblib.dump(model, f"models/classifiers/{name}_{model_id_slug}_{tickers_slug}_{label_slug}_lb{lookback_days}_hz{horizon_days}.joblib")

    print("\nBaseline results on the same validation dates:")
    baseline_evaluator = BaselineEvaluator()
    for name, baseline in [
        ("random", RandomBaseline()),
        ("always_up", AlwaysUpBaseline()),
        ("momentum", MomentumBaseline()),
    ]:
        total_successes = 0
        total_sample = 0
        for ticker in tickers:
            ticker_dates = [row["decision_date"] for row in validation_usable_rows if row["ticker"] == ticker]
            summary = baseline_evaluator.evaluate(baseline, ticker, ticker_dates, horizon_days=horizon_days, benchmark=benchmark)
            total_successes += summary["success_count"]
            total_sample += summary["sample_count"]
        rate = (total_successes / total_sample) if total_sample else 0.0
        print(f"  {name:20s}: {rate:.2%} ({total_successes}/{total_sample})")

    print("\nAccuracy by confidence bucket (low to high confidence; diagnostic only, see docstring):")
    for name, model in models.items():
        print(f"  {name}:")
        for low, high, summary in _confidence_buckets(model, X_validation, validation_usable_rows):
            print(
                f"    confidence {low:.2f}-{high:.2f}: {summary['success_rate']:.2%} "
                f"({summary['successes']}/{summary['total']})"
            )


if __name__ == "__main__":
    model_id = sys.argv[1] if len(sys.argv) > 1 else "ProsusAI/finbert"
    lookback_days = int(sys.argv[2]) if len(sys.argv) > 2 else None
    horizon_days = int(sys.argv[3]) if len(sys.argv) > 3 else None
    tickers = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    benchmark = sys.argv[5] if len(sys.argv) > 5 else None
    main(tickers=tickers, model_id=model_id, lookback_days=lookback_days, horizon_days=horizon_days, benchmark=benchmark)
