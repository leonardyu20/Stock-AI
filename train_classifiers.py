"""
Fit and evaluate LogisticRegression and XGBoost on the two barebones features
(mean_sentiment, article_count) SentimentAggregator currently produces, using
the locked lookback/horizon window (config.LOOKBACK_DAYS,
config.PREDICTION_HORIZON_DAYS).

This is deliberately a pipeline-correctness check, not the real modeling
attempt -- with only two features, neither model can do much beyond what the
barebones threshold rule already does. It validates that loading
training_examples, fitting a model, wrapping it behind TrainedClassifier, and
evaluating against the baselines all work correctly, on the simplest possible
input, before SentimentAggregator grows recency-weighted mean, dispersion, and
volume features (project_summary.md Section 8, step 8). This script stays the
same when that happens -- only the feature matrix grows.

"flat"-labeled rows (within the locked deadband) are dropped from training and
evaluation, per the project's stated intent for the deadband: "dropped/
labeled flat, not forced into up/down." This is a binary up/down task.

Install once:
    pip install scikit-learn xgboost joblib

Run:
    python train_classifiers.py
"""

import joblib
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import config
from pipeline.baselines import AlwaysUpBaseline, BaselineEvaluator, MomentumBaseline, RandomBaseline
from pipeline.dataset import TrainingExampleStore
from pipeline.evaluation import PredictionEvaluator
from pipeline.pipeline_stages import TrainedClassifier

FEATURE_KEYS = ["mean_sentiment", "article_count"]
LABEL_TO_INT = {"up": 1, "down": 0}


def _rows_to_xy(rows):
    """Drops "flat" rows (outside the binary up/down task) and returns
    (X, y, decision_dates, dropped_count) for the remaining ones."""
    usable = [r for r in rows if r["label"] in LABEL_TO_INT]
    X = [[r["features"][key] for key in FEATURE_KEYS] for r in usable]
    y = [LABEL_TO_INT[r["label"]] for r in usable]
    decision_dates = [r["decision_date"] for r in usable]
    return X, y, decision_dates, len(rows) - len(usable)


def _evaluate(classifier, rows):
    comparisons = []
    for row in rows:
        if row["label"] not in LABEL_TO_INT:
            continue
        prediction = classifier.predict(row["features"])
        comparisons.append(PredictionEvaluator.compare(prediction, row["label"]))
    return PredictionEvaluator.summarize(comparisons)


def main(ticker=None, lookback_days=None, horizon_days=None):
    ticker = ticker or config.STOCK
    lookback_days = lookback_days or config.LOOKBACK_DAYS
    horizon_days = horizon_days or config.PREDICTION_HORIZON_DAYS

    store = TrainingExampleStore()
    train_rows = store.load(ticker=ticker, split="train", lookback_days=lookback_days, horizon_days=horizon_days)
    validation_rows = store.load(ticker=ticker, split="validation", lookback_days=lookback_days, horizon_days=horizon_days)

    X_train, y_train, _, train_dropped = _rows_to_xy(train_rows)
    X_validation, y_validation, validation_dates, validation_dropped = _rows_to_xy(validation_rows)

    print(f"Training rows: {len(X_train)} usable ({train_dropped} 'flat' dropped)")
    print(f"Validation rows: {len(X_validation)} usable ({validation_dropped} 'flat' dropped)")

    if not X_train or not X_validation:
        print("Not enough usable rows to train/evaluate. Run build_training_dataset.py first.")
        return

    models = {
        "logistic_regression": LogisticRegression(),
        # Small N (~100-200 rows) and only 2 features -- kept shallow and
        # regularized so it doesn't just memorize noise.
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

    print("\nModel results on validation split:")
    for name, model in models.items():
        model.fit(X_train, y_train)
        classifier = TrainedClassifier(model, FEATURE_KEYS)
        summary = _evaluate(classifier, validation_rows)
        print(f"  {name:20s}: {summary['success_rate']:.2%} ({summary['successes']}/{summary['total']})")
        joblib.dump(model, f"{name}.joblib")

    print("\nBaseline results on the same validation dates:")
    baseline_evaluator = BaselineEvaluator()
    for name, baseline in [
        ("random", RandomBaseline()),
        ("always_up", AlwaysUpBaseline()),
        ("momentum", MomentumBaseline()),
    ]:
        summary = baseline_evaluator.evaluate(baseline, ticker, validation_dates, horizon_days=horizon_days)
        print(f"  {name:20s}: {summary['success_rate']:.2%} ({summary['success_count']}/{summary['sample_count']})")


if __name__ == "__main__":
    main()
