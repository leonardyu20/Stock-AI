"""
Fit and evaluate LogisticRegression and XGBoost on the three price-only
signals already tested individually as hand-coded rules (momentum,
SMA-ratio, RSI -- see pipeline.technical_features.TechnicalFeatureBuilder),
to see whether a learned combination beats any of them alone, or beats
"always predict up".

Each rule lost to always-up on its own (test_momentum_signal.py,
test_sma_ratio_signal.py, test_rsi_signal.py). RSI's raw value (rather than
a hand-picked overbought/oversold direction) also lets the classifier
resolve its contrarian-vs-momentum ambiguity from data instead of a guess.

"flat"-labeled rows (within config.DEADBAND / config.RELATIVE_RETURN_DEADBAND)
are dropped, per the project's binary up/down framing (same convention as
train_classifiers.py). Scope is strictly train + validation
(config.DATE_BLOCKS); the sealed test block is never touched here.

Install once:
    pip install scikit-learn xgboost

Run:
    python -m scripts.train_technical_classifiers [benchmark]

benchmark is unset by default (raw direction, config.DEADBAND); pass e.g.
QQQ to train/evaluate on the relative-return label variant instead.
"""

import sys

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import config
from pipeline.baselines import (
    AlwaysUpBaseline,
    BaselineEvaluator,
    MomentumBaseline,
    RandomBaseline,
    RsiContrarianBaseline,
    RsiMomentumBaseline,
    SmaRatioBaseline,
)
from pipeline.classifiers import TrainedClassifier
from pipeline.evaluation import PredictionEvaluator
from pipeline.technical_dataset import TechnicalDatasetBuilder
from pipeline.technical_features import TechnicalFeatureBuilder
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

FEATURE_KEYS = ["momentum_return", "sma_ratio", "rsi"]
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


def main(benchmark=None):
    ticker = config.STOCK
    horizon_days = config.PREDICTION_HORIZON_DAYS
    label_desc = f"relative to {benchmark}" if benchmark else "raw direction"
    print(f"Training on {ticker}'s price-only technical features, label={label_desc}")

    train_start, train_end = config.DATE_BLOCKS["train"]
    validation_start, validation_end = config.DATE_BLOCKS["validation"]

    warm_price_cache(ticker, train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    if benchmark:
        warm_price_cache(benchmark, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    train_dates = get_trading_days(ticker, train_start, train_end, cache_path=PRICE_CACHE_PATH)
    validation_dates = get_trading_days(ticker, validation_start, validation_end, cache_path=PRICE_CACHE_PATH)

    builder = TechnicalDatasetBuilder()
    train_rows = builder.build_many(ticker, train_dates, horizon_days=horizon_days, benchmark=benchmark)
    validation_rows = builder.build_many(ticker, validation_dates, horizon_days=horizon_days, benchmark=benchmark)

    X_train, y_train, _, train_dropped = _rows_to_xy(train_rows)
    X_validation, y_validation, validation_usable_rows, validation_dropped = _rows_to_xy(validation_rows)

    print(f"Training rows: {len(X_train)} usable ({train_dropped} 'flat'/unavailable dropped)")
    print(f"Validation rows: {len(X_validation)} usable ({validation_dropped} 'flat'/unavailable dropped)")

    if not X_train or not X_validation:
        print("Not enough usable rows to train/evaluate.")
        return

    models = {
        "logistic_regression": LogisticRegression(),
        # Small N, 3 features -- kept shallow and regularized so it doesn't
        # just memorize noise (same rationale as train_classifiers.py).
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

    # Same validation dates the models were just scored on, for an
    # apples-to-apples comparison against every individual rule.
    validation_dates_usable = [row["decision_date"] for row in validation_usable_rows]

    print("\nBaseline / individual-rule results on the same validation dates:")
    baseline_evaluator = BaselineEvaluator()
    for name, baseline in [
        ("random", RandomBaseline()),
        ("always_up", AlwaysUpBaseline()),
        ("momentum_10d", MomentumBaseline(lookback_days=TechnicalFeatureBuilder.MOMENTUM_LOOKBACK_DAYS)),
        ("sma_ratio_20d", SmaRatioBaseline(window_days=TechnicalFeatureBuilder.SMA_WINDOW_DAYS)),
        ("rsi_contrarian_14d", RsiContrarianBaseline(window_days=TechnicalFeatureBuilder.RSI_WINDOW_DAYS)),
        ("rsi_momentum_14d", RsiMomentumBaseline(window_days=TechnicalFeatureBuilder.RSI_WINDOW_DAYS)),
    ]:
        summary = baseline_evaluator.evaluate(
            baseline, ticker, validation_dates_usable, horizon_days=horizon_days, benchmark=benchmark,
        )
        print(f"  {name:20s}: {summary['success_rate']:.2%} ({summary['success_count']}/{summary['sample_count']})")


if __name__ == "__main__":
    benchmark = sys.argv[1] if len(sys.argv) > 1 else None
    main(benchmark=benchmark)
