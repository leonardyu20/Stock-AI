"""
One-off diagnostic for trial 10 (overnight_return x xgboost), the lone
standout among the 12 trials in scripts/train_quant_model.py. Not part of
the locked trial grid (guardrail 3) and not intended to feed back into any
decision about which features to keep -- this is purely descriptive: which
features is the model actually leaning on, fold by fold, so the standout
result can be interpreted rather than just reported as a number.

Reuses the exact same rows, folds, and embargo logic as QuantModelSearch
(by calling its own fold-construction helpers directly) so the importances
line up with the real trial, not an approximation of it. Prints
XGBRegressor's gain-based feature_importances_ per validation fold, plus an
average across folds.

Run:
    python -m scripts.inspect_trial10_feature_importance
"""

import pickle
import statistics
from pathlib import Path

from xgboost import XGBRegressor

import config
from pipeline.quant_dataset import QuantDatasetBuilder
from pipeline.quant_model_search import QuantModelSearch
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

# Rebuilding the pooled dataset from scratch takes ~45 minutes (16 features x
# 7 peer-relative lookups x 22k rows, all via per-window SQL queries with no
# in-process caching -- pipeline/quant_dataset.py's documented tradeoff).
# Cached here purely for this diagnostic script's own iteration speed; not a
# new artifact the rest of the project depends on.
ROWS_CACHE_PATH = Path("data/results/_quant_rows_cache.pkl")

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]

FEATURE_KEYS = [
    "momentum_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
    "sma_ratio_5d", "sma_ratio_10d", "sma_ratio_20d", "sma_ratio_50d",
    "rsi_7d", "rsi_14d", "rsi_21d",
    "volatility_10d", "volatility_20d",
    "volume_ratio_20d",
    "relative_momentum_10d",
]

TARGET_COLUMN = "overnight_return"
N_FOLDS = 5
EMBARGO_DAYS = 1

# Same settings train_quant_model.py used for trial 10 -- must match exactly,
# since this is meant to explain that specific result, not a retuned one.
XGBOOST_SETTINGS = dict(max_depth=2, n_estimators=50, learning_rate=0.1, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8)


def main():
    train_start, _ = config.PHASE2_DATE_BLOCKS["train"]
    _, validation_end = config.PHASE2_DATE_BLOCKS["validation"]

    if ROWS_CACHE_PATH.exists():
        with open(ROWS_CACHE_PATH, "rb") as handle:
            rows = pickle.load(handle)
        print(f"Loaded {len(rows)} cached rows from {ROWS_CACHE_PATH}")
    else:
        print(f"Priming price cache for {len(TICKERS)} tickers, {train_start}..{validation_end}")
        for ticker in TICKERS:
            warm_price_cache(ticker, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

        decision_dates = get_trading_days(TICKERS[0], train_start, validation_end, cache_path=PRICE_CACHE_PATH)
        rows = QuantDatasetBuilder().build_many(TICKERS, decision_dates, pool_tickers=TICKERS)
        print(f"{len(rows)} rows built ({len(TICKERS)} tickers x {len(decision_dates)} dates)")
        ROWS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(ROWS_CACHE_PATH, "wb") as handle:
            pickle.dump(rows, handle)

    search = QuantModelSearch(rows)
    folds = search._make_validation_folds(N_FOLDS)
    cumulative_pool = list(search._train_rows)

    per_fold_importances = []
    for fold_index, fold_dates in enumerate(folds, start=1):
        fold_date_set = set(fold_dates)
        fold_rows = [r for r in search._validation_rows if r["decision_date"] in fold_date_set and TARGET_COLUMN in r]
        cutoff_date = search._embargo_cutoff(fold_dates[0], EMBARGO_DAYS)
        train_rows = [r for r in cumulative_pool if r["decision_date"] < cutoff_date and TARGET_COLUMN in r]

        X_train = [[r["features"][key] for key in FEATURE_KEYS] for r in train_rows]
        y_train = [r[TARGET_COLUMN] for r in train_rows]
        X_test = [[r["features"][key] for key in FEATURE_KEYS] for r in fold_rows]
        y_test = [r[TARGET_COLUMN] for r in fold_rows]

        model = XGBRegressor(**XGBOOST_SETTINGS)
        model.fit(X_train, y_train)
        predictions = [float(p) for p in model.predict(X_test)]
        rmse = (sum((p - a) ** 2 for p, a in zip(predictions, y_test)) / len(y_test)) ** 0.5
        try:
            ic = statistics.correlation(predictions, y_test)
        except statistics.StatisticsError:
            ic = float("nan")

        importances = dict(zip(FEATURE_KEYS, [float(v) for v in model.feature_importances_]))
        per_fold_importances.append(importances)

        print(f"\nFold {fold_index}: {len(train_rows)} train rows, {len(fold_rows)} test rows, dates {fold_dates[0]}..{fold_dates[-1]}")
        print(f"  rmse={rmse:.5f} ic={ic:+.4f}")
        top = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:6]
        print("  top features (gain-based importance):")
        for name, value in top:
            print(f"    {name:24s} {value:.4f}")

        # Roll forward: this fold's rows join the training pool for the
        # next one -- matches QuantModelSearch.run() exactly (an earlier
        # version of this script omitted this line, which silently froze
        # every fold's training set at the original 2012-2021 train split;
        # caught by cross-checking a debug run of the real fold-size
        # bookkeeping, which showed cumulative_pool growing every fold as
        # expected).
        cumulative_pool += [r for r in search._validation_rows if r["decision_date"] in fold_date_set]

    print("\n=== Average importance across all 5 folds ===")
    avg_importances = {
        key: statistics.mean(fold[key] for fold in per_fold_importances)
        for key in FEATURE_KEYS
    }
    for name, value in sorted(avg_importances.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {name:24s} {value:.4f}")


if __name__ == "__main__":
    main()
