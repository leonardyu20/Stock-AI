"""
CLI entrypoint for the swing track's main quant model (phase_2_summary.md
Section 8, step 3b's follow-on feature-builder step): warms the price
cache, builds one pooled Big-Seven dataset per target horizon (5/10/20
trading days), and runs QuantModelSearch across all 4 target columns x 2
model families x 3 horizons -- 24 trials total, decided in advance
(guardrail 3): 12 raw + 12 peer-relative, across the three horizons, none
added or dropped after seeing how any trial looks.

Scope is strictly train + validation (config.PHASE2_DATE_BLOCKS); the
sealed test block (2025-01-01 onward) is never touched here. Success bar
for these trials is Section 5's swing bar (drafted before the long-horizon
feature-builder script was written, reused here as-is): positive min-
delta-over-always-up per fold for classification (no fixed accuracy
ceiling -- always-up's own rate swings too widely by regime at this
horizon), positive min-fold IC with a realistic 0.02-0.05 range and >0.10
flagged for regression.

Both real bugs the long-horizon feature builder found the hard way are
applied here from the start, not retrofitted (session notes):
  1. SwingDatasetBuilder.build_many uses non-overlapping, horizon-spaced
     decision dates from its first version -- not one row per trading
     day, which would inflate an ML model's apparent skill via near-
     duplicate adjacent rows (Sections 4/7/8's methodological note).
     Consequently embargo_days=1 here means one *spaced window's* gap,
     not one trading day.
  2. QuantModelSearch's min_samples_per_fold floor (guardrail 8) already
     checks distinct decision dates per fold, not raw row count, as of
     the long-horizon session's fix -- correct by construction here.

Uses 3 folds (not the long-horizon feature builder's 2, and not the
rule-based validation pass's 5): swing's much healthier date counts
support more folds than long-horizon's did, though horizon=20 is still
expected to run thin (~12-13 distinct validation dates/fold at 3 folds) --
decided before running, and if it gets excluded by the sample floor,
that's reported honestly, not tuned away by shrinking the fold count
after seeing it happen.

Run:
    python -m scripts.train_swing_model
"""

import json

from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import config
from pipeline.swing_dataset import SwingDatasetBuilder
from pipeline.quant_model_search import (
    AlwaysUpRowBaseline,
    MomentumRowBaseline,
    QuantModelSearch,
    RandomRowBaseline,
)
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]

FEATURE_KEYS = [
    "momentum_5d", "momentum_10d", "momentum_20d",
    "ma_ratio_10_20", "ma_ratio_20_50",
    "macd_histogram_ratio",
    "extremes_proximity_5d", "extremes_proximity_10d", "extremes_proximity_20d",
    "volume_ratio_5d", "volume_ratio_10d", "volume_ratio_20d",
    "volatility_5d", "volatility_10d", "volatility_20d",
]

HORIZON_GRID = [5, 10, 20]

# 4 targets x 2 models x 3 horizons = 24 trials, locked in advance (guardrail 3).
TARGETS = [
    ("label_direction", "classification"),
    ("return", "regression"),
    ("label_peer_relative", "classification"),
    ("peer_relative_return", "regression"),
]

N_FOLDS = 3
MIN_SAMPLES_PER_FOLD = 20
OUTPUT_PATH = "data/results/swing_model_search_results.json"

# Same settings train_quant_model.py/train_long_horizon_model.py used --
# kept unchanged, reused here for the same reason: no evidence this
# differently-shaped dataset needs different capacity.
XGBOOST_SETTINGS = dict(max_depth=2, n_estimators=50, learning_rate=0.1, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8)


def _classification_model_factories():
    return {
        "logistic_regression": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(l1_ratio=1.0, solver="liblinear")),
        ]),
        "xgboost": lambda: XGBClassifier(eval_metric="logloss", **XGBOOST_SETTINGS),
    }


def _regression_model_factories():
    return {
        "lasso": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso()),
        ]),
        "xgboost": lambda: XGBRegressor(**XGBOOST_SETTINGS),
    }


def _baselines(horizon):
    return [
        RandomRowBaseline(),
        AlwaysUpRowBaseline(),
        MomentumRowBaseline(feature_key=f"momentum_{horizon}d", deadband=config.SWING_DEADBAND[horizon]),
    ]


def _print_summary(result):
    if result["target_type"] == "classification":
        mean_delta = result.get("mean_delta_over_always_up")
        if mean_delta is None:
            print(f"  no usable folds ({len(result['excluded_folds'])} excluded below the sample floor)")
            return
        print(f"  mean_delta_over_always_up: {mean_delta:+.2%}  min_delta_over_always_up: {result['min_delta_over_always_up']:+.2%}")
    else:
        mean_rmse = result.get("mean_rmse")
        if mean_rmse is None:
            print(f"  no usable folds ({len(result['excluded_folds'])} excluded below the sample floor)")
            return
        mean_ic = result.get("mean_information_coefficient")
        ic_str = f"{mean_ic:+.4f} (min {result['min_information_coefficient']:+.4f})" if mean_ic is not None else "n/a (all folds degenerate)"
        print(f"  mean_rmse: {mean_rmse:.4f}  mean_ic: {ic_str}")
    if result["excluded_folds"]:
        print(f"  ({len(result['excluded_folds'])} fold(s) excluded below the sample floor)")


def main():
    train_start, _ = config.PHASE2_DATE_BLOCKS["train"]
    _, validation_end = config.PHASE2_DATE_BLOCKS["validation"]

    print(f"Priming price cache for {len(TICKERS)} tickers, {train_start}..{validation_end}")
    for ticker in TICKERS:
        warm_price_cache(ticker, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(TICKERS[0], train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (sealed test excluded)")

    classification_models = _classification_model_factories()
    regression_models = _regression_model_factories()

    all_results = []
    trial_number = 0
    total_trials = len(TARGETS) * 2 * len(HORIZON_GRID)
    for horizon in HORIZON_GRID:
        print(f"\nBuilding the pooled dataset for horizon={horizon}d...")
        rows = SwingDatasetBuilder().build_many(TICKERS, decision_dates, horizon_days=horizon, pool_tickers=TICKERS)
        spaced_date_count = len(decision_dates[::horizon])
        print(f"{len(rows)} rows built ({len(TICKERS)} tickers x {spaced_date_count} horizon-spaced dates, not {len(decision_dates)} daily dates)")
        search = QuantModelSearch(rows)

        for target_column, target_type in TARGETS:
            model_factories = classification_models if target_type == "classification" else regression_models
            for model_name, model_factory in model_factories.items():
                trial_number += 1
                print(f"\nTrial {trial_number}/{total_trials}: horizon={horizon}d {target_column} x {model_name}")
                result = search.run(
                    feature_keys=FEATURE_KEYS,
                    target_column=target_column,
                    target_type=target_type,
                    model=model_factory(),
                    baselines=_baselines(horizon) if target_type == "classification" else None,
                    n_folds=N_FOLDS,
                    embargo_days=1,  # 1 *spaced window* = 1 horizon's gap, not 1 trading day
                    min_samples_per_fold=MIN_SAMPLES_PER_FOLD,
                )
                result["model_name"] = model_name
                result["horizon_days"] = horizon
                result["trial_number"] = trial_number
                all_results.append(result)
                _print_summary(result)

    with open(OUTPUT_PATH, "w") as handle:
        json.dump(all_results, handle, indent=2)
    print(f"\nAll {len(all_results)} trials written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
