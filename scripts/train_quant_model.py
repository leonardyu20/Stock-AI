"""
CLI entrypoint for the main quant model's next-day track (phase_2_summary.md
Section 8, step 6): warms the price cache, builds the pooled Big-Seven
dataset, and runs QuantModelSearch across all 6 target columns x 2 model
families -- 12 trials total, decided in advance (guardrail 3, Section 9:
this count is what "trial #N" refers to when interpreting any result;
nothing here is added or dropped after seeing how any trial looks).

Scope is strictly train + validation (config.PHASE2_DATE_BLOCKS); the
sealed test block (2025-01-01 onward) is never touched here.

Run:
    python -m scripts.train_quant_model
"""

import json

from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import config
from pipeline.quant_dataset import QuantDatasetBuilder
from pipeline.quant_model_search import (
    AlwaysUpRowBaseline,
    MomentumRowBaseline,
    QuantModelSearch,
    RandomRowBaseline,
)
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]

FEATURE_KEYS = [
    "momentum_1d", "momentum_3d", "momentum_5d", "momentum_10d", "momentum_20d",
    "sma_ratio_5d", "sma_ratio_10d", "sma_ratio_20d", "sma_ratio_50d",
    "rsi_7d", "rsi_14d", "rsi_21d",
    "volatility_10d", "volatility_20d",
    "volume_ratio_20d",
    "relative_momentum_10d",
]

# 6 targets x 2 models = 12 trials, locked in advance (guardrail 3).
TARGETS = [
    ("label_direction", "classification"),
    ("return", "regression"),
    ("label_peer_relative", "classification"),
    ("peer_relative_return", "regression"),
    ("overnight_return", "regression"),
    ("intraday_return", "regression"),
]

N_FOLDS = 5
EMBARGO_DAYS = 1  # matches the next-day track's locked horizon (guardrail 1)
OUTPUT_PATH = "data/results/quant_model_search_results.json"

# Same conservative XGBoost settings train_classifiers.py used for phase 1's
# sentiment features -- kept unchanged for the larger pooled dataset
# (decision D), not re-tuned for more capacity just because more data exists.
XGBOOST_SETTINGS = dict(max_depth=2, n_estimators=50, learning_rate=0.1, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8)


def _classification_model_factories():
    return {
        # StandardScaler refit per fold (inside the Pipeline, so it only
        # ever sees that fold's training data -- leakage-safe) so L1
        # regularization selects features by actual signal, not by which
        # feature happens to have the largest natural scale (decision A;
        # RSI ranges 0-100, momentum/returns are roughly +-0.1).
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
            ("model", Lasso()),  # default alpha=1.0 kept as-is (decision C) -- not tuned without evidence it's needed
        ]),
        "xgboost": lambda: XGBRegressor(**XGBOOST_SETTINGS),
    }


def _baselines():
    return [RandomRowBaseline(), AlwaysUpRowBaseline(), MomentumRowBaseline(deadband=config.DEADBAND)]


def _print_summary(result):
    if result["target_type"] == "classification":
        mean_delta = result.get("mean_delta_over_always_up")
        if mean_delta is None:
            print("  no usable folds")
            return
        print(f"  mean_delta_over_always_up: {mean_delta:+.2%}  min_delta_over_always_up: {result['min_delta_over_always_up']:+.2%}")
    else:
        mean_rmse = result.get("mean_rmse")
        if mean_rmse is None:
            print("  no usable folds")
            return
        mean_ic = result.get("mean_information_coefficient")
        ic_str = f"{mean_ic:+.4f} (min {result['min_information_coefficient']:+.4f})" if mean_ic is not None else "n/a (all folds degenerate)"
        print(f"  mean_rmse: {mean_rmse:.4f}  mean_ic: {ic_str}")


def main():
    train_start, _ = config.PHASE2_DATE_BLOCKS["train"]
    _, validation_end = config.PHASE2_DATE_BLOCKS["validation"]

    print(f"Priming price cache for {len(TICKERS)} tickers, {train_start}..{validation_end}")
    for ticker in TICKERS:
        warm_price_cache(ticker, train_start, validation_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(TICKERS[0], train_start, validation_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days across train+validation (sealed test excluded)")

    print("Building the pooled dataset (features + all 6 label variants)...")
    rows = QuantDatasetBuilder().build_many(TICKERS, decision_dates, pool_tickers=TICKERS)
    print(f"{len(rows)} rows built ({len(TICKERS)} tickers x {len(decision_dates)} dates)")

    search = QuantModelSearch(rows)
    classification_models = _classification_model_factories()
    regression_models = _regression_model_factories()

    all_results = []
    trial_number = 0
    total_trials = len(TARGETS) * 2
    for target_column, target_type in TARGETS:
        model_factories = classification_models if target_type == "classification" else regression_models
        for model_name, model_factory in model_factories.items():
            trial_number += 1
            print(f"\nTrial {trial_number}/{total_trials}: {target_column} x {model_name}")
            result = search.run(
                feature_keys=FEATURE_KEYS,
                target_column=target_column,
                target_type=target_type,
                model=model_factory(),
                baselines=_baselines() if target_type == "classification" else None,
                n_folds=N_FOLDS,
                embargo_days=EMBARGO_DAYS,
            )
            result["model_name"] = model_name
            result["trial_number"] = trial_number
            all_results.append(result)
            _print_summary(result)

    with open(OUTPUT_PATH, "w") as handle:
        json.dump(all_results, handle, indent=2)
    print(f"\nAll {len(all_results)} trials written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
