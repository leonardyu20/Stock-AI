"""
CLI entrypoint for the long-horizon track's main quant model (phase_2_summary.md
Section 8, step 3b's follow-on feature-builder step): warms the price
cache, builds one pooled Big-Seven dataset per target horizon (63/126/252
trading days), and runs QuantModelSearch across all 4 target columns x 2
model families x 3 horizons -- 24 trials total, decided in advance
(guardrail 3): 12 raw + 12 peer-relative, across the three horizons, none
added or dropped after seeing how any trial looks.

Scope is strictly train + validation (config.PHASE2_DATE_BLOCKS); the
sealed test block (2025-01-01 onward) is never touched here. Success bar
for these trials is Section 5's long-horizon bar (drafted before this
script was written, not after): positive min-delta-over-always-up per
fold for classification (no fixed accuracy ceiling -- always-up's own rate
swings too widely by regime at this horizon), positive min-fold IC with a
realistic 0.02-0.05 range and >0.10 flagged for regression.

The feature vector is identical across all three horizons (decided in
LongHorizonFeatureBuilder) -- only the label changes per horizon, so this
script rebuilds the same per-ticker features three times (once per
horizon's dataset build) rather than caching them across horizons. Cheap
to recompute from already-cached price_bars, same reasoning
QuantDatasetBuilder/LongHorizonDatasetBuilder already use elsewhere;
revisit only if a real run shows this is too slow.

**Real bug found and fixed on the first run**: LongHorizonDatasetBuilder
originally built one row per (ticker, trading day). At a 252-day horizon,
adjacent daily rows for the same ticker have labels overlapping ~98% (251
of 252 days shared) -- not leakage in the temporal sense, but adjacent
rows are near-duplicates, not independent observations, which massively
inflates an ML model's apparent skill. Caught via an implausibly strong,
horizon-scaling first result (IC climbing from ~0.15 at 63d to ~0.4+ at
252d, tracking the overlap severity exactly) -- exactly the "unexpectedly
great -> hunt for a bug" signal guardrail 10 exists for, not a discovery.
Fixed by giving LongHorizonDatasetBuilder.build_many the same non-
overlapping, horizon-spaced dates SpacedSignalSearch's rule-based pass
already used (Sections 4/7/8's methodological note) -- this dataset
builder just hadn't carried that fix over the first time.

Consequence of the fix: embargo_days must now be passed as a count of
*spaced windows*, not trading days, since QuantModelSearch's embargo
cutoff steps back positions in the rows' own decision-date list (now the
spaced list, one entry per horizon_days) -- embargo_days=1 (one horizon's
gap) is correct here, not embargo_days=horizon_days (which would try to
step back `horizon_days` *spaced* positions, clamping to the very start of
history and starving every fold's training set).

Uses 2 folds (not the rule-based validation pass's 3, and not next-day's
5), decided before this bug was found and unchanged by fixing it -- see
Section 5's long-horizon bar. A 20-sample-per-fold floor (guardrail 8,
QuantModelSearch's min_samples_per_fold) excludes and flags any fold that
falls short, rather than silently averaging it in -- expected to bind
often now that rows are properly spaced (a 252-day-horizon fold only has
~1-2 independent windows per ticker over a ~750-day validation span), which
would itself be a legitimate finding (this approach may not be viable at
the longer horizons with only 7 tickers), not a failure to paper over.

Run:
    python -m scripts.train_long_horizon_model
"""

import json

from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import config
from pipeline.long_horizon_dataset import LongHorizonDatasetBuilder
from pipeline.quant_model_search import (
    AlwaysUpRowBaseline,
    MomentumRowBaseline,
    QuantModelSearch,
    RandomRowBaseline,
)
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]

FEATURE_KEYS = [
    "momentum_63d", "momentum_126d", "momentum_252d",
    "sma_ratio_200d",
    "extremes_proximity_252d",
    "volatility_63d", "volatility_126d", "volatility_252d",
]

HORIZON_GRID = [63, 126, 252]

# 4 targets x 2 models x 3 horizons = 24 trials, locked in advance (guardrail 3).
TARGETS = [
    ("label_direction", "classification"),
    ("return", "regression"),
    ("label_peer_relative", "classification"),
    ("peer_relative_return", "regression"),
]

N_FOLDS = 2
MIN_SAMPLES_PER_FOLD = 20
OUTPUT_PATH = "data/results/long_horizon_model_search_results.json"

# Same settings train_quant_model.py used for the next-day track -- kept
# unchanged (decision D there), reused here for the same reason: no
# evidence this larger/differently-shaped dataset needs different capacity.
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
    # MomentumRowBaseline reads row["features"][feature_key] directly --
    # paired to this horizon's own momentum lookback and calibrated
    # deadband, same lookback=horizon convention the rule-based validation
    # pass used.
    return [
        RandomRowBaseline(),
        AlwaysUpRowBaseline(),
        MomentumRowBaseline(feature_key=f"momentum_{horizon}d", deadband=config.LONG_HORIZON_DEADBAND[horizon]),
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
        rows = LongHorizonDatasetBuilder().build_many(TICKERS, decision_dates, horizon_days=horizon, pool_tickers=TICKERS)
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
                    embargo_days=1,  # 1 *spaced window* = 1 horizon's gap, not 1 trading day -- see module docstring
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
