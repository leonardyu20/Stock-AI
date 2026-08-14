"""
Runs phase 2b's locked 26-trial grid (phase_2b_summary.md Section 5) against
the cached datasets from scripts/build_phase2b_datasets.py.

THE GRID IS LOCKED, NOT DISCOVERED HERE. The target/model/architecture lists
below must match Section 5 exactly; TOTAL_TRIALS asserts the count so a
silent addition fails loudly instead of inflating the grid after the fact.

VALIDATION ONLY. The sealed test rows were never built, so there is nothing
here to accidentally read.

EVERY TRIAL AND EVERY BASELINE RUNS ON THE SAME ROWS -- the has_sentiment
subset (Section 5). Architecture A cannot consume a row whose sentiment half
is missing, and letting the baselines run on a larger set would compare
models measured on different samples.

Run:
    python -m scripts.run_phase2b_trials
"""

import json
import sys

from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import config
from pipeline.combined_dataset import CombinedDatasetBuilder
from pipeline.gated_model_search import GatedModelSearch
from pipeline.quant_model_search import (
    AlwaysUpRowBaseline,
    MomentumRowBaseline,
    QuantModelSearch,
    RandomRowBaseline,
)
from scripts.build_phase2b_datasets import NEXT_DAY_PATH, SWING_PATH

# Phase 2a's settings, reused unchanged (no re-tuning without evidence).
XGBOOST_SETTINGS = dict(max_depth=2, n_estimators=50, learning_rate=0.1,
                        reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8)
N_FOLDS = 3
MIN_SAMPLES_PER_FOLD = 20
OUTPUT_PATH = "data/results/phase2b_trial_results.json"

CLASSIFICATION_TARGETS = ["label_direction", "label_peer_relative"]
NEXT_DAY_REGRESSION_TARGETS = ["return", "peer_relative_return", "overnight_return"]
SWING_REGRESSION_TARGETS = ["return", "peer_relative_return"]

TOTAL_TRIALS = 26


class SentimentOnlyRowBaseline:
    """Section 5's sentiment-only baseline: direction from sign(mean_sentiment),
    read off the row so it is evaluated on exactly the same rows as everything
    else (the same reasoning MomentumRowBaseline's docstring gives)."""

    def predict(self, row):
        sentiment = (row.get("sentiment_features") or {}).get("mean_sentiment")
        if sentiment is None:
            return None
        return "up" if sentiment > 0 else "down"


def classification_models():
    return {
        "l1_logistic": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(l1_ratio=1.0, solver="liblinear")),
        ]),
        "xgboost": lambda: XGBClassifier(eval_metric="logloss", **XGBOOST_SETTINGS),
    }


def regression_models():
    return {
        "lasso": lambda: Pipeline([("scaler", StandardScaler()), ("model", Lasso())]),
        "xgboost": lambda: XGBRegressor(**XGBOOST_SETTINGS),
    }


def load_rows(path):
    with open(path) as handle:
        rows = json.load(handle)
    assert not any(r["split"] == "test" for r in rows), "sealed test rows present"
    return rows


def stacked_rows(rows):
    """Architecture A's view: `features` becomes the concatenated vector, so
    the harness reads it exactly as it reads a quant-only dataset."""
    out = []
    for row in rows:
        stacked = CombinedDatasetBuilder.stacked_features(row)
        if stacked is None:
            continue
        out.append(dict(row, features=stacked))
    return out


def quant_only_rows(rows):
    """Architecture B's view: quant features only (the gate reads sentiment
    off the row, not out of the feature vector), restricted to the same
    has_sentiment subset A uses so the two are comparable."""
    return [row for row in rows if row["has_sentiment"]]


def baselines_for(track):
    return [RandomRowBaseline(), AlwaysUpRowBaseline(),
            MomentumRowBaseline(), SentimentOnlyRowBaseline()]


def run_trial(search, feature_keys, target, target_type, model_name, model_factory,
              track, architecture, embargo_days):
    baselines = baselines_for(track) if target_type == "classification" else None
    result = search.run(
        feature_keys=feature_keys,
        target_column=target,
        target_type=target_type,
        model=model_factory(),
        baselines=baselines,
        n_folds=N_FOLDS,
        embargo_days=embargo_days,
        min_samples_per_fold=MIN_SAMPLES_PER_FOLD,
    )
    result.update({"track": track, "architecture": architecture,
                   "target": target, "target_type": target_type, "model": model_name})
    return result


def run_track(rows, track, embargo_days, regression_targets):
    results = []

    a_rows = stacked_rows(rows)
    a_search = QuantModelSearch(a_rows)
    a_features = sorted(a_rows[0]["features"])

    for target in CLASSIFICATION_TARGETS:
        for name, factory in classification_models().items():
            results.append(run_trial(a_search, a_features, target, "classification",
                                     name, factory, track, "A_stacked", embargo_days))
    for target in regression_targets:
        for name, factory in regression_models().items():
            results.append(run_trial(a_search, a_features, target, "regression",
                                     name, factory, track, "A_stacked", embargo_days))

    b_rows = quant_only_rows(rows)
    b_search = GatedModelSearch(b_rows)
    b_features = sorted(b_rows[0]["features"])
    for target in CLASSIFICATION_TARGETS:
        for name, factory in classification_models().items():
            results.append(run_trial(b_search, b_features, target, "classification",
                                     name, factory, track, "B_gated", embargo_days))
    return results


BASELINE_LABELS = {
    "AlwaysUpRowBaseline": "always_up",
    "MomentumRowBaseline": "momentum",
    "SentimentOnlyRowBaseline": "sentiment_only",
    "RandomRowBaseline": "random",
}


def worst_fold_deltas(result):
    """Min-over-folds accuracy delta against EACH baseline.

    Section 5 requires a combined model to beat the price-only AND
    sentiment-only baselines, not just the always-up floor -- so the summary's
    own min_delta_over_always_up is necessary but not sufficient, and is
    computed here per baseline instead.
    """
    folds = result.get("folds") or []
    deltas = {}
    for name, label in BASELINE_LABELS.items():
        per_fold = [f["model_accuracy"] - f["baseline_accuracies"].get(name, 0.0)
                    for f in folds if "baseline_accuracies" in f]
        if per_fold:
            deltas[label] = min(per_fold)
    return deltas


def verdict(result):
    """Did this trial clear Section 5's bar on EVERY fold?"""
    folds = result.get("folds") or []
    if not folds:
        return "no folds"
    if result["target_type"] == "classification":
        deltas = worst_fold_deltas(result)
        if not deltas:
            return "no baselines"
        return "CLEARS" if all(value > 0 for value in deltas.values()) else "no"
    # A fold whose IC is None produced no usable prediction -- with Lasso that
    # means every coefficient was shrunk to zero, so the "model" is a constant.
    # That is a non-result, not a pass, and it must not reach the summary as
    # one just because the remaining folds happen to be non-negative.
    per_fold = [f.get("information_coefficient") for f in folds]
    if any(value is None for value in per_fold):
        return "degenerate"
    ic = result.get("min_information_coefficient")
    if ic is None:
        return "degenerate"
    # Section 5's realistic band is 0.02-0.05. An IC of ~1e-18 is
    # floating-point noise from a constant prediction, not a positive result.
    if ic < 0.001:
        return "no"
    return "CLEARS (check leakage)" if ic > 0.10 else "CLEARS"


def report(results):
    print("\n" + "=" * 108)
    print(f"PHASE 2B RESULTS -- {len(results)} trials (locked grid: {TOTAL_TRIALS})")
    print("=" * 108)

    print(f"\n{'track':9s} {'arch':9s} {'target':22s} {'model':12s} {'metric':>8s} "
          f"{'min-fold':>9s} {'vs always-up':>12s} {'vs mom':>8s} {'vs sent':>8s} {'verdict':>10s}")
    print("-" * 108)
    for r in results:
        folds = r.get("folds") or []
        if r["target_type"] == "classification":
            metric = "acc"
            value = min((f["model_accuracy"] for f in folds), default=None)
            deltas = worst_fold_deltas(r)
        else:
            metric = "IC"
            value = r.get("min_information_coefficient")
            deltas = {}
        value_text = "n/a" if value is None else f"{value:9.4f}"

        def fmt(key):
            return "n/a" if key not in deltas else f"{deltas[key]:+.4f}"

        excluded = len(r.get("excluded_folds", []))
        flag = f"  [{excluded} folds excluded]" if excluded else ""
        print(f"{r['track']:9s} {r['architecture']:9s} {r['target']:22s} {r['model']:12s} "
              f"{metric:>8s} {value_text} {fmt('always_up'):>12s} {fmt('momentum'):>8s} "
              f"{fmt('sentiment_only'):>8s} {verdict(r):>10s}{flag}")

    gated = [r for r in results if r["architecture"] == "B_gated"]
    if gated:
        print(f"\nArchitecture B coverage (traded fraction) and the gate's own contribution:")
        for r in gated:
            folds = r.get("folds") or []
            if not folds:
                continue
            coverage = sum(f.get("coverage", 0.0) for f in folds) / len(folds)
            gated_acc = sum(f["model_accuracy"] for f in folds) / len(folds)
            ungated_acc = sum(f.get("ungated_accuracy", 0.0) for f in folds) / len(folds)
            print(f"  {r['track']:9s} {r['target']:22s} {r['model']:12s} "
                  f"coverage {coverage:5.1%}   gated {gated_acc:.4f} vs ungated "
                  f"{ungated_acc:.4f}  ({gated_acc - ungated_acc:+.4f})")

    cleared = [r for r in results if verdict(r).startswith("CLEARS")]
    print(f"\n{len(cleared)}/{len(results)} trials cleared the pre-registered bar.")
    if cleared:
        print("Per Section 5, any clearing trial is PROVISIONAL until it passes a "
              "regime-concentration\ncheck, an IC-plausibility check, and a bug hunt. "
              "Do not treat these as results yet.")


def main():
    next_day_rows = load_rows(NEXT_DAY_PATH)
    swing_rows = load_rows(SWING_PATH)

    results = []
    results += run_track(next_day_rows, "next_day", embargo_days=1,
                         regression_targets=NEXT_DAY_REGRESSION_TARGETS)
    results += run_track(swing_rows, "swing", embargo_days=config.PHASE2B_SWING_HORIZON,
                         regression_targets=SWING_REGRESSION_TARGETS)

    assert len(results) == TOTAL_TRIALS, (
        f"ran {len(results)} trials, grid is locked at {TOTAL_TRIALS}")

    report(results)
    with open(OUTPUT_PATH, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nWrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
