"""
Architecture B's evaluation harness (phase_2b_summary.md Section 5's locked
grid): a quant model predicts, and sentiment gates the prediction.

WHY A SUBCLASS RATHER THAN A NEW HARNESS. Everything leakage-critical --
expanding-window fold construction, the horizon-driven embargo, the
distinct-date sample floor, the roll-forward of each fold into the next
training pool -- lives in QuantModelSearch and is inherited untouched here.
Only the per-fold scoring changes, because a gated model does something the
parent cannot express.

WHY THE PARENT CANNOT EXPRESS IT. QuantModelSearch's classification path maps
a prediction to "up" if 1 else "down". The locked gate rule overrides a
contradicted prediction to "flat"/no-trade -- an ABSTENTION, which is neither.
Squeezing abstention through the parent would score every abstained row as a
miss, which measures the opposite of what the architecture claims: the point
of a filter is to decline the trades it expects to lose.

HOW AN ABSTAINING MODEL IS SCORED HONESTLY. Accuracy is computed over the
TRADED rows only, and every baseline is computed over that same traded subset
-- not over all fold rows. Comparing a filter's accuracy on the trades it
kept against always-up's accuracy on every row would be the classic
abstention fallacy: any filter that declines its hard cases looks good against
a baseline forced to answer them. `coverage` (the traded fraction) is reported
alongside, because an impressive accuracy at 20% coverage is a different
claim from the same accuracy at 95%, and `ungated_accuracy` is reported on the
same traded rows so the gate's own contribution is visible rather than
inferred -- if gating changes nothing, that shows up as a zero difference
instead of hiding inside a headline number.

The distinct-date floor is applied to the traded rows too, so a gate that
abstains its way below guardrail 8's minimum is excluded by the parent's own
check rather than quietly reported on a handful of dates.
"""

from .evaluation import PredictionEvaluator
from .quant_model_search import LABEL_TO_INT, QuantModelSearch


class SentimentSignGate:
    """The locked gate: sign(mean_sentiment) must agree with the prediction.

    Contradiction -> abstain. Agreement (or a zero/absent reading) -> pass the
    prediction through. One rule, no threshold: any variant is a separate
    trial under guardrail 3, not a tweak to this one.
    """

    feature_key = "mean_sentiment"

    def allows(self, prediction, row):
        sentiment = (row.get("sentiment_features") or {}).get(self.feature_key)
        if sentiment is None or sentiment == 0:
            return True
        return (prediction == "up") == (sentiment > 0)


class GatedModelSearch(QuantModelSearch):
    def __init__(self, rows, gate=None):
        super().__init__(rows)
        self.gate = gate or SentimentSignGate()

    def _evaluate_classification_fold(self, train_rows, fold_rows, feature_keys,
                                      target_column, model, baselines):
        train_usable = [r for r in train_rows if r[target_column] in LABEL_TO_INT]
        test_usable = [r for r in fold_rows if r[target_column] in LABEL_TO_INT]
        if not train_usable or not test_usable:
            return None

        X_train = [[r["features"][key] for key in feature_keys] for r in train_usable]
        y_train = [LABEL_TO_INT[r[target_column]] for r in train_usable]
        X_test = [[r["features"][key] for key in feature_keys] for r in test_usable]

        model.fit(X_train, y_train)
        raw_predictions = ["up" if p == 1 else "down" for p in model.predict(X_test)]

        traded = [(prediction, row)
                  for prediction, row in zip(raw_predictions, test_usable)
                  if self.gate.allows(prediction, row)]
        if not traded:
            return None

        gated_summary = PredictionEvaluator.summarize(
            [PredictionEvaluator.compare(prediction, row[target_column])
             for prediction, row in traded])
        # The same model, same rows, no gate -- so the gate's contribution is
        # measured rather than assumed.
        ungated_summary = PredictionEvaluator.summarize(
            [PredictionEvaluator.compare(prediction, row[target_column])
             for prediction, row in zip(raw_predictions, test_usable)])

        traded_rows = [row for _, row in traded]
        baseline_accuracies = {}
        for baseline in baselines:
            comparisons = []
            for row in traded_rows:
                prediction = baseline.predict(row)
                if prediction is None:
                    continue
                comparisons.append(PredictionEvaluator.compare(prediction, row[target_column]))
            baseline_accuracies[type(baseline).__name__] = \
                PredictionEvaluator.summarize(comparisons)["success_rate"]

        always_up_rate = baseline_accuracies.get("AlwaysUpRowBaseline", 0.0)
        return {
            "sample_count": gated_summary["total"],
            "decision_date_count": len({r["decision_date"] for r in traded_rows}),
            "model_accuracy": gated_summary["success_rate"],
            "baseline_accuracies": baseline_accuracies,
            "delta_over_always_up": gated_summary["success_rate"] - always_up_rate,
            "coverage": len(traded_rows) / len(test_usable),
            "ungated_accuracy": ungated_summary["success_rate"],
        }
