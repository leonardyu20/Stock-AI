"""
Prediction bookkeeping: compare predictions to realized outcomes, aggregate.
"""


class PredictionEvaluator:
    """Compares predictions to realized price labels and aggregates hit/miss
    stats. Single responsibility: bookkeeping -- no fetching, no scoring."""

    @staticmethod
    def compare(prediction, actual_label):
        """Compare a sentiment-based prediction to the realized price label."""
        normalized_prediction = (prediction or "").strip().lower()
        normalized_actual = (actual_label or "").strip().lower()

        if not normalized_actual:
            return {
                "prediction": normalized_prediction,
                "actual_label": None,
                "matched": None,
                "status": "no_price_label",
            }

        matched = normalized_prediction == normalized_actual
        return {
            "prediction": normalized_prediction,
            "actual_label": normalized_actual,
            "matched": matched,
            "status": "matched" if matched else "miss",
        }

    @staticmethod
    def summarize(outcomes):
        """Return aggregate success metrics for a list of comparison outcomes."""
        successes = sum(1 for outcome in outcomes if outcome.get("matched"))
        total = len(outcomes)
        success_rate = successes / total if total else 0.0
        return {
            "successes": successes,
            "total": total,
            "success_rate": success_rate,
        }
