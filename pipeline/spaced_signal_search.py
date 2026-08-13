"""
Walk-forward validation harness for pooled, non-overlapping-window rule
baselines -- shared by the long-horizon track (momentum, mean-reversion,
the 200-day trend filter, 52-week high/low proximity, all at 63-252-day
horizons) and the swing track (swing momentum, short-term reversal,
moving-average crossover, at 5-20-day horizons), per phase_2_summary.md
Section 8, step 3b. Originally built for the long-horizon track alone
(hence this module's history); genericized once the swing track needed the
identical mechanism at a different horizon scale, rather than duplicating
it under a second name.

Distinct from SignalSearch/QuantModelSearch in three ways, all driven by
whichever horizon a given track is testing (guardrail 1, Section 9):

- Pools across the Big Seven for sample size (not per-ticker like
  SignalSearch) -- most pronounced at the long-horizon track's end of the
  scale, where a 252-day non-overlapping window over ~13.5 years yields
  only ~12 independent samples per ticker; pooling is what makes a
  walk-forward split possible at all there. Not cross-sectional in the
  relative_momentum_10d/rotation sense: each ticker's own signal is still
  computed independently, pooling only combines evaluation counts.
- Uses non-overlapping, horizon-spaced decision dates (one shared calendar
  across all seven tickers, matching this project's existing assumption
  elsewhere -- e.g. scripts/train_quant_model.py uses TICKERS[0]'s trading
  days for the whole pool), not one row per trading day -- overlapping
  windows would double-count the same underlying price move across many
  "samples" and inflate apparent sample counts (Sections 4/7/8's
  methodological note, which applies to both tracks).
- No embargo between folds. These are parameter-free rule baselines with
  no fitting step -- identical in kind to Section 7's original
  SignalSearch, which also had none. Embargo (guardrail 1) protects a
  *fitted model's* training pool from a fold's label spilling forward into
  it; there is no training pool here, so nothing to embargo. This will
  matter once/if either track gets its own fitted combination model later,
  not for this rule-testing pass.

Fold count is left to the caller (n_folds), not fixed here: the long-
horizon track uses 3 (fewer, larger folds -- guardrail 1's "not the same
fold scheme as the other tracks" for its thin sample counts), while the
swing track's much healthier sample counts (~635 pooled windows/ticker at
horizon=5, vs. long-horizon's ~12 at horizon=252) support the standard 5.
An explicit minimum per-fold sample floor (guardrail 8) applies either way
-- a fold below it is excluded from the reported result and flagged, not
silently averaged in.
"""

import json
import statistics

from .baselines import AlwaysUpBaseline, BaselineEvaluator

MIN_SAMPLES_PER_FOLD = 20


class SpacedSignalSearch:
    """Runs one rule baseline (already configured for one trial's
    lookback/window) against the Big Seven, pooled, over non-overlapping
    horizon-spaced decision dates."""

    def __init__(self, tickers, decision_dates, horizon_days):
        self.tickers = tickers
        self.horizon_days = horizon_days
        self.decision_dates = self._make_spaced_dates(sorted(set(decision_dates)), horizon_days)

    @staticmethod
    def _make_spaced_dates(dates, horizon_days):
        """Non-overlapping decision dates, horizon_days apart: the first
        date, then every horizon_days-th one after it -- so no two
        decision dates' forward-return windows overlap."""
        return dates[::horizon_days]

    def _make_folds(self, n_folds):
        """Splits self.decision_dates into n_folds sequential, contiguous,
        near-equal-size chunks -- mirrors SignalSearch._make_folds exactly,
        just applied to the already horizon-spaced date list."""
        dates = self.decision_dates
        fold_count = max(1, min(n_folds, len(dates)))
        folds = [[] for _ in range(fold_count)]
        for index, date in enumerate(dates):
            folds[index * fold_count // len(dates)].append(date)
        return [fold for fold in folds if fold]

    def run(self, baseline, deadband, param_name, param_value, n_folds=3, min_samples_per_fold=MIN_SAMPLES_PER_FOLD, output_path=None):
        """Evaluates `baseline` (already configured for this trial's
        lookback/window) pooled across self.tickers, grading against raw
        direction using `deadband` (the calling track's own percentile-
        matched deadband for this horizon, not config.DEADBAND).

        param_name/param_value: reporting metadata only (e.g.
        "lookback_days", 63) -- tags which trial this result belongs to,
        no effect on evaluation.
        """
        folds = self._make_folds(n_folds)
        evaluator = BaselineEvaluator()
        always_up = AlwaysUpBaseline()

        fold_details = []
        excluded_folds = []
        for fold_dates in folds:
            signal_summary = self._evaluate_pooled(evaluator, baseline, fold_dates, deadband)

            if signal_summary["sample_count"] < min_samples_per_fold:
                excluded_folds.append({
                    "fold_size": len(fold_dates),
                    "sample_count": signal_summary["sample_count"],
                    "reason": f"below minimum sample floor ({min_samples_per_fold})",
                })
                continue

            always_up_summary = self._evaluate_pooled(evaluator, always_up, fold_dates, deadband)
            delta = signal_summary["success_rate"] - always_up_summary["success_rate"]
            fold_details.append({
                "fold_size": len(fold_dates),
                "sample_count": signal_summary["sample_count"],
                "success_rate": signal_summary["success_rate"],
                "always_up_rate": always_up_summary["success_rate"],
                "delta_over_always_up": delta,
            })

        result = {
            param_name: param_value,
            "horizon_days": self.horizon_days,
            "folds": fold_details,
            "excluded_folds": excluded_folds,
        }
        if fold_details:
            deltas = [f["delta_over_always_up"] for f in fold_details]
            result["mean_delta_over_always_up"] = statistics.mean(deltas)
            result["min_delta_over_always_up"] = min(deltas)

        if output_path:
            with open(output_path, "w") as handle:
                json.dump(result, handle, indent=2)
        return result

    def _evaluate_pooled(self, evaluator, baseline, fold_dates, deadband):
        """Pooled hit-rate across all tickers for this fold: total
        successes / total samples, not an average of each ticker's own
        rate -- avoids implicitly weighting a ticker with fewer available
        samples the same as one with more."""
        total_success = 0
        total_count = 0
        for ticker in self.tickers:
            summary = evaluator.evaluate(baseline, ticker, fold_dates, horizon_days=self.horizon_days, deadband=deadband)
            total_success += summary["success_count"]
            total_count += summary["sample_count"]
        success_rate = (total_success / total_count) if total_count else 0.0
        return {"sample_count": total_count, "success_count": total_success, "success_rate": success_rate}
