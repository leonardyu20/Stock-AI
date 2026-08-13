"""
The swing track's feature library (phase_2_summary.md Section 8, step 3b's
follow-on feature-builder step) -- scoped specifically to the swing
track's six validated signals. Kept separate from
pipeline/quant_features.py/pipeline/long_horizon_features.py rather than
mutating either.

15 features per (ticker, decision_date), fixed regardless of which of the
three target horizons {5,10,20} a given model run is graded against (same
explicit decision as the long-horizon feature builder, for the same
reason: lets a regularized model test cross-horizon hypotheses the
rule-based pass never tried standalone):
  - momentum_{5,10,20}d -- raw continuous trailing return, from the
    validated swing momentum grid. No separate reversal feature: it's the
    literal sign-flip of momentum, and a regularized model can learn a
    negative coefficient itself if reversion is real (same reasoning as
    the long-horizon feature builder).
  - ma_ratio_10_20, ma_ratio_20_50 -- continuous fast-SMA/slow-SMA ratio
    (fast_sma/slow_sma - 1), from the validated moving-average crossover
    signal's two classic pairs. Fixed windows, not paired to the
    {5,10,20} grid -- matches how the rule was actually validated
    (MovingAverageCrossoverBaseline's windows were fixed; only the
    grading horizon was swept).
  - macd_histogram_ratio -- from the validated MACD signal, standard
    12/26/9-day EMA parameterization, fixed (same "fixed signal window"
    pattern as the MA ratios).
  - extremes_proximity_{5,10,20}d, volume_ratio_{5,10,20}d -- from the
    validated volume-confirmed-breakout signal, split into its two
    continuous ingredients rather than the rule's hard "literal new
    extreme + above-average volume" gate -- a regularized model can learn
    its own threshold/interaction between them. Paired to the {5,10,20}
    grid, matching how the rule was validated (window_days=horizon).
  - volatility_{5,10,20}d -- exploratory/unvalidated as a standalone
    directional feature: the validated volatility-squeeze signal only
    tested volatility as a *gate* (contraction relative to a longer
    baseline) combined with momentum for direction, not "volatility
    predicts direction" on its own. Same status as the long-horizon
    feature builder's own volatility features.

No cross-sectional/rotation feature: rotation is still unvalidated and
deferred to its own portfolio-evaluation session (Section 8, step 3b) --
including its precursor feature here would jump that gate.
"""

from .price_service import PriceLabelService

MOMENTUM_LOOKBACK_GRID = [5, 10, 20]
MA_CROSSOVER_PAIRS = [(10, 20), (20, 50)]
MACD_PARAMS = dict(fast=12, slow=26, signal=9)
EXTREMES_VOLUME_WINDOW_GRID = [5, 10, 20]
VOLATILITY_WINDOW_GRID = [5, 10, 20]  # exploratory/unvalidated


class SwingFeatureBuilder:
    def __init__(self, price_service=None):
        self.price_service = price_service or PriceLabelService()

    def build_features(self, ticker, decision_date):
        """Returns the full 15-feature dict for (ticker, decision_date), or
        None if any signal lacks enough settled price history for this
        date -- most binding at the MACD signal, which needs the longest
        lookback buffer of any feature here."""
        features = {}

        for lookback in MOMENTUM_LOOKBACK_GRID:
            signal = self.price_service.get_momentum_signal(ticker, decision_date, lookback_days=lookback)
            if signal is None:
                return None
            features[f"momentum_{lookback}d"] = signal["return"]

        for fast_window, slow_window in MA_CROSSOVER_PAIRS:
            fast_signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=fast_window, deadband=0.0)
            slow_signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=slow_window, deadband=0.0)
            if fast_signal is None or slow_signal is None:
                return None
            features[f"ma_ratio_{fast_window}_{slow_window}"] = fast_signal["sma"] / slow_signal["sma"] - 1.0

        macd_signal = self.price_service.get_macd_signal(ticker, decision_date, **MACD_PARAMS)
        if macd_signal is None:
            return None
        features["macd_histogram_ratio"] = macd_signal["histogram_ratio"]

        for window in EXTREMES_VOLUME_WINDOW_GRID:
            extremes_signal = self.price_service.get_52wk_extremes_signal(ticker, decision_date, window_days=window)
            if extremes_signal is None:
                return None
            features[f"extremes_proximity_{window}d"] = extremes_signal["proximity"]

            volume_signal = self.price_service.get_volume_ratio_signal(ticker, decision_date, window_days=window)
            if volume_signal is None:
                return None
            features[f"volume_ratio_{window}d"] = volume_signal["ratio"]

        for window in VOLATILITY_WINDOW_GRID:
            volatility_signal = self.price_service.get_volatility_signal(ticker, decision_date, window_days=window)
            if volatility_signal is None:
                return None
            features[f"volatility_{window}d"] = volatility_signal["volatility"]

        return features
