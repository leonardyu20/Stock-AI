"""
The long-horizon track's feature library (phase_2_summary.md Section 8,
step 3b's follow-on feature-builder step) -- scoped specifically to the
long-horizon track's validated signals. Kept separate from
pipeline/quant_features.py's QuantFeatureBuilder (next-day track) rather
than mutating it, same reasoning that kept that one separate from
TechnicalFeatureBuilder before it.

8 features per (ticker, decision_date), fixed regardless of which of the
three target horizons a given model run is graded against (decided
explicitly, not incidentally -- lets a regularized model test cross-
horizon hypotheses the rule-based pass never tried standalone, e.g. does
momentum_63d predict the 252-day return, matching guardrail 4's
"regularization, not manual per-signal backtesting"):
  - momentum_{63,126,252}d -- raw continuous trailing return at each
    lookback, from the validated long-horizon momentum grid. Not the
    rule's up/down call; mean-reversion needs no separate feature, since
    it's the literal sign-flip of momentum and a regularized model can
    learn a negative coefficient itself if reversion is real.
  - sma_ratio_200d -- from the validated 200-day trend filter.
  - extremes_proximity_252d -- from the validated 52-week high/low signal,
    already bounded [0, 1] by construction.
  - volatility_{63,126,252}d -- explicitly exploratory/unvalidated (same
    status as next-day's volatility features): the low-vol *signal* was
    never rule-tested standalone (small-universe caveat, phase_2_summary.md
    Section 8), but the underlying realized-volatility computation is
    already leakage-safe, well-tested code: this is a different claim from
    "safe to include," not "as well-grounded as the four above."

No cross-sectional/rotation feature: rotation is still unvalidated and
deferred to its own portfolio-evaluation session (Section 8, step 3b) --
including its precursor feature here would jump that gate.
"""

from .price_service import PriceLabelService

MOMENTUM_LOOKBACK_GRID = [63, 126, 252]
TREND_FILTER_WINDOW = 200
EXTREMES_WINDOW = 252
VOLATILITY_WINDOW_GRID = [63, 126, 252]  # exploratory/unvalidated


class LongHorizonFeatureBuilder:
    def __init__(self, price_service=None):
        self.price_service = price_service or PriceLabelService()

    def build_features(self, ticker, decision_date):
        """Returns the full 8-feature dict for (ticker, decision_date), or
        None if any signal lacks enough settled price history for this
        date -- most binding at momentum_252d/volatility_252d, which need a
        full trailing year."""
        features = {}

        for lookback in MOMENTUM_LOOKBACK_GRID:
            signal = self.price_service.get_momentum_signal(ticker, decision_date, lookback_days=lookback)
            if signal is None:
                return None
            features[f"momentum_{lookback}d"] = signal["return"]

        trend_signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=TREND_FILTER_WINDOW)
        if trend_signal is None:
            return None
        features[f"sma_ratio_{TREND_FILTER_WINDOW}d"] = trend_signal["ratio"]

        extremes_signal = self.price_service.get_52wk_extremes_signal(ticker, decision_date, window_days=EXTREMES_WINDOW)
        if extremes_signal is None:
            return None
        features[f"extremes_proximity_{EXTREMES_WINDOW}d"] = extremes_signal["proximity"]

        for window in VOLATILITY_WINDOW_GRID:
            signal = self.price_service.get_volatility_signal(ticker, decision_date, window_days=window)
            if signal is None:
                return None
            features[f"volatility_{window}d"] = signal["volatility"]

        return features
