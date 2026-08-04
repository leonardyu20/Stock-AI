"""
The main quant model's feature library (phase_2_summary.md Section 8, step 3)
-- scoped specifically to the next-day track. Kept separate from
pipeline/technical_features.py's TechnicalFeatureBuilder (the earlier, small
3-feature preliminary check) rather than mutating it.

16 features per (ticker, decision_date):
  - momentum_{1,3,5,10,20}d, sma_ratio_{5,10,20,50}d, rsi_{7,14,21}d -- the
    FULL grids walk-forward tested in Section 7 against the 1-day horizon,
    not a trimmed subset (an earlier draft trimmed these with no stated
    reason; corrected here).
  - volatility_{10,20}d, volume_ratio_20d -- explicitly exploratory/
    unvalidated (see get_price_volatility_signal/get_price_volume_ratio_signal
    docstrings): never walk-forward tested in this project, windows are
    round-number conventions, not evidence.
  - relative_momentum_10d -- cross-sectional, computed fresh per date from
    the given ticker pool's own momentum_10d values, never from a
    precomputed/global average (guardrail 14, phase_2_summary.md Section 9)
    -- an early or global average here would be genuine look-ahead leakage,
    not just an unvalidated feature.

Per guardrail 4 (Section 9), this full candidate bank is meant to be fed to
regularized models (L1 logistic regression / XGBoost) for selection, not
manually tested feature-by-feature against baseline.
"""

from .price_service import PriceLabelService

MOMENTUM_LOOKBACK_GRID = [1, 3, 5, 10, 20]
SMA_WINDOW_GRID = [5, 10, 20, 50]
RSI_WINDOW_GRID = [7, 14, 21]
VOLATILITY_WINDOW_GRID = [10, 20]
VOLUME_RATIO_WINDOW = 20
RELATIVE_MOMENTUM_WINDOW = 10  # must be a member of MOMENTUM_LOOKBACK_GRID -- reused, not recomputed


class QuantFeatureBuilder:
    def __init__(self, price_service=None):
        self.price_service = price_service or PriceLabelService()

    def _build_own_features(self, ticker, decision_date):
        """The 15 per-ticker features -- everything except relative_momentum,
        which needs the whole pool and is handled separately by
        build_features. Returns None if any signal lacks enough settled
        price history for this date."""
        features = {}

        for lookback in MOMENTUM_LOOKBACK_GRID:
            signal = self.price_service.get_momentum_signal(ticker, decision_date, lookback_days=lookback)
            if signal is None:
                return None
            features[f"momentum_{lookback}d"] = signal["return"]

        for window in SMA_WINDOW_GRID:
            signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=window)
            if signal is None:
                return None
            features[f"sma_ratio_{window}d"] = signal["ratio"]

        for window in RSI_WINDOW_GRID:
            signal = self.price_service.get_rsi_signal(ticker, decision_date, window_days=window)
            if signal is None:
                return None
            features[f"rsi_{window}d"] = signal["rsi"]

        for window in VOLATILITY_WINDOW_GRID:
            signal = self.price_service.get_volatility_signal(ticker, decision_date, window_days=window)
            if signal is None:
                return None
            features[f"volatility_{window}d"] = signal["volatility"]

        volume_signal = self.price_service.get_volume_ratio_signal(ticker, decision_date, window_days=VOLUME_RATIO_WINDOW)
        if volume_signal is None:
            return None
        features[f"volume_ratio_{VOLUME_RATIO_WINDOW}d"] = volume_signal["ratio"]

        return features

    def build_features(self, ticker, decision_date, pool_tickers=None):
        """Returns the full 16-feature dict for (ticker, decision_date), or
        None if any per-ticker signal lacks enough settled price history.

        pool_tickers: the ticker pool used for relative_momentum_10d. This
        date's pool average is computed here, fresh, from this date's own
        momentum_10d values across the pool -- never from a stored/global
        average (guardrail 14). Defaults to [ticker] alone (a degenerate
        "relative to itself" = 0.0) if not given, so this also works
        standalone outside the pooled model.
        """
        features = self._build_own_features(ticker, decision_date)
        if features is None:
            return None

        pool = pool_tickers or [ticker]
        pool_momentum = []
        for pool_ticker in pool:
            if pool_ticker == ticker:
                pool_momentum.append(features[f"momentum_{RELATIVE_MOMENTUM_WINDOW}d"])
                continue
            signal = self.price_service.get_momentum_signal(pool_ticker, decision_date, lookback_days=RELATIVE_MOMENTUM_WINDOW)
            if signal is not None:
                pool_momentum.append(signal["return"])
        if not pool_momentum:
            return None

        pool_mean_momentum = sum(pool_momentum) / len(pool_momentum)
        features[f"relative_momentum_{RELATIVE_MOMENTUM_WINDOW}d"] = (
            features[f"momentum_{RELATIVE_MOMENTUM_WINDOW}d"] - pool_mean_momentum
        )
        return features
