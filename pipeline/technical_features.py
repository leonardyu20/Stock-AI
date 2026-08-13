"""
Continuous price-only features for ML, combining the three signals already
walk-forward tested individually as hand-coded rules (test_momentum_signal.py,
test_sma_ratio_signal.py, test_rsi_signal.py). Each rule lost to "always
predict up" on its own; feeding their underlying continuous values into a
classifier instead tests whether a learned combination -- and, for RSI, a
learned resolution of its contrarian-vs-momentum ambiguity -- does any
better than picking one rule by hand.

Windows are fixed at values already chosen in those earlier walk-forward
searches, not re-tuned here:
  - momentum: 10-session lookback (best worst-case fold among {1,3,5,10,20})
  - sma_ratio: 20-session window (best worst-case fold on the QQQ-relative
    label; a close second on raw direction)
  - rsi: 14-session window (the textbook default)
"""

from .price_service import PriceLabelService


class TechnicalFeatureBuilder:
    MOMENTUM_LOOKBACK_DAYS = 10
    SMA_WINDOW_DAYS = 20
    RSI_WINDOW_DAYS = 14

    def __init__(self, price_service=None):
        self.price_service = price_service or PriceLabelService()

    def build_features(self, ticker, decision_date):
        """Returns {"momentum_return", "sma_ratio", "rsi"}, or None if any
        underlying signal lacks enough settled price history for this date."""
        momentum = self.price_service.get_momentum_signal(ticker, decision_date, lookback_days=self.MOMENTUM_LOOKBACK_DAYS)
        sma = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=self.SMA_WINDOW_DAYS)
        rsi = self.price_service.get_rsi_signal(ticker, decision_date, window_days=self.RSI_WINDOW_DAYS)
        if momentum is None or sma is None or rsi is None:
            return None

        return {
            "momentum_return": momentum["return"],
            "sma_ratio": sma["ratio"],
            "rsi": rsi["rsi"],
        }
