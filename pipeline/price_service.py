"""
Thin collaborator around prices.py for the pipeline/baseline layers.
"""

import config
from prices import (
    PRICE_CACHE_PATH,
    get_price_52wk_extremes_signal,
    get_price_label,
    get_price_macd_signal,
    get_price_momentum_signal,
    get_price_rsi_signal,
    get_price_sma_ratio_signal,
    get_price_volatility_signal,
    get_price_volume_ratio_signal,
    get_relative_price_label,
    get_trading_days,
    warm_price_cache,
)


class PriceLabelService:
    """Thin collaborator around prices.py -- gives pipeline/baseline code an
    injectable interface instead of importing yfinance-backed functions
    directly, so it can be faked in tests without hitting the network."""

    def get_label(self, ticker, T, horizon_days=1, deadband=config.DEADBAND):
        return get_price_label(ticker, T, horizon_days=horizon_days, deadband=deadband)

    def get_relative_label(self, ticker, benchmark, T, horizon_days=1, deadband=config.DEADBAND):
        return get_relative_price_label(ticker, benchmark, T, horizon_days=horizon_days, deadband=deadband)

    def get_momentum_signal(self, ticker, T, lookback_days=3, deadband=config.DEADBAND):
        return get_price_momentum_signal(ticker, T, lookback_days=lookback_days, deadband=deadband)

    def get_sma_ratio_signal(self, ticker, T, window_days=10, deadband=config.DEADBAND):
        return get_price_sma_ratio_signal(ticker, T, window_days=window_days, deadband=deadband)

    def get_rsi_signal(self, ticker, T, window_days=14, overbought=70, oversold=30):
        return get_price_rsi_signal(ticker, T, window_days=window_days, overbought=overbought, oversold=oversold)

    def get_volatility_signal(self, ticker, T, window_days=10):
        return get_price_volatility_signal(ticker, T, window_days=window_days)

    def get_volume_ratio_signal(self, ticker, T, window_days=20):
        return get_price_volume_ratio_signal(ticker, T, window_days=window_days)

    def get_52wk_extremes_signal(self, ticker, T, window_days=252):
        return get_price_52wk_extremes_signal(ticker, T, window_days=window_days)

    def get_macd_signal(self, ticker, T, fast=12, slow=26, signal=9):
        return get_price_macd_signal(ticker, T, fast=fast, slow=slow, signal=signal)

    def get_trading_days(self, ticker, start_date, end_date):
        return get_trading_days(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH)

    def warm_cache(self, ticker, start_date, end_date):
        return warm_price_cache(ticker, start_date, end_date, cache_path=PRICE_CACHE_PATH)
