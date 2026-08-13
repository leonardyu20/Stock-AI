"""
Price data: caching/fetching (cache.py) and label/signal computation
(labels.py), split by responsibility. Re-exports the public API so existing
`from prices import X` call sites don't need to know about the split.
"""

from .cache import PRICE_CACHE_PATH, get_trading_days, warm_price_cache
from .labels import (
    MARKET_CLOSE,
    MARKET_TZ,
    get_price_52wk_extremes_signal,
    get_price_label,
    get_price_macd_signal,
    get_price_momentum_signal,
    get_price_rsi_signal,
    get_price_sma_ratio_signal,
    get_price_volatility_signal,
    get_price_volume_ratio_signal,
    get_relative_price_label,
)

__all__ = [
    "PRICE_CACHE_PATH",
    "get_trading_days",
    "warm_price_cache",
    "MARKET_CLOSE",
    "MARKET_TZ",
    "get_price_52wk_extremes_signal",
    "get_price_label",
    "get_price_macd_signal",
    "get_price_momentum_signal",
    "get_price_rsi_signal",
    "get_price_sma_ratio_signal",
    "get_price_volatility_signal",
    "get_price_volume_ratio_signal",
    "get_relative_price_label",
]
