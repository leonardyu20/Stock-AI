"""
No-news baselines that every real result must beat, plus the runner that
evaluates any of them over a set of decision dates.
"""

import random

import config
from .evaluation import PredictionEvaluator
from .price_service import PriceLabelService


class RandomBaseline:
    """Predicts up/down uniformly at random."""

    def __init__(self, rng=None):
        self.rng = rng or random.choice

    def predict(self, ticker, decision_date):
        return self.rng(["up", "down"])


class AlwaysUpBaseline:
    """Predicts up every time -- often a strong baseline since markets drift up."""

    def predict(self, ticker, decision_date):
        return "up"


class MomentumBaseline:
    """Predicts from the prior-N-session price momentum, no news involved.

    If no explicit lookback_days is given, reads the current config.LOOKBACK_DAYS
    setting on each call (matching the grid search, which mutates that setting
    between sweeps and expects the momentum baseline to track it).
    """

    def __init__(self, lookback_days=None, price_service=None):
        self._lookback_days_override = lookback_days
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        lookback_days = self._lookback_days_override
        if lookback_days is None:
            lookback_days = config.LOOKBACK_DAYS
        signal = self.price_service.get_momentum_signal(ticker, decision_date, lookback_days=lookback_days)
        if signal is None:
            return None
        return signal["label"]


class SmaRatioBaseline:
    """Predicts from whether price is above/below its own trailing N-session
    average, no news involved -- price > SMA -> "up", price < SMA -> "down".

    If no explicit window_days is given, reads the current config.LOOKBACK_DAYS
    setting on each call, matching MomentumBaseline's default behavior so
    both price-only signals can share a sweep loop.
    """

    def __init__(self, window_days=None, price_service=None):
        self._window_days_override = window_days
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        window_days = self._window_days_override
        if window_days is None:
            window_days = config.LOOKBACK_DAYS
        signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=window_days)
        if signal is None:
            return None
        return signal["label"]


class RsiContrarianBaseline:
    """Predicts mean-reversion from RSI's overbought/oversold extremes -- the
    traditional technical-analysis reading: overbought (RSI >= 70) predicts a
    pullback ("down"), oversold (RSI <= 30) predicts a bounce ("up"). Returns
    None (no call, excluded from evaluation) in RSI's neutral zone, since the
    indicator is only meaningful at its extremes.

    Tested alongside RsiMomentumBaseline as one planned comparison of RSI's
    two possible interpretations, decided before running either -- not
    picked after seeing which one performs better.
    """

    def __init__(self, window_days=None, price_service=None):
        self._window_days_override = window_days
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        window_days = self._window_days_override
        if window_days is None:
            window_days = config.LOOKBACK_DAYS
        signal = self.price_service.get_rsi_signal(ticker, decision_date, window_days=window_days)
        if signal is None:
            return None
        if signal["regime"] == "overbought":
            return "down"
        if signal["regime"] == "oversold":
            return "up"
        return None


class RsiMomentumBaseline:
    """Predicts continuation from RSI's overbought/oversold extremes -- the
    opposite reading from RsiContrarianBaseline: overbought predicts
    continued strength ("up"), oversold predicts continued weakness
    ("down"). See RsiContrarianBaseline's docstring for why both are tested.
    """

    def __init__(self, window_days=None, price_service=None):
        self._window_days_override = window_days
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        window_days = self._window_days_override
        if window_days is None:
            window_days = config.LOOKBACK_DAYS
        signal = self.price_service.get_rsi_signal(ticker, decision_date, window_days=window_days)
        if signal is None:
            return None
        if signal["regime"] == "overbought":
            return "up"
        if signal["regime"] == "oversold":
            return "down"
        return None


class BaselineEvaluator:
    """Runs any Baseline strategy (predict(ticker, date) -> label or None) over
    a list of decision dates and reports aggregate hit/miss stats."""

    def __init__(self, prediction_evaluator=None, price_service=None):
        self.prediction_evaluator = prediction_evaluator or PredictionEvaluator()
        self.price_service = price_service or PriceLabelService()

    def evaluate(self, baseline, ticker, decision_dates, horizon_days=config.PREDICTION_HORIZON_DAYS, benchmark=None):
        """Scores `baseline`'s predictions against the realized label.

        benchmark: if given, baselines are scored against the relative-return
        label (sign(stock_return - benchmark_return), config.RELATIVE_RETURN_DEADBAND)
        instead of raw direction -- so a "no-news" baseline is compared on
        the exact task a classifier trained on that label variant is being
        evaluated against, not a different one.
        """
        success_count = 0
        sample_count = 0
        for decision_date in decision_dates:
            prediction = baseline.predict(ticker, decision_date)
            if prediction is None:
                continue

            if benchmark:
                price_info = self.price_service.get_relative_label(
                    ticker, benchmark, decision_date, horizon_days=horizon_days,
                    deadband=config.RELATIVE_RETURN_DEADBAND,
                )
            else:
                price_info = self.price_service.get_label(ticker, decision_date, horizon_days=horizon_days)
            if price_info is None:
                continue

            comparison = self.prediction_evaluator.compare(prediction, price_info["label"])
            sample_count += 1
            if comparison.get("matched"):
                success_count += 1

        success_rate = (success_count / sample_count) if sample_count else 0.0
        return {
            "sample_count": sample_count,
            "success_count": success_count,
            "success_rate": success_rate,
        }
