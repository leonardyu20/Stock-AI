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

    deadband: overrides the signal's own flat-zone threshold (otherwise
    get_price_momentum_signal defaults to config.DEADBAND internally, which
    is calibrated for next-day returns -- at a long-horizon lookback like
    252 days, that 0.5% threshold is too small to ever call "flat", silently
    always resolving to a direction. Needed by the long-horizon track
    (phase_2_summary.md Section 8, step 3b), which passes its own
    LONG_HORIZON_DEADBAND per lookback instead of leaving this at its
    next-day-scaled default.
    """

    def __init__(self, lookback_days=None, deadband=None, price_service=None):
        self._lookback_days_override = lookback_days
        self._deadband_override = deadband
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        lookback_days = self._lookback_days_override
        if lookback_days is None:
            lookback_days = config.LOOKBACK_DAYS
        kwargs = {"lookback_days": lookback_days}
        if self._deadband_override is not None:
            kwargs["deadband"] = self._deadband_override
        signal = self.price_service.get_momentum_signal(ticker, decision_date, **kwargs)
        if signal is None:
            return None
        return signal["label"]


class MeanReversionBaseline:
    """Predicts partial reversal from the prior-N-session price return --
    the opposite reading from MomentumBaseline at the same lookback: a
    stock that has significantly out/under-performed over the lookback is
    hypothesized to partially reverse over a similarly long subsequent
    horizon (De Bondt & Thaler-style reversal, at this project's
    data-feasible {63,126,252}-day grid rather than the classic multi-year
    formation/test window -- this dataset's ~13.5-year span can't support
    De Bondt & Thaler's original 3-5yr/3-5yr pairing with anywhere near
    enough independent samples; phase_2_summary.md Section 8, step 3b).
    Distinct mechanism from RsiContrarianBaseline's already-tested
    short-horizon contrarian reading, not a restatement of it.

    Reuses get_momentum_signal (same underlying trailing return) and just
    flips the resulting direction -- "flat" stays "flat", since a move too
    small to call a trend is also too small to call a reversal of one.
    Same deadband override as MomentumBaseline, for the same reason: at a
    252-day lookback, config.DEADBAND's next-day-scaled 0.5% threshold
    would never call "flat".
    """

    def __init__(self, lookback_days=None, deadband=None, price_service=None):
        self._lookback_days_override = lookback_days
        self._deadband_override = deadband
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        lookback_days = self._lookback_days_override
        if lookback_days is None:
            lookback_days = config.LOOKBACK_DAYS
        kwargs = {"lookback_days": lookback_days}
        if self._deadband_override is not None:
            kwargs["deadband"] = self._deadband_override
        signal = self.price_service.get_momentum_signal(ticker, decision_date, **kwargs)
        if signal is None:
            return None
        if signal["label"] == "up":
            return "down"
        if signal["label"] == "down":
            return "up"
        return "flat"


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


class MovingAverageCrossoverBaseline:
    """Predicts from a two-line moving-average crossover -- the classic
    swing-trading system (e.g. 10d vs. 20d, or 20d vs. 50d), distinct from
    SmaRatioBaseline's single-line price-vs-SMA reading: fast SMA above
    slow SMA -> "up" (bullish crossover state), fast below slow -> "down".
    Swing track only (phase_2_summary.md Section 8, step 3b).

    Reads both SMAs via get_sma_ratio_signal (deadband=0.0, so its own
    "flat" logic never fires -- we only want its "sma" value, not its
    label), rather than adding a new prices/labels.py function: the
    crossover ratio (fast_sma/slow_sma - 1) is a simple function of two
    already-computable SMAs, no new price-history logic needed.

    deadband here is on the crossover ratio itself, a different scale
    again from either a raw return or a single price-vs-SMA ratio --
    intentionally left at config.DEADBAND's default rather than
    recalibrated, matching how the long-horizon track's 200-day trend
    filter also left SmaRatioBaseline's own internal flat-call
    unrecalibrated: the up/down crossover call is this signal's actual
    hypothesis, "flat" is a rare secondary edge case, not worth a
    dedicated calibration pass.
    """

    def __init__(self, fast_window_days, slow_window_days, deadband=None, price_service=None):
        self.fast_window_days = fast_window_days
        self.slow_window_days = slow_window_days
        self._deadband_override = deadband
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        fast_signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=self.fast_window_days, deadband=0.0)
        slow_signal = self.price_service.get_sma_ratio_signal(ticker, decision_date, window_days=self.slow_window_days, deadband=0.0)
        if fast_signal is None or slow_signal is None:
            return None

        ratio = fast_signal["sma"] / slow_signal["sma"] - 1.0
        deadband = self._deadband_override if self._deadband_override is not None else config.DEADBAND
        if abs(ratio) < deadband:
            return "flat"
        return "up" if ratio > 0 else "down"


class MacdBaseline:
    """Predicts from a MACD crossover -- the standard swing-scale technical
    indicator, at its standard 12/26/9-day EMA parameterization. Swing
    track only (phase_2_summary.md Section 8, step 3b): MACD line above its
    own signal line -> "up" (bullish), below -> "down" (bearish) -- same
    crossover framing as MovingAverageCrossoverBaseline, just using EMAs.

    deadband is on histogram_ratio (already scale-free, see
    get_price_macd_signal), left at config.DEADBAND's default rather than
    recalibrated -- same reasoning as MovingAverageCrossoverBaseline: the
    up/down crossover call is the actual hypothesis, "flat" is a rare
    secondary edge case.
    """

    def __init__(self, fast=12, slow=26, signal=9, deadband=None, price_service=None):
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self._deadband_override = deadband
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        result = self.price_service.get_macd_signal(ticker, decision_date, fast=self.fast, slow=self.slow, signal=self.signal)
        if result is None:
            return None

        ratio = result["histogram_ratio"]
        deadband = self._deadband_override if self._deadband_override is not None else config.DEADBAND
        if abs(ratio) < deadband:
            return "flat"
        return "up" if ratio > 0 else "down"


class VolumeConfirmedBreakoutBaseline:
    """Predicts from a price breakout to a new N-day high/low, confirmed by
    above-(trailing-)average volume. Swing track only (phase_2_summary.md
    Section 8, step 3b). Literal "clearing a recent high/low": today's
    close IS the window's own high (proximity == 1.0) or low
    (proximity == 0.0) -- a genuine new extreme, not just "near" it the way
    Week52ProximityBaseline's tercile rule reads. No call otherwise, or
    when volume isn't above its own trailing average (volume_ratio <= 0)
    -- an unconfirmed breakout is not scored as a miss, it's excluded.

    No literature-specific volume multiplier (e.g. 1.5x average) is used,
    since none is locked in the summary -- kept to the simplest, most
    literal reading of "above average" rather than an arbitrary threshold.

    Reuses get_52wk_extremes_signal (already parameterized by window_days,
    despite the "52wk" name) and get_volume_ratio_signal directly -- no new
    prices/labels.py code needed, unlike MacdBaseline.
    """

    def __init__(self, window_days, price_service=None):
        self.window_days = window_days
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        extremes = self.price_service.get_52wk_extremes_signal(ticker, decision_date, window_days=self.window_days)
        volume = self.price_service.get_volume_ratio_signal(ticker, decision_date, window_days=self.window_days)
        if extremes is None or volume is None:
            return None
        if volume["ratio"] <= 0:
            return None  # not above-average volume -- unconfirmed, no call either way

        if extremes["proximity"] >= 1.0:
            return "up"
        if extremes["proximity"] <= 0.0:
            return "down"
        return None


class VolatilitySqueezeBaseline:
    """Predicts a breakout in the direction of recent momentum, but only
    when realized volatility has genuinely contracted -- "squeeze"
    (current short-window volatility below its own longer trailing
    baseline) gates WHETHER to call at all; direction comes from the same
    window's own momentum sign. Swing track only (phase_2_summary.md
    Section 8, step 3b).

    The pure literature claim (a volatility contraction precedes an
    expansion move) doesn't specify a direction on its own -- this combines
    it with a momentum reading the same way real systems like the TTM
    Squeeze pair a volatility gate with a momentum oscillator for
    direction, a design decision made explicit here since the candidate
    description under-specifies it.

    baseline_window = baseline_multiplier x the squeeze window, so "is this
    actually a contraction" is judged against a longer-run typical level
    tied to the same grid value, not an arbitrary separate constant.
    """

    def __init__(self, window_days, baseline_multiplier=3, deadband=None, price_service=None):
        self.window_days = window_days
        self.baseline_window_days = window_days * baseline_multiplier
        self._deadband_override = deadband
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        current_vol = self.price_service.get_volatility_signal(ticker, decision_date, window_days=self.window_days)
        baseline_vol = self.price_service.get_volatility_signal(ticker, decision_date, window_days=self.baseline_window_days)
        if current_vol is None or baseline_vol is None:
            return None
        if baseline_vol["volatility"] == 0 or current_vol["volatility"] >= baseline_vol["volatility"]:
            return None  # degenerate baseline, or no squeeze -- no contraction, no call

        kwargs = {"lookback_days": self.window_days}
        if self._deadband_override is not None:
            kwargs["deadband"] = self._deadband_override
        momentum = self.price_service.get_momentum_signal(ticker, decision_date, **kwargs)
        if momentum is None:
            return None
        return momentum["label"]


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


class Week52ProximityBaseline:
    """Predicts from proximity to the trailing N-session (default 252,
    "52-week") high/low -- the George & Hwang (2004) anomaly: stocks near
    their high tend to keep outperforming, near their low keep
    underperforming (anchoring, not the slow-diffusion mechanism behind
    classic momentum). Long-horizon track only (phase_2_summary.md Section
    8, step 3b).

    Ternary rule, only calling at the extremes -- same "abstain in the
    middle" pattern as RsiContrarianBaseline/RsiMomentumBaseline: proximity
    is naturally bounded in [0, 1] by construction (see
    get_price_52wk_extremes_signal), so top/bottom thirds of that fixed
    range are used directly as the tercile split, not an empirically-fit
    cutoff -- decided from the definition, not tuned to this data.
    """

    def __init__(self, window_days=252, price_service=None):
        self.window_days = window_days
        self.price_service = price_service or PriceLabelService()

    def predict(self, ticker, decision_date):
        signal = self.price_service.get_52wk_extremes_signal(ticker, decision_date, window_days=self.window_days)
        if signal is None:
            return None
        proximity = signal["proximity"]
        if proximity >= 2 / 3:
            return "up"
        if proximity <= 1 / 3:
            return "down"
        return None


class BaselineEvaluator:
    """Runs any Baseline strategy (predict(ticker, date) -> label or None) over
    a list of decision dates and reports aggregate hit/miss stats."""

    def __init__(self, prediction_evaluator=None, price_service=None):
        self.prediction_evaluator = prediction_evaluator or PredictionEvaluator()
        self.price_service = price_service or PriceLabelService()

    def evaluate(self, baseline, ticker, decision_dates, horizon_days=config.PREDICTION_HORIZON_DAYS, benchmark=None, deadband=None):
        """Scores `baseline`'s predictions against the realized label.

        benchmark: if given, baselines are scored against the relative-return
        label (sign(stock_return - benchmark_return), config.RELATIVE_RETURN_DEADBAND)
        instead of raw direction -- so a "no-news" baseline is compared on
        the exact task a classifier trained on that label variant is being
        evaluated against, not a different one.

        deadband: overrides the raw-direction label's own flat-zone
        threshold (ignored when benchmark is given, which always uses
        config.RELATIVE_RETURN_DEADBAND). Needed by the long-horizon track
        (phase_2_summary.md Section 8, step 3b): config.DEADBAND is
        calibrated for next-day returns, and reusing it at a 63-252-day
        horizon would almost never call a move "flat" -- LONG_HORIZON_DEADBAND
        is percentile-matched to this track's own return scale instead.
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
                label_deadband = deadband if deadband is not None else config.DEADBAND
                price_info = self.price_service.get_label(ticker, decision_date, horizon_days=horizon_days, deadband=label_deadband)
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
