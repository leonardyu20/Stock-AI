import unittest
from unittest.mock import patch

import config
from pipeline.baselines import (
    AlwaysUpBaseline,
    BaselineEvaluator,
    MacdBaseline,
    MeanReversionBaseline,
    MomentumBaseline,
    MovingAverageCrossoverBaseline,
    RandomBaseline,
    RsiContrarianBaseline,
    RsiMomentumBaseline,
    SmaRatioBaseline,
    VolatilitySqueezeBaseline,
    VolumeConfirmedBreakoutBaseline,
    Week52ProximityBaseline,
)


class BaselineEvaluatorTests(unittest.TestCase):
    def test_evaluate_random_baseline_reports_success_rate(self):
        with patch("pipeline.price_service.get_price_label") as price_label:
            price_label.side_effect = [
                {"label": "up", "return": 0.1},
                {"label": "down", "return": -0.1},
            ]

            baseline = RandomBaseline(rng=lambda choices: "up")
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_evaluate_price_momentum_baseline_reports_success_rate(self):
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
            momentum_signal.side_effect = [
                {"label": "up", "return": 0.02},
                {"label": "down", "return": -0.01},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "down", "return": -0.01},
            ]

            summary = BaselineEvaluator().evaluate(MomentumBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_evaluate_sma_ratio_baseline_reports_success_rate(self):
        with patch("pipeline.price_service.get_price_sma_ratio_signal") as sma_signal, patch("pipeline.price_service.get_price_label") as price_label:
            sma_signal.side_effect = [
                {"label": "up", "ratio": 0.02},
                {"label": "down", "ratio": -0.01},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "down", "return": -0.01},
            ]

            summary = BaselineEvaluator().evaluate(SmaRatioBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)

    def test_rsi_contrarian_baseline_predicts_pullback_on_overbought_and_bounce_on_oversold(self):
        with patch("pipeline.price_service.get_price_rsi_signal") as rsi_signal, patch("pipeline.price_service.get_price_label") as price_label:
            rsi_signal.side_effect = [
                {"regime": "overbought", "rsi": 80.0},
                {"regime": "oversold", "rsi": 10.0},
                {"regime": "neutral", "rsi": 50.0},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "up", "return": 0.01},
                {"label": "up", "return": 0.01},
            ]

            summary = BaselineEvaluator().evaluate(
                RsiContrarianBaseline(), "NVDA", ["2026-06-03", "2026-06-04", "2026-06-05"],
            )

        # The neutral-regime day returns no prediction, so it's excluded
        # from the sample entirely, not scored as a miss.
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 2)
        self.assertEqual(summary["success_rate"], 1.0)

    def test_rsi_momentum_baseline_predicts_continuation_on_overbought_and_oversold(self):
        with patch("pipeline.price_service.get_price_rsi_signal") as rsi_signal, patch("pipeline.price_service.get_price_label") as price_label:
            rsi_signal.side_effect = [
                {"regime": "overbought", "rsi": 80.0},
                {"regime": "oversold", "rsi": 10.0},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "up", "return": 0.01},
            ]

            summary = BaselineEvaluator().evaluate(RsiMomentumBaseline(), "NVDA", ["2026-06-03", "2026-06-04"])

        # RsiMomentumBaseline predicts the opposite direction of
        # RsiContrarianBaseline for the same regimes, so both mocked days miss.
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 0)
        self.assertEqual(summary["success_rate"], 0.0)

    def test_momentum_baseline_passes_through_deadband_override(self):
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
            momentum_signal.return_value = {"label": "up", "return": 0.08}
            price_label.return_value = {"label": "up", "return": 0.09}

            BaselineEvaluator().evaluate(MomentumBaseline(lookback_days=63, deadband=0.067), "NVDA", ["2026-06-03"])

        momentum_signal.assert_called_once_with("NVDA", "2026-06-03", lookback_days=63, deadband=0.067)

    def test_momentum_baseline_uses_price_service_default_deadband_when_not_overridden(self):
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
            momentum_signal.return_value = {"label": "up", "return": 0.01}
            price_label.return_value = {"label": "up", "return": 0.01}

            BaselineEvaluator().evaluate(MomentumBaseline(lookback_days=5), "NVDA", ["2026-06-03"])

        momentum_signal.assert_called_once_with("NVDA", "2026-06-03", lookback_days=5, deadband=config.DEADBAND)

    def test_mean_reversion_baseline_flips_momentum_direction(self):
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
            momentum_signal.side_effect = [
                {"label": "up", "return": 0.3},
                {"label": "down", "return": -0.3},
                {"label": "flat", "return": 0.001},
            ]
            price_label.side_effect = [
                {"label": "down", "return": -0.02},
                {"label": "up", "return": 0.01},
                {"label": "flat", "return": 0.0},
            ]

            summary = BaselineEvaluator().evaluate(
                MeanReversionBaseline(lookback_days=252, deadband=0.211),
                "NVDA", ["2026-06-01", "2026-06-02", "2026-06-03"],
            )

        # Momentum said up/down/flat; reversal flips to down/up/flat, and
        # all three happen to match the (mocked) realized label.
        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["success_count"], 3)

    def test_mean_reversion_baseline_passes_through_deadband_override(self):
        with patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, patch("pipeline.price_service.get_price_label") as price_label:
            momentum_signal.return_value = {"label": "up", "return": 0.3}
            price_label.return_value = {"label": "down", "return": -0.02}

            BaselineEvaluator().evaluate(MeanReversionBaseline(lookback_days=63, deadband=0.067), "NVDA", ["2026-06-03"])

        momentum_signal.assert_called_once_with("NVDA", "2026-06-03", lookback_days=63, deadband=0.067)

    def test_ma_crossover_baseline_predicts_up_when_fast_sma_above_slow(self):
        with patch("pipeline.price_service.get_price_sma_ratio_signal") as sma_signal, patch("pipeline.price_service.get_price_label") as price_label:
            sma_signal.side_effect = [
                {"sma": 110.0, "label": "up", "ratio": 0.0},   # fast (10d)
                {"sma": 100.0, "label": "up", "ratio": 0.0},   # slow (20d)
            ]
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = MovingAverageCrossoverBaseline(fast_window_days=10, slow_window_days=20)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["success_count"], 1)  # fast > slow -> "up", matches mocked "up" label

    def test_ma_crossover_baseline_predicts_down_when_fast_sma_below_slow(self):
        with patch("pipeline.price_service.get_price_sma_ratio_signal") as sma_signal, patch("pipeline.price_service.get_price_label") as price_label:
            sma_signal.side_effect = [
                {"sma": 90.0, "label": "down", "ratio": 0.0},   # fast (10d)
                {"sma": 100.0, "label": "down", "ratio": 0.0},  # slow (20d)
            ]
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = MovingAverageCrossoverBaseline(fast_window_days=10, slow_window_days=20)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["success_count"], 0)  # fast < slow -> "down", misses mocked "up" label

    def test_ma_crossover_baseline_none_when_either_window_unavailable(self):
        with patch("pipeline.price_service.get_price_sma_ratio_signal") as sma_signal, patch("pipeline.price_service.get_price_label") as price_label:
            sma_signal.side_effect = [{"sma": 100.0, "label": "up", "ratio": 0.0}, None]
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = MovingAverageCrossoverBaseline(fast_window_days=10, slow_window_days=20)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 0)  # no prediction -> excluded, not a miss

    def test_ma_crossover_baseline_passes_through_deadband_override(self):
        with patch("pipeline.price_service.get_price_sma_ratio_signal") as sma_signal, patch("pipeline.price_service.get_price_label") as price_label:
            sma_signal.side_effect = [{"sma": 110.0, "label": "up", "ratio": 0.0}, {"sma": 100.0, "label": "up", "ratio": 0.0}]
            price_label.return_value = {"label": "up", "return": 0.02}

            BaselineEvaluator().evaluate(
                MovingAverageCrossoverBaseline(fast_window_days=10, slow_window_days=20, deadband=0.02),
                "NVDA", ["2026-06-03"],
            )

        sma_signal.assert_any_call("NVDA", "2026-06-03", window_days=10, deadband=0.0)
        sma_signal.assert_any_call("NVDA", "2026-06-03", window_days=20, deadband=0.0)

    def test_macd_baseline_predicts_up_when_macd_above_signal_line(self):
        with patch("pipeline.price_service.get_price_macd_signal") as macd_signal, patch("pipeline.price_service.get_price_label") as price_label:
            macd_signal.return_value = {"macd": 1.0, "signal_line": 0.5, "histogram_ratio": 0.02}
            price_label.return_value = {"label": "up", "return": 0.02}

            summary = BaselineEvaluator().evaluate(MacdBaseline(), "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["success_count"], 1)

    def test_macd_baseline_predicts_down_when_macd_below_signal_line(self):
        with patch("pipeline.price_service.get_price_macd_signal") as macd_signal, patch("pipeline.price_service.get_price_label") as price_label:
            macd_signal.return_value = {"macd": -1.0, "signal_line": -0.5, "histogram_ratio": -0.02}
            price_label.return_value = {"label": "up", "return": 0.02}

            summary = BaselineEvaluator().evaluate(MacdBaseline(), "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["success_count"], 0)

    def test_macd_baseline_none_when_signal_unavailable(self):
        with patch("pipeline.price_service.get_price_macd_signal", return_value=None), patch("pipeline.price_service.get_price_label") as price_label:
            price_label.return_value = {"label": "up", "return": 0.02}
            summary = BaselineEvaluator().evaluate(MacdBaseline(), "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 0)

    def test_volume_confirmed_breakout_predicts_up_on_new_high_with_volume(self):
        with patch("pipeline.price_service.get_price_52wk_extremes_signal") as extremes_signal, \
                patch("pipeline.price_service.get_price_volume_ratio_signal") as volume_signal, \
                patch("pipeline.price_service.get_price_label") as price_label:
            extremes_signal.return_value = {"proximity": 1.0}
            volume_signal.return_value = {"ratio": 0.3}
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = VolumeConfirmedBreakoutBaseline(window_days=20)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["success_count"], 1)

    def test_volume_confirmed_breakout_no_call_when_volume_not_confirmed(self):
        with patch("pipeline.price_service.get_price_52wk_extremes_signal") as extremes_signal, \
                patch("pipeline.price_service.get_price_volume_ratio_signal") as volume_signal, \
                patch("pipeline.price_service.get_price_label") as price_label:
            extremes_signal.return_value = {"proximity": 1.0}  # new high...
            volume_signal.return_value = {"ratio": -0.1}       # ...but below-average volume
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = VolumeConfirmedBreakoutBaseline(window_days=20)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 0)  # unconfirmed -- excluded, not a miss

    def test_volume_confirmed_breakout_no_call_when_not_at_an_extreme(self):
        with patch("pipeline.price_service.get_price_52wk_extremes_signal") as extremes_signal, \
                patch("pipeline.price_service.get_price_volume_ratio_signal") as volume_signal, \
                patch("pipeline.price_service.get_price_label") as price_label:
            extremes_signal.return_value = {"proximity": 0.5}  # mid-range, not a breakout
            volume_signal.return_value = {"ratio": 0.5}
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = VolumeConfirmedBreakoutBaseline(window_days=20)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 0)

    def test_volatility_squeeze_predicts_momentum_direction_when_vol_contracted(self):
        with patch("pipeline.price_service.get_price_volatility_signal") as vol_signal, \
                patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, \
                patch("pipeline.price_service.get_price_label") as price_label:
            vol_signal.side_effect = [
                {"volatility": 0.01},  # current (short window) -- contracted
                {"volatility": 0.03},  # baseline (long window) -- higher
            ]
            momentum_signal.return_value = {"label": "up", "return": 0.02}
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = VolatilitySqueezeBaseline(window_days=10)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["success_count"], 1)
        vol_signal.assert_any_call("NVDA", "2026-06-03", window_days=10)
        vol_signal.assert_any_call("NVDA", "2026-06-03", window_days=30)  # 3x baseline_multiplier default

    def test_volatility_squeeze_no_call_when_volatility_has_not_contracted(self):
        with patch("pipeline.price_service.get_price_volatility_signal") as vol_signal, \
                patch("pipeline.price_service.get_price_momentum_signal") as momentum_signal, \
                patch("pipeline.price_service.get_price_label") as price_label:
            vol_signal.side_effect = [
                {"volatility": 0.05},  # current -- NOT below baseline
                {"volatility": 0.03},  # baseline
            ]
            momentum_signal.return_value = {"label": "up", "return": 0.02}
            price_label.return_value = {"label": "up", "return": 0.02}

            baseline = VolatilitySqueezeBaseline(window_days=10)
            summary = BaselineEvaluator().evaluate(baseline, "NVDA", ["2026-06-03"])

        self.assertEqual(summary["sample_count"], 0)  # no squeeze -- excluded, not a miss
        momentum_signal.assert_not_called()  # gate fails before momentum is even read

    def test_week52_proximity_baseline_predicts_up_near_high_and_down_near_low(self):
        with patch("pipeline.price_service.get_price_52wk_extremes_signal") as extremes_signal, patch("pipeline.price_service.get_price_label") as price_label:
            extremes_signal.side_effect = [
                {"proximity": 0.95},  # top tercile -> up
                {"proximity": 0.05},  # bottom tercile -> down
                {"proximity": 0.5},   # middle third -> no call
            ]
            price_label.side_effect = [
                {"label": "up", "return": 0.1},
                {"label": "up", "return": 0.1},
                {"label": "up", "return": 0.1},
            ]

            summary = BaselineEvaluator().evaluate(
                Week52ProximityBaseline(), "NVDA", ["2026-06-01", "2026-06-02", "2026-06-03"],
            )

        # The middle-third day returns no prediction, so it's excluded from
        # the sample entirely, not scored as a miss.
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)  # only the near-high "up" call matches

    def test_evaluate_uses_relative_label_when_benchmark_given(self):
        with patch("pipeline.price_service.get_price_label", side_effect=AssertionError("should use the relative path")), \
                patch("pipeline.price_service.get_relative_price_label") as relative_label:
            relative_label.side_effect = [
                {"label": "up", "return": 0.01},
                {"label": "down", "return": -0.02},
            ]

            baseline = AlwaysUpBaseline()
            summary = BaselineEvaluator().evaluate(
                baseline, "NVDA", ["2026-06-03", "2026-06-04"], benchmark="QQQ",
            )

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(relative_label.call_args.args[:3], ("NVDA", "QQQ", "2026-06-04"))

    def test_evaluate_passes_through_deadband_override_to_the_raw_label(self):
        with patch("pipeline.price_service.get_price_label") as price_label:
            price_label.return_value = {"label": "up", "return": 0.1}

            BaselineEvaluator().evaluate(AlwaysUpBaseline(), "NVDA", ["2026-06-03"], horizon_days=252, deadband=0.211)

        price_label.assert_called_once_with("NVDA", "2026-06-03", horizon_days=252, deadband=0.211)

    def test_evaluate_defaults_to_config_deadband_when_not_overridden(self):
        with patch("pipeline.price_service.get_price_label") as price_label:
            price_label.return_value = {"label": "up", "return": 0.01}

            BaselineEvaluator().evaluate(AlwaysUpBaseline(), "NVDA", ["2026-06-03"])

        price_label.assert_called_once_with("NVDA", "2026-06-03", horizon_days=1, deadband=config.DEADBAND)


if __name__ == "__main__":
    unittest.main()
