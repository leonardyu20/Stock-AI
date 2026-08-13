import os
import statistics
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

import pandas as pd

import database
import prices


class PriceCacheAndLabelTests(unittest.TestCase):
    def test_price_cache_warms_and_reuses_open_close_bars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = os.path.join(temp_dir, "price_cache.db")
            dates = pd.bdate_range("2026-05-01", "2026-06-30")
            frame = pd.DataFrame(
                {
                    "Open": [100.0 + index for index in range(len(dates))],
                    "Close": [100.5 + index for index in range(len(dates))],
                    "Volume": [1_000_000 + index for index in range(len(dates))],
                },
                index=dates,
            )

            with patch("prices.cache.yf.download", return_value=frame) as mocked_download:
                warmed = prices.warm_price_cache("NVDA", "2026-05-01", "2026-06-30", cache_path=cache_path)

            self.assertEqual(list(warmed.columns), ["Open", "Close", "Volume"])
            self.assertEqual(mocked_download.call_count, 1)
            self.assertTrue(os.path.exists(cache_path))

            conn = database.connect(cache_path)
            june_second = conn.execute(
                "SELECT open, close, volume FROM price_bars WHERE ticker = ? AND date = ?", ("NVDA", "2026-06-02")
            ).fetchone()
            june_third = conn.execute(
                "SELECT open, close, volume FROM price_bars WHERE ticker = ? AND date = ?", ("NVDA", "2026-06-03")
            ).fetchone()
            self.assertEqual(june_second["open"], 122.0)
            self.assertEqual(june_second["close"], 122.5)
            self.assertEqual(june_second["volume"], 1_000_022)
            self.assertEqual(june_third["open"], 123.0)
            self.assertEqual(june_third["close"], 123.5)
            self.assertEqual(june_third["volume"], 1_000_023)

            with patch("prices.cache.yf.download", side_effect=AssertionError("yfinance should not be called again")):
                label = prices.get_price_label("NVDA", "2026-06-02", horizon_days=1, cache_path=cache_path)

            self.assertEqual(label["ref_close"], 122.5)
            self.assertEqual(label["future_close"], 123.5)
            self.assertEqual(label["ref_open"], 122.0)
            self.assertEqual(label["future_open"], 123.0)

    def test_price_label_uses_next_trading_day_for_non_trading_dates(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0],
                "Close": [100.5, 101.5, 102.5],
            },
            index=pd.Index([
                datetime(2026, 6, 5).date(),
                datetime(2026, 6, 8).date(),
                datetime(2026, 6, 9).date(),
            ]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            label = prices.get_price_label("NVDA", "2026-06-07", horizon_days=1)
            momentum = prices.get_price_momentum_signal("NVDA", "2026-06-07", lookback_days=1)

        self.assertEqual(label["ref_date"], "2026-06-08")
        self.assertEqual(label["future_date"], "2026-06-09")
        self.assertEqual(momentum["reference_date"], "2026-06-08")
        self.assertEqual(momentum["prior_date"], "2026-06-05")

    def test_sma_ratio_signal_computes_price_relative_to_trailing_average(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0, 103.0],
                "Close": [100.0, 102.0, 104.0, 90.0],
            },
            index=pd.Index([
                datetime(2026, 6, 1).date(),
                datetime(2026, 6, 2).date(),
                datetime(2026, 6, 3).date(),
                datetime(2026, 6, 4).date(),
            ]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_sma_ratio_signal("NVDA", "2026-06-04", window_days=4, deadband=0.0)

        sma = (100.0 + 102.0 + 104.0 + 90.0) / 4  # 99.0
        expected_ratio = 90.0 / sma - 1.0
        self.assertAlmostEqual(signal["sma"], sma)
        self.assertAlmostEqual(signal["ratio"], expected_ratio)
        self.assertEqual(signal["reference_date"], "2026-06-04")
        self.assertEqual(signal["label"], "down")

    def test_52wk_extremes_signal_computes_proximity_to_trailing_high_low(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0, 103.0],
                "Close": [90.0, 110.0, 95.0, 100.0],
            },
            index=pd.Index([
                datetime(2026, 6, 1).date(),
                datetime(2026, 6, 2).date(),
                datetime(2026, 6, 3).date(),
                datetime(2026, 6, 4).date(),
            ]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_52wk_extremes_signal("NVDA", "2026-06-04", window_days=4)

        # window high/low include the reference session itself: high=110
        # (06-02), low=90 (06-01), reference close=100.
        expected_proximity = (100.0 - 90.0) / (110.0 - 90.0)
        self.assertAlmostEqual(signal["proximity"], expected_proximity)
        self.assertEqual(signal["window_high"], 110.0)
        self.assertEqual(signal["window_low"], 90.0)
        self.assertEqual(signal["reference_date"], "2026-06-04")

    def test_macd_signal_computes_ema_crossover_histogram(self):
        # Hand-verified via an independent re-implementation of the same
        # seeded-EMA formula (not just re-running the production code) --
        # see the session notes: fast=2, slow=3, signal=2 with this exact
        # 14-session closes series.
        closes = [
            100.0, 99.26682935383214, 97.32277357130366, 98.87931488258263,
            96.38636888925544, 97.13754291940226, 96.69736533779036,
            94.1033578112133, 94.65540794353925, 91.91787755263314,
            91.95339733826984, 89.44238530329217, 87.07737639669922, 87.04901072069681,
        ]
        frame = pd.DataFrame(
            {"Open": closes, "Close": closes},
            index=pd.Index([datetime(2026, 1, day).date() for day in range(1, len(closes) + 1)]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_macd_signal("NVDA", "2026-01-14", fast=2, slow=3, signal=2)

        self.assertAlmostEqual(signal["macd"], -0.6404012456636394)
        self.assertAlmostEqual(signal["signal_line"], -0.6988572522314673)
        self.assertAlmostEqual(signal["histogram_ratio"], 0.0006637752044493399)
        self.assertEqual(signal["reference_date"], "2026-01-14")

    def test_macd_signal_none_when_insufficient_history(self):
        # buffer_sessions = slow*4 + signal = 3*4+2 = 14 -- one session
        # short of that minimum.
        closes = [100.0 + i for i in range(13)]
        frame = pd.DataFrame(
            {"Open": closes, "Close": closes},
            index=pd.Index([datetime(2026, 1, day).date() for day in range(1, len(closes) + 1)]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_macd_signal("NVDA", "2026-01-13", fast=2, slow=3, signal=2)

        self.assertIsNone(signal)

    def test_52wk_extremes_signal_none_when_window_is_flat(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 100.0],
                "Close": [100.0, 100.0],
            },
            index=pd.Index([
                datetime(2026, 6, 1).date(),
                datetime(2026, 6, 2).date(),
            ]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_52wk_extremes_signal("NVDA", "2026-06-02", window_days=2)

        self.assertIsNone(signal)  # degenerate window (high == low) -- proximity undefined

    def test_52wk_extremes_signal_none_when_insufficient_history(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "Close": [100.0, 102.0],
            },
            index=pd.Index([
                datetime(2026, 6, 1).date(),
                datetime(2026, 6, 2).date(),
            ]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_52wk_extremes_signal("NVDA", "2026-06-02", window_days=5)

        self.assertIsNone(signal)

    def test_sma_ratio_signal_none_when_insufficient_history(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "Close": [100.0, 102.0],
            },
            index=pd.Index([
                datetime(2026, 6, 1).date(),
                datetime(2026, 6, 2).date(),
            ]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_sma_ratio_signal("NVDA", "2026-06-02", window_days=5)

        self.assertIsNone(signal)

    def _rsi_frame(self, closes):
        return pd.DataFrame(
            {
                "Open": closes,
                "Close": closes,
            },
            index=pd.Index([datetime(2026, 6, day).date() for day in range(1, len(closes) + 1)]),
        )

    def test_rsi_signal_is_overbought_when_all_changes_are_gains(self):
        frame = self._rsi_frame([100.0, 101.0, 102.0, 103.0, 104.0])  # 4 straight gains

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_rsi_signal("NVDA", "2026-06-05", window_days=4)

        self.assertEqual(signal["rsi"], 100.0)
        self.assertEqual(signal["regime"], "overbought")

    def test_rsi_signal_is_oversold_when_all_changes_are_losses(self):
        frame = self._rsi_frame([104.0, 103.0, 102.0, 101.0, 100.0])  # 4 straight losses

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_rsi_signal("NVDA", "2026-06-05", window_days=4)

        self.assertEqual(signal["rsi"], 0.0)
        self.assertEqual(signal["regime"], "oversold")

    def test_rsi_signal_is_neutral_when_gains_and_losses_balance(self):
        frame = self._rsi_frame([100.0, 101.0, 100.0, 101.0, 100.0])  # alternating +1/-1

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_rsi_signal("NVDA", "2026-06-05", window_days=4)

        self.assertEqual(signal["rsi"], 50.0)
        self.assertEqual(signal["regime"], "neutral")

    def test_rsi_signal_is_neutral_when_price_never_moves(self):
        frame = self._rsi_frame([100.0, 100.0, 100.0, 100.0, 100.0])  # no changes at all

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_rsi_signal("NVDA", "2026-06-05", window_days=4)

        self.assertEqual(signal["rsi"], 50.0)
        self.assertEqual(signal["regime"], "neutral")

    def test_rsi_signal_none_when_insufficient_history(self):
        frame = self._rsi_frame([100.0, 101.0, 102.0])  # only 2 changes, window_days=4 needs 5 closes

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_rsi_signal("NVDA", "2026-06-03", window_days=4)

        self.assertIsNone(signal)

    def test_volatility_signal_computes_population_stdev_of_daily_returns(self):
        closes = [100.0, 105.0, 100.0, 105.0, 100.0]
        frame = self._rsi_frame(closes)  # window_days=4 -> 4 daily returns

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_volatility_signal("NVDA", "2026-06-05", window_days=4)

        daily_returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
        self.assertAlmostEqual(signal["volatility"], statistics.pstdev(daily_returns))
        self.assertEqual(signal["window_days"], 4)

    def test_volatility_signal_none_when_insufficient_history(self):
        frame = self._rsi_frame([100.0, 101.0, 102.0])  # only 2 changes, window_days=4 needs 5 closes

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_volatility_signal("NVDA", "2026-06-03", window_days=4)

        self.assertIsNone(signal)

    def test_volume_ratio_signal_computes_ratio_to_trailing_average(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
                "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
                "Volume": [1000, 1100, 1200, 1300, 1400],
            },
            index=pd.Index([datetime(2026, 6, day).date() for day in range(1, 6)]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_volume_ratio_signal("NVDA", "2026-06-05", window_days=4)

        self.assertEqual(signal["average_volume"], 1250.0)
        self.assertEqual(signal["reference_volume"], 1400.0)
        self.assertAlmostEqual(signal["ratio"], 1400.0 / 1250.0 - 1.0)

    def test_volume_ratio_signal_none_when_window_has_legacy_null_volume(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0, 103.0],
                "Close": [100.5, 101.5, 102.5, 103.5],
                "Volume": [1000, None, 1200, 1300],
            },
            index=pd.Index([datetime(2026, 6, day).date() for day in range(1, 5)]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_volume_ratio_signal("NVDA", "2026-06-04", window_days=4)

        self.assertIsNone(signal)

    def test_volume_ratio_signal_none_when_insufficient_history(self):
        frame = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "Close": [100.5, 101.5],
                "Volume": [1000, 1100],
            },
            index=pd.Index([datetime(2026, 6, day).date() for day in range(1, 3)]),
        )

        with patch("prices.labels._download_daily", return_value=frame):
            signal = prices.get_price_volume_ratio_signal("NVDA", "2026-06-02", window_days=4)

        self.assertIsNone(signal)


def _fake_price_info(ticker, ret, ref_date="2026-06-02", future_date="2026-06-03"):
    return {
        "ticker": ticker,
        "T": "2026-06-02T16:00:00-04:00",
        "ref_date": ref_date,
        "ref_open": 100.0,
        "ref_close": 100.0,
        "future_date": future_date,
        "future_open": 100.0,
        "future_close": 100.0 * (1 + ret),
        "return": ret,
        "label": "up" if ret > 0 else "down",
    }


class RelativePriceLabelTests(unittest.TestCase):
    def test_relative_label_is_up_when_stock_outperforms_benchmark(self):
        def fake_get_price_label(ticker, T, horizon_days=1, deadband=0.0, cache_path=None):
            return _fake_price_info(ticker, 0.02 if ticker == "NVDA" else 0.005)

        with patch("prices.labels.get_price_label", side_effect=fake_get_price_label):
            result = prices.get_relative_price_label("NVDA", "QQQ", "2026-06-02", horizon_days=1, deadband=0.005)

        self.assertAlmostEqual(result["return"], 0.015)
        self.assertEqual(result["label"], "up")
        self.assertEqual(result["stock_return"], 0.02)
        self.assertEqual(result["benchmark_return"], 0.005)

    def test_relative_label_is_down_when_stock_underperforms_benchmark(self):
        def fake_get_price_label(ticker, T, horizon_days=1, deadband=0.0, cache_path=None):
            return _fake_price_info(ticker, 0.01 if ticker == "NVDA" else 0.02)

        with patch("prices.labels.get_price_label", side_effect=fake_get_price_label):
            result = prices.get_relative_price_label("NVDA", "QQQ", "2026-06-02", horizon_days=1, deadband=0.005)

        self.assertAlmostEqual(result["return"], -0.01)
        self.assertEqual(result["label"], "down")

    def test_relative_label_is_flat_within_deadband(self):
        def fake_get_price_label(ticker, T, horizon_days=1, deadband=0.0, cache_path=None):
            return _fake_price_info(ticker, 0.012 if ticker == "NVDA" else 0.01)

        with patch("prices.labels.get_price_label", side_effect=fake_get_price_label):
            result = prices.get_relative_price_label("NVDA", "QQQ", "2026-06-02", horizon_days=1, deadband=0.005)

        self.assertEqual(result["label"], "flat")

    def test_relative_label_is_none_when_either_leg_is_unavailable(self):
        def fake_get_price_label(ticker, T, horizon_days=1, deadband=0.0, cache_path=None):
            return None if ticker == "QQQ" else _fake_price_info(ticker, 0.02)

        with patch("prices.labels.get_price_label", side_effect=fake_get_price_label):
            result = prices.get_relative_price_label("NVDA", "QQQ", "2026-06-02", horizon_days=1)

        self.assertIsNone(result)

    def test_relative_label_is_none_when_reference_sessions_dont_align(self):
        def fake_get_price_label(ticker, T, horizon_days=1, deadband=0.0, cache_path=None):
            if ticker == "NVDA":
                return _fake_price_info(ticker, 0.02, ref_date="2026-06-02", future_date="2026-06-03")
            return _fake_price_info(ticker, 0.01, ref_date="2026-06-01", future_date="2026-06-03")

        with patch("prices.labels.get_price_label", side_effect=fake_get_price_label):
            result = prices.get_relative_price_label("NVDA", "QQQ", "2026-06-02", horizon_days=1)

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
