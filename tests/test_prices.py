import os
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
                },
                index=dates,
            )

            with patch("prices.cache.yf.download", return_value=frame) as mocked_download:
                warmed = prices.warm_price_cache("NVDA", "2026-05-01", "2026-06-30", cache_path=cache_path)

            self.assertEqual(list(warmed.columns), ["Open", "Close"])
            self.assertEqual(mocked_download.call_count, 1)
            self.assertTrue(os.path.exists(cache_path))

            conn = database.connect(cache_path)
            june_second = conn.execute(
                "SELECT open, close FROM price_bars WHERE ticker = ? AND date = ?", ("NVDA", "2026-06-02")
            ).fetchone()
            june_third = conn.execute(
                "SELECT open, close FROM price_bars WHERE ticker = ? AND date = ?", ("NVDA", "2026-06-03")
            ).fetchone()
            self.assertEqual(june_second["open"], 122.0)
            self.assertEqual(june_second["close"], 122.5)
            self.assertEqual(june_third["open"], 123.0)
            self.assertEqual(june_third["close"], 123.5)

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
