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


if __name__ == "__main__":
    unittest.main()
