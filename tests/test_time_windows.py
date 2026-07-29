import unittest
from datetime import datetime, timezone

from pipeline.time_windows import build_polygon_window_bounds


class TimeWindowsTests(unittest.TestCase):
    def test_window_end_is_capped_at_market_close(self):
        start_dt, end_dt = build_polygon_window_bounds("2026-03-09", "2026-03-09")
        self.assertEqual(start_dt, datetime(2026, 3, 9, 4, 0, tzinfo=timezone.utc))
        self.assertEqual(end_dt, datetime(2026, 3, 9, 20, 0, tzinfo=timezone.utc))


if __name__ == "__main__":
    unittest.main()
