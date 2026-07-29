import unittest
from unittest.mock import patch

import main
from pipeline.decision_dates import resolve_decision_dates


class ResolveDecisionDatesTests(unittest.TestCase):
    def test_resolve_decision_dates_for_single_mode(self):
        self.assertEqual(resolve_decision_dates("single", decision_date="2026-06-03"), ["2026-06-03"])

    def test_resolve_decision_dates_for_multi_mode(self):
        self.assertEqual(
            resolve_decision_dates("multi", validation_dates=["2026-06-03", "2026-06-04"]),
            ["2026-06-03", "2026-06-04"],
        )

    def test_resolve_decision_dates_for_multi_mode_uses_trading_days(self):
        with patch("pipeline.decision_dates.get_trading_days", return_value=["2026-06-03", "2026-06-05"]):
            resolved = resolve_decision_dates("multi")

        self.assertEqual(resolved, ["2026-06-03", "2026-06-05"])

    def test_validation_dates_config_is_removed(self):
        self.assertFalse(hasattr(main, "VALIDATION_DATES"))


if __name__ == "__main__":
    unittest.main()
