import unittest

from scripts.compute_long_horizon_buy_and_hold import (
    compute_cagr,
    compute_daily_returns,
    compute_sharpe,
)


class ComputeCagrTests(unittest.TestCase):
    def test_doubling_over_one_year_gives_100_percent_cagr(self):
        # 252 trading days (253 closes) that exactly double.
        closes = [100.0] + [100.0] * 251 + [200.0]
        self.assertAlmostEqual(compute_cagr(closes), 1.0, places=6)

    def test_flat_price_gives_zero_cagr(self):
        closes = [100.0] * 253
        self.assertAlmostEqual(compute_cagr(closes), 0.0, places=6)

    def test_halving_over_one_year_gives_negative_fifty_percent_cagr(self):
        closes = [100.0] + [100.0] * 251 + [50.0]
        self.assertAlmostEqual(compute_cagr(closes), -0.5, places=6)


class ComputeDailyReturnsTests(unittest.TestCase):
    def test_computes_simple_period_over_period_returns(self):
        closes = [100.0, 110.0, 99.0]
        returns = compute_daily_returns(closes)
        self.assertAlmostEqual(returns[0], 0.10)
        self.assertAlmostEqual(returns[1], -0.10)


class ComputeSharpeTests(unittest.TestCase):
    def test_constant_positive_returns_give_none_not_a_crash(self):
        # Zero variance -- Sharpe is undefined (would divide by zero), not
        # infinite or a silently wrong number.
        returns = [0.01, 0.01, 0.01]
        self.assertIsNone(compute_sharpe(returns))

    def test_positive_mean_return_gives_positive_sharpe(self):
        returns = [0.02, -0.01, 0.03, -0.005, 0.015]
        sharpe = compute_sharpe(returns)
        self.assertIsNotNone(sharpe)
        self.assertGreater(sharpe, 0)

    def test_risk_free_rate_reduces_sharpe_for_the_same_returns(self):
        returns = [0.02, -0.01, 0.03, -0.005, 0.015]
        sharpe_zero_rf = compute_sharpe(returns, risk_free_rate=0.0)
        sharpe_with_rf = compute_sharpe(returns, risk_free_rate=0.001)
        self.assertLess(sharpe_with_rf, sharpe_zero_rf)


if __name__ == "__main__":
    unittest.main()
