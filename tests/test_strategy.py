"""
Core-calculation tests for pairs-trading-backtester (no plotting).

Run from the repo root:

    python -m unittest discover -s tests
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strategy.zscore import compute_spread, compute_zscore, get_signals
from backtest.engine import backtest_pair


class TestHedgeRatio(unittest.TestCase):
    def test_hedge_ratio_matches_ols(self):
        # s1 is an exact affine function of s2, so OLS must recover the slope.
        idx = pd.bdate_range("2020-01-01", periods=200)
        s2 = pd.Series(np.linspace(10.0, 60.0, 200) + np.sin(np.arange(200)), index=idx)
        true_beta = 2.5
        s1 = 7.0 + true_beta * s2

        spread, beta = compute_spread(s1, s2)
        self.assertAlmostEqual(beta, true_beta, places=6)

        # Independent hand-computed OLS slope: cov(x, y) / var(x).
        x = s2.values
        y = s1.values
        beta_hand = np.cov(x, y, bias=True)[0, 1] / np.var(x)
        self.assertAlmostEqual(beta, beta_hand, places=6)

        # Exact affine relationship => spread is (approximately) constant.
        self.assertLess(spread.std(), 1e-6)


class TestSignals(unittest.TestCase):
    def test_entry_exit_stop_thresholds_fire(self):
        # Hand-picked z-score path exercising every branch with defaults
        # entry_z=2.0, exit_z=0.5, stop_z=3.0.
        z = pd.Series([
            0.0,    # i=0 seed (always 0)
            -2.5,   # cross below -entry -> go long (+1)
            -1.0,   # still long (not > -0.5)
            -0.4,   # z > -exit -> flat (0)
            2.5,    # cross above entry -> go short (-1)
            1.0,    # still short (not < 0.5)
            0.4,    # z < exit -> flat (0)
            2.5,    # short again (-1)
            3.5,    # z > stop -> stopped out, flat (0)
        ])
        signals = get_signals(z, entry_z=2.0, exit_z=0.5, stop_z=3.0)
        self.assertEqual(list(signals), [0, 1, 1, 0, -1, -1, 0, -1, 0])


class TestTransactionCosts(unittest.TestCase):
    def _oscillating_prices(self):
        # A mean-reverting spread that swings far enough to trigger entries
        # and exits inside the 2022-2023 test window.
        idx = pd.bdate_range("2021-01-01", "2023-12-31")
        n = len(idx)
        rng = np.random.default_rng(1)
        s2 = pd.Series(100.0 + np.cumsum(rng.normal(0, 0.3, n)), index=idx)
        spread = 12.0 * np.sin(np.linspace(0, 20 * np.pi, n))
        s1 = s2 + spread
        return pd.DataFrame({"AAA": s1, "BBB": s2}, index=idx)

    def test_costs_applied_per_position_change(self):
        prices = self._oscillating_prices()
        tc = 0.001

        eq0, pnl0, sig0, _, _, _ = backtest_pair(
            prices, "AAA", "BBB", transaction_cost=0.0)
        eq1, pnl1, sig1, _, _, _ = backtest_pair(
            prices, "AAA", "BBB", transaction_cost=tc)

        # Same data and thresholds => identical signal path.
        self.assertTrue(sig0.equals(sig1))

        n_changes = sig1.diff().fillna(0).abs()
        self.assertGreater(n_changes.sum(), 0, "test data produced no trades")

        # The only difference between the two runs is the per-change cost.
        expected_cost = n_changes * tc
        np.testing.assert_allclose((pnl0 - pnl1).values,
                                   expected_cost.values, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
