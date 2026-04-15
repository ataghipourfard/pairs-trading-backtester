import pandas as pd
import numpy as np
from strategy.zscore import compute_spread, compute_zscore, get_signals

def backtest_pair(prices, t1, t2,
                  train_end="2021-12-31",
                  test_start="2022-01-01",
                  test_end="2023-12-31",
                  window=30, entry_z=2.0, exit_z=0.5, stop_z=3.0,
                  transaction_cost=0.001):

    s1_full = prices[t1].dropna()
    s2_full = prices[t2].dropna()
    idx = s1_full.index.intersection(s2_full.index)
    s1_full, s2_full = s1_full[idx], s2_full[idx]

    # Compute spread and z-score on FULL series (rolling, so no lookahead)
    spread, beta = compute_spread(s1_full, s2_full)
    zscore       = compute_zscore(spread, window=window)

    # Restrict signals to test window only
    zscore_test  = zscore[test_start:test_end]
    signals      = get_signals(zscore_test, entry_z, exit_z, stop_z)

    s1_test = s1_full[test_start:test_end]
    s2_test = s2_full[test_start:test_end]

    # Daily returns
    r1 = s1_test.pct_change().fillna(0)
    r2 = s2_test.pct_change().fillna(0)

    # P&L: long spread = long s1, short s2
    pnl = signals.shift(1).fillna(0) * (r1 - beta * r2)

    # Apply transaction cost on position changes
    trades = signals.diff().fillna(0).abs()
    pnl   -= trades * transaction_cost

    equity = (1 + pnl).cumprod()

    return equity, pnl, signals, spread[test_start:test_end], zscore_test, beta

def compute_metrics(equity, pnl, rf=0.05):
    n = len(pnl)
    total_return   = equity.iloc[-1] - 1
    cagr           = equity.iloc[-1] ** (252 / n) - 1
    vol            = pnl.std() * np.sqrt(252)
    sharpe         = (pnl.mean() * 252 - rf) / vol if vol > 0 else 0
    rolling_max    = equity.cummax()
    drawdown       = (equity - rolling_max) / rolling_max
    max_dd         = drawdown.min()
    trades         = (pnl != 0).sum()
    win_rate       = (pnl[pnl != 0] > 0).mean() if trades > 0 else 0

    return {
        "Total Return":  f"{total_return:.2%}",
        "CAGR":          f"{cagr:.2%}",
        "Volatility":    f"{vol:.2%}",
        "Sharpe Ratio":  f"{sharpe:.2f}",
        "Max Drawdown":  f"{max_dd:.2%}",
        "Trades":        int(trades),
        "Win Rate":      f"{win_rate:.2%}"
    }
