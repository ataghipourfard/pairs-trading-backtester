import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def compute_spread(s1, s2):
    """OLS hedge ratio: spread = s1 - beta * s2"""
    X = s2.values.reshape(-1, 1)
    y = s1.values
    model = LinearRegression(fit_intercept=True).fit(X, y)
    beta  = model.coef_[0]
    spread = s1 - beta * s2
    return spread, beta

def compute_zscore(spread, window=30):
    """Rolling z-score of the spread"""
    mean   = spread.rolling(window).mean()
    std    = spread.rolling(window).std()
    zscore = (spread - mean) / std
    return zscore

def get_signals(zscore, entry_z=2.0, exit_z=0.5, stop_z=3.0):
    """
    Generate long/short signals based on z-score thresholds.
    Returns a Series: 1 = long spread, -1 = short spread, 0 = flat
    """
    signals = pd.Series(0, index=zscore.index)
    position = 0

    for i in range(1, len(zscore)):
        z = zscore.iloc[i]
        if pd.isna(z):
            continue
        if position == 0:
            if z < -entry_z:
                position = 1    # spread too low: buy s1, sell s2
            elif z > entry_z:
                position = -1   # spread too high: sell s1, buy s2
        elif position == 1:
            if z > -exit_z or z < -stop_z:
                position = 0
        elif position == -1:
            if z < exit_z or z > stop_z:
                position = 0
        signals.iloc[i] = position

    return signals

if __name__ == "__main__":
    import sys; sys.path.insert(0, "..")
    from data.data_loader import load_prices
    prices = load_prices()
    s1 = prices["XOM"]
    s2 = prices["CVX"]
    spread, beta = compute_spread(s1, s2)
    zscore = compute_zscore(spread)
    signals = get_signals(zscore)
    print(f"Hedge ratio (beta): {beta:.4f}")
    print(f"Signal distribution:\n{signals.value_counts()}")
