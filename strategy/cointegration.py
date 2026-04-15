import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import coint, adfuller
from itertools import combinations

def find_cointegrated_pairs(prices, pvalue_threshold=0.05):
    """
    Run Engle-Granger cointegration test on all pairs.
    Returns a DataFrame of cointegrated pairs sorted by p-value.
    """
    tickers = list(prices.columns)
    pairs = list(combinations(tickers, 2))
    results = []

    print(f"Testing {len(pairs)} pairs for cointegration...")
    for t1, t2 in pairs:
        s1 = prices[t1].dropna()
        s2 = prices[t2].dropna()
        idx = s1.index.intersection(s2.index)
        s1, s2 = s1[idx], s2[idx]
        if len(s1) < 100:
            continue
        try:
            score, pvalue, _ = coint(s1, s2)
            results.append({
                "ticker_1": t1,
                "ticker_2": t2,
                "coint_score": round(score, 4),
                "p_value": round(pvalue, 4),
                "cointegrated": pvalue < pvalue_threshold
            })
        except Exception:
            continue

    df = pd.DataFrame(results).sort_values("p_value")
    cointegrated = df[df["cointegrated"]]
    print(f"Found {len(cointegrated)} cointegrated pairs (p < {pvalue_threshold})")
    return df, cointegrated

def adf_test(series, label=""):
    result = adfuller(series.dropna())
    print(f"ADF Test {label}: stat={result[0]:.4f}, p={result[1]:.4f} {'[STATIONARY]' if result[1] < 0.05 else '[NON-STATIONARY]'}")
    return result[1]

if __name__ == "__main__":
    from data_loader import load_prices
    import sys; sys.path.insert(0, "..")
    prices = load_prices()
    train = prices.loc[:"2021-12-31"]
    all_pairs, coint_pairs = find_cointegrated_pairs(train)
    print("\nTop 10 cointegrated pairs:")
    print(coint_pairs.head(10).to_string(index=False))
