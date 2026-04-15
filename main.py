import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from data.data_loader import fetch_prices, load_prices
from strategy.cointegration import find_cointegrated_pairs
from backtest.engine import backtest_pair, compute_metrics
from visualization.plot_results import plot_pair_analysis, plot_combined_equity

TRAIN_END   = "2021-12-31"
TEST_START  = "2022-01-01"
TEST_END    = "2023-12-31"
TOP_N_PAIRS = 5

def main():
    print("=" * 60)
    print("  PAIRS TRADING BACKTESTER")
    print("=" * 60)

    print("\n[1/4] Fetching price data...")
    fetch_prices()

    print("\n[2/4] Finding cointegrated pairs on training data...")
    prices = load_prices()
    train  = prices.loc[:TRAIN_END]
    _, coint_pairs = find_cointegrated_pairs(train, pvalue_threshold=0.05)

    if len(coint_pairs) == 0:
        print("No cointegrated pairs found. Try relaxing pvalue_threshold.")
        return

    top_pairs = coint_pairs.head(TOP_N_PAIRS)
    print(f"\nTop {TOP_N_PAIRS} pairs selected:")
    print(top_pairs[["ticker_1","ticker_2","p_value"]].to_string(index=False))

    print("\n[3/4] Backtesting pairs on out-of-sample test period...")
    all_results    = {}
    equity_curves  = {}

    for _, row in top_pairs.iterrows():
        t1, t2 = row["ticker_1"], row["ticker_2"]
        label  = f"{t1}/{t2}"
        try:
            equity, pnl, signals, spread, zscore, beta = backtest_pair(
                prices, t1, t2,
                train_end=TRAIN_END, test_start=TEST_START, test_end=TEST_END
            )
            metrics = compute_metrics(equity, pnl)
            all_results[label]   = metrics
            equity_curves[label] = equity
            plot_pair_analysis(equity, spread, zscore, signals, t1, t2)
            print(f"  {label} → Sharpe: {metrics['Sharpe Ratio']} | Return: {metrics['Total Return']} | Win Rate: {metrics['Win Rate']}")
        except Exception as e:
            print(f"  {label} → SKIPPED ({e})")

    print("\n[4/4] Saving results...")
    plot_combined_equity(equity_curves)

    results_df = pd.DataFrame(all_results).T
    results_df.to_csv("reports/backtest_results.csv")

    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS (Out-of-Sample 2022-2023)")
    print("=" * 60)
    print(results_df.to_string())
    print("\n✅ Charts saved  → reports/")
    print("✅ Results saved → reports/backtest_results.csv")
    print("\nDone.")

if __name__ == "__main__":
    main()
