# Pairs Trading Backtester

[![tests](https://github.com/ataghipourfard/pairs-trading-backtester/actions/workflows/tests.yml/badge.svg)](https://github.com/ataghipourfard/pairs-trading-backtester/actions/workflows/tests.yml)

A statistical arbitrage backtesting engine implementing the classic pairs trading strategy using cointegration analysis (Engle-Granger test). Tests all combinations in a 16-stock universe, selects cointegrated pairs on a training window, and backtests z-score mean-reversion signals on a held-out test period.

---

## Results Summary (Out-of-Sample 2022-2023)

| Pair | Total Return | CAGR | Volatility | Sharpe Ratio | Max Drawdown | Trades | Win Rate |
|---|---|---|---|---|---|---|---|
| JNJ / MSFT | +6.26% | +3.10% | 12.49% | -0.09 | -13.61% | 257 | 45.53% |
| HD / MSFT | -19.55% | -10.37% | 17.65% | -0.81 | -30.86% | 296 | 47.64% |

### Key Findings

Out of 120 candidate pairs tested, only 2 passed the cointegration threshold (p < 0.05) on the 2018-2021 training window. This low hit rate is consistent with academic literature on pairs trading: genuine long-run equilibrium relationships are rare, and most apparent correlations are spurious.

The JNJ/MSFT pair generated a modest positive return but a near-zero Sharpe ratio, indicating insufficient risk-adjusted alpha relative to the 5% risk-free rate. The HD/MSFT pair illustrates regime risk: the cointegration relationship held during 2018-2021 but broke down in 2022-2023 when Federal Reserve rate hikes disproportionately impacted HD (housing-sensitive) relative to MSFT, permanently shifting the spread and invalidating the mean-reversion assumption.

These results highlight a core challenge in statistical arbitrage: cointegration is a backward-looking statistical property that does not guarantee forward stability. Production pairs trading desks address this with rolling re-estimation, sector-neutral pair selection, and tighter stop-losses.

---

## Charts

### JNJ / MSFT Pair Analysis
![JNJ MSFT](reports/pair_JNJ_MSFT.png)

### HD / MSFT Pair Analysis
![HD MSFT](reports/pair_HD_MSFT.png)

### All Pairs Combined Equity Curves
![All Pairs](reports/all_pairs_equity.png)

---

## Strategy Logic

### 1. Pair Selection (Training Window: 2018-2021)
- Download adjusted close prices for 16 stocks across 5 sectors
- Test all 120 pair combinations using the Engle-Granger cointegration test
- Select pairs with p-value < 0.05 as statistically cointegrated

### 2. Signal Generation
- Compute OLS hedge ratio: spread = s1 - beta x s2
- Normalize spread into a 30-day rolling z-score
- Entry: |z-score| > 2.0 (spread has deviated significantly from equilibrium)
- Exit: |z-score| < 0.5 (spread has mean-reverted)
- Stop-loss: |z-score| > 3.0 (relationship may have broken down)

### 3. Position Logic
- z-score < -2.0: Long spread (buy s1, short s2)
- z-score > +2.0: Short spread (sell s1, buy s2)
- Flat otherwise

### 4. Backtest (Test Window: 2022-2023)
- Transaction cost: 0.1% per position change (round-trip)
- Metrics: Total Return, CAGR, Volatility, Sharpe Ratio, Max Drawdown, Win Rate
- Risk-free rate: 5% (2022-2023 T-bill rate)
- Strict train/test split to prevent look-ahead bias

---

## Why Only 2 Cointegrated Pairs?

This is expected and realistic. Cointegration requires a stable long-run equilibrium relationship between two price series — not just high correlation. High correlation is common; true cointegration is rare. Academic studies (Gatev et al. 2006) find that even among S&P 500 constituents, fewer than 5% of pairs pass strict cointegration tests in any given period. The scarcity of valid pairs is itself a finding that motivates more sophisticated approaches like Kalman filter-based dynamic hedge ratios and machine learning pair selection.

---

## Methodology

### Cointegration vs. Correlation
Correlation measures co-movement; cointegration measures whether a linear combination of two non-stationary series is stationary. Two stocks can be highly correlated without being cointegrated (e.g., two tech stocks during a bull run). Cointegration implies a stable economic relationship that should persist, making it a sounder basis for mean-reversion trading.

### Hedge Ratio
The hedge ratio (beta) is estimated via OLS regression of s1 on s2. This determines how many units of s2 to hold short for each unit of s1 held long, such that the resulting spread is approximately stationary.

### Z-Score
The spread is normalized using a 30-day rolling mean and standard deviation, producing a z-score that measures how far the current spread has deviated from its recent average in units of standard deviation.

---

## Universe

| Sector | Tickers |
|---|---|
| Energy | XOM, CVX, COP |
| Finance | JPM, BAC, GS |
| Technology | AAPL, MSFT, GOOGL |
| Healthcare | JNJ, PFE, MRK |
| Consumer / Retail | KO, PEP, HD, LOW |

---

## Tech Stack

| Library | Purpose |
|---|---|
| yfinance | Market data retrieval |
| statsmodels | Engle-Granger cointegration test, ADF stationarity test |
| scikit-learn | OLS hedge ratio estimation |
| pandas / numpy | Data manipulation and signal generation |
| matplotlib | Equity curves, z-score plots, spread visualization |

---

## Project Structure

    pairs-trading-backtester/
    data/data_loader.py           Downloads and caches price data
    strategy/cointegration.py     Engle-Granger pair screening
    strategy/zscore.py            Spread, hedge ratio, signal generation
    backtest/engine.py            Event-driven backtester with metrics
    visualization/plot_results.py Equity curves and z-score charts
    reports/                      All output charts and results CSV
    main.py                       Orchestrates full pipeline

---

## How to Run

    git clone https://github.com/ataghipourfard/pairs-trading-backtester
    cd pairs-trading-backtester
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python main.py

---

## Future Work
- Kalman filter dynamic hedge ratio (adapts to changing relationships)
- Rolling cointegration re-estimation every 60 days
- Expanding universe to 100+ stocks for more pair candidates
- Machine learning pair selection using clustering on factor exposures
- Portfolio-level position sizing across multiple simultaneous pairs

---

## Author
Ali Taghipourfard | MS Data Science, Ball State University | ataghipourfard2@gmail.com
