import yfinance as yf
import pandas as pd
import os

UNIVERSE = [
    "XOM", "CVX", "COP",        # Energy
    "JPM", "BAC", "GS",         # Finance
    "AAPL", "MSFT", "GOOGL",    # Tech
    "JNJ", "PFE", "MRK",        # Healthcare
    "KO", "PEP",                 # Consumer staples
    "HD", "LOW",                 # Home improvement
]

def fetch_prices(tickers=UNIVERSE, start="2018-01-01", end="2023-12-31", save=True):
    print(f"Fetching {len(tickers)} tickers from {start} to {end}...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=True)
    prices = raw["Close"].dropna(how="all")
    prices = prices.dropna(axis=1, thresh=int(0.95 * len(prices)))
    if save:
        os.makedirs("data", exist_ok=True)
        prices.to_csv("data/prices.csv")
        print(f"Saved to data/prices.csv — shape: {prices.shape}")
    return prices

def load_prices(path="data/prices.csv"):
    return pd.read_csv(path, index_col=0, parse_dates=True)

if __name__ == "__main__":
    df = fetch_prices()
    print(df.tail())
