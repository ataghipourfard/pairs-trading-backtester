import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np
import os

def plot_pair_analysis(equity, spread, zscore, signals, t1, t2,
                       entry_z=2.0, exit_z=0.5, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(3, 1, hspace=0.4)

    # Panel 1: Equity curve
    ax1 = fig.add_subplot(gs[0])
    equity.plot(ax=ax1, color="steelblue", linewidth=1.5)
    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_title(f"Equity Curve — {t1}/{t2} Pairs Trade", fontsize=12)
    ax1.set_ylabel("Portfolio Value")
    ax1.fill_between(equity.index, equity, 1.0,
                     where=(equity < 1.0), alpha=0.2, color="red")

    # Panel 2: Spread z-score + signals
    ax2 = fig.add_subplot(gs[1])
    zscore.plot(ax=ax2, color="black", linewidth=1.0, label="Z-Score")
    ax2.axhline( entry_z, color="red",   linestyle="--", linewidth=1.0, label=f"+{entry_z} Entry")
    ax2.axhline(-entry_z, color="green", linestyle="--", linewidth=1.0, label=f"-{entry_z} Entry")
    ax2.axhline( exit_z,  color="orange",linestyle=":",  linewidth=0.8, label=f"Exit ±{exit_z}")
    ax2.axhline(-exit_z,  color="orange",linestyle=":",  linewidth=0.8)
    ax2.axhline(0, color="gray", linewidth=0.5)
    long_signals  = zscore[signals ==  1]
    short_signals = zscore[signals == -1]
    ax2.scatter(long_signals.index,  long_signals,  color="green", s=10, alpha=0.5, zorder=5)
    ax2.scatter(short_signals.index, short_signals, color="red",   s=10, alpha=0.5, zorder=5)
    ax2.set_title("Spread Z-Score with Entry/Exit Signals", fontsize=12)
    ax2.set_ylabel("Z-Score")
    ax2.legend(fontsize=8, loc="upper right")

    # Panel 3: Raw spread
    ax3 = fig.add_subplot(gs[2])
    spread.plot(ax=ax3, color="purple", linewidth=1.0)
    ax3.set_title("Raw Spread (s1 - beta * s2)", fontsize=12)
    ax3.set_ylabel("Spread")
    ax3.axhline(spread.mean(), color="gray", linestyle="--", linewidth=0.8, label="Mean")
    ax3.legend(fontsize=8)

    fname = f"{output_dir}/pair_{t1}_{t2}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Chart saved → {fname}")
    return fname

def plot_combined_equity(equity_curves, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    for label, eq in equity_curves.items():
        eq.plot(ax=ax, linewidth=1.5, label=label)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("All Pairs — Equity Curves (Out-of-Sample)", fontsize=13)
    ax.set_ylabel("Portfolio Value (normalized)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fname = f"{output_dir}/all_pairs_equity.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Combined equity chart saved → {fname}")
