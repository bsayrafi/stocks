"""Run the reversal strategies backtest (A: overnight bounce, C: pullback in uptrend).

    python run_backtest_reversal.py --open

First run downloads daily bars since 2015 for every stock that was in the S&P 500 since
2016, plus earnings dates (yfinance, ~15 min) and VIX. Everything is cached.
"""
from reversal.backtest_rev import main

if __name__ == "__main__":
    main()
