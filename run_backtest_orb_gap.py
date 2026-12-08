"""Run the gap + ORB intraday backtest. Example:

    python run_backtest_orb_gap.py --start 2024-01-02 --is-end 2025-12-31 --open
"""
from orb_gap.backtest_orb_gap import main

if __name__ == "__main__":
    main()
