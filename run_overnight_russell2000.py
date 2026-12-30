"""Evening picks for the overnight RUSSELL 2000 side plan (paper trading; run ~15:30-15:45 New York).

Separate from the S&P 500 plan: own log (overnight_gap/live_picks_r2000.csv), own reports, own capital.
Up to 3 stocks x 1/3 of CAPITAL from ranks 1-5 by dollar volume, beta <= 3, only companies that NEED MONEY (share
offering in the last year or burning cash; looked up on SEC.gov, needs SEC_USER_AGENT in .env), price at least $3, at most 30% of shares sold short, at most 2 stocks of the same theme, no long lower wick (under 40% of today's range), half size if the stock is stretched
(up > 30% today or in the top 20% of today's range), 20% stop. Full rules: overnight_gap/live_picker_r2000.py

   python run_overnight_russell2000.py --notify      # tonight's picks, pushed to the phone
   python run_overnight_russell2000.py --review      # paper-trading results so far
"""
CAPITAL = 5000       # money for THIS side plan only (not the whole account)
STOP_PCT = 20        # safety stop, % below the fill (0 = none)
NEEDS_MONEY = 1      # 1 = buy only companies that need money, 0 = rule off
MAX_SAME_THEME = 2   # at most this many stocks that move together (same theme) a night, 0 = rule off
MIN_PRICE = 3        # skip stocks that cost less than this many dollars (fees per share are too high), 0 = rule off
MAX_SHORT = 30       # skip stocks with more than this % of their shares sold short, 0 = rule off
MAX_WICK = 40        # skip stocks whose lower wick is at least this % of today's range (30 Dec 2026), 0 = rule off

import os
import runpy
import sys

for flag, value in (("--capital", CAPITAL), ("--stop-pct", STOP_PCT), ("--needs-money", NEEDS_MONEY),
                    ("--max-theme", MAX_SAME_THEME), ("--max-short", MAX_SHORT),
                    ("--min-price", MIN_PRICE), ("--max-wick", MAX_WICK)):
    if flag not in sys.argv:
        sys.argv += [flag, str(value)]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "overnight_gap", "live_picker_r2000.py"),
               run_name="__main__")
