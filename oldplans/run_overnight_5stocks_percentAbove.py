"""Evening picks for the overnight G2 + refill plan (run ~15:30-15:45 New York).

Edit the two settings below to change the plan. Command-line flags still win, e.g.
   python oldplans/run_overnight_5stocks_percentAbove.py --capital 25000 --notify
   python oldplans/run_overnight_5stocks_percentAbove.py --review
   python oldplans/run_overnight_5stocks_percentAbove.py --min-up 0.3        # overrides MIN_UP for this run only
Each setting keeps its own log and report, so changing them never mixes results.
"""
# ---- plan settings ----------------------------------------------------------
MIN_UP = 0.3      # buy only if the price is at least this % above today's open (0 = just green)
MAX_RANK = 5      # refill empty slots from ranks 4..MAX_RANK by dollar volume (3 = no refill)
CAPITAL = 180000    # trading capital for share counts, e.g. 180000; None = OVERNIGHT_CAPITAL in .env, else 25,000
# -----------------------------------------------------------------------------

import os
import runpy
import sys

if "--min-up" not in sys.argv:
    sys.argv += ["--min-up", str(MIN_UP)]
if "--max-rank" not in sys.argv:
    sys.argv += ["--max-rank", str(MAX_RANK)]
if CAPITAL and "--capital" not in sys.argv:
    sys.argv += ["--capital", str(CAPITAL)]

runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),   # repo root (this file is in oldplans/)
                            "overnight_gap", "live_picker_g2refill.py"),
               run_name="__main__")
