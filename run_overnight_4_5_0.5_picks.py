"""Evening picks for the overnight G2 + refill plan: top 3 of S&P 500 ranks 1-5 by dollar volume that are
0.5%+ above the open (run ~15:30-15:45 New York). Arguments pass through, e.g.
   python run_overnight_4_5_0.5_picks.py --capital 25000 --notify
   python run_overnight_4_5_0.5_picks.py --review
"""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "overnight_3ll", "live_picker_g2refill.py"),
               run_name="__main__")
