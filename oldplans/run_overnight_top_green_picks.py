"""Evening picks for the overnight plan (run ~15:30-15:45 New York). Arguments pass through, e.g.
   python oldplans/run_overnight_top_green_picks.py --capital 25000 --notify
   python oldplans/run_overnight_top_green_picks.py --review
"""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),   # repo root (this file is in oldplans/)
                            "overnight_gap", "live_picker.py"),
               run_name="__main__")
