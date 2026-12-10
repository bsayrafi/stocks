"""Run the 'two higher highs, then a red candle' overnight backtest. Arguments pass through, e.g.
   python oldplans/run_overnight_hhr_backtest.py
   python oldplans/run_overnight_hhr_backtest.py --red prev --rank drop
   python oldplans/run_overnight_hhr_backtest.py --plan held_ema20 --ah-stop 8
   python oldplans/run_overnight_hhr_backtest.py --today
"""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "overnight_hhr", "backtest_hhr_overnight.py"),
               run_name="__main__")
