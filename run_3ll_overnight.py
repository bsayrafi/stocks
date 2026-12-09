"""Run the 3-lower-lows overnight backtest. Arguments pass through, e.g.
   python run_3ll_overnight.py --cost-bps 10 --skip-earnings
   python run_3ll_overnight.py --today
"""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "overnight_3ll", "backtest_3ll_overnight.py"),
               run_name="__main__")
