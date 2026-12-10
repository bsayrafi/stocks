"""Daily 3-4 day streak alert (see leaders/streak_alert.py) - an old plan: no edge in the backtests.
Usage: ./shellscripts/run_local.sh run_streak_alert.py [--no-push] [--cached] [--asof YYYY-MM-DD]"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (this file is in oldplans/)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from leaders.streak_alert import main  # noqa: E402

if __name__ == "__main__":
    main()
