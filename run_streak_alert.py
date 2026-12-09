"""Daily 3-4 day streak alert (see leaders/streak_alert.py). Usage: ./run_local.sh run_streak_alert.py [--no-push] [--cached] [--asof YYYY-MM-DD]"""
from leaders.streak_alert import main

if __name__ == "__main__":
    main()
