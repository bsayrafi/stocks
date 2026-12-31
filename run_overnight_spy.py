"""Evening picks for the overnight 0.3% + refill plan WITH the 4-value SPY filter (run ~15:30-15:45 New York).

Plan (Bassem_finance project doc: overnight-plan-0.3-refill-spy-hysteresis.md):
  SPY filter: switch ON when SPY is above its 200-day average, OFF when 1% or more below, unchanged in between.
    value 1 = ON, SPY above its average          -> trade, beta <= 3 (normal)
    value 2 = ON, SPY 0-1% below                 -> trade, beta <= 2
    value 3 = OFF, SPY 0-1.5% below AND at least 2% above its lowest close of the previous 10 days
              (bounce night, does not change the switch) -> trade, beta <= 2
    value 0 = anything else                      -> no trades
  Then rank by dollar volume (beta <= 3), go down ranks 1-5, buy the first 3 that are above their own 200-day
  average, have no earnings today/next trading day, are at least 0.3% above today's open, are within
  tonight's beta limit, and pass the two candle rules (30 Dec 2026): not a hanging man, and no opening gap up of 2 or
  more normal daily ranges. A skipped stock's slot goes to the next rank (up to 5). MOC buy before 15:50 NY, OPG sell at the next open, 8% stop (OCA with the OPG sell).

Edit the settings below to change the plan. Command-line flags still win, e.g.
   python run_overnight_spy.py --notify
   python run_overnight_spy.py --spy-status      # SPY filter state only (any time, weekends too)
   python run_overnight_spy.py --review          # paper-trading results so far
Its own log (overnight_gap/live_picks_spy.csv; until 31 Dec 2026 live_picks_g2refill_spyfilter_skips_ndx.csv, and before
the candle rules live_picks_g2refill_spyfilter_ndx.csv) and HTML report
(reports/overnight_spy_<date>_<time>.html), separate from
the older plans oldplans/run_overnight_5stocks_percentAbove.py (old SPY rule) and oldplans/run_overnight_top_green_picks.py.
Changing any setting gives it a different log name, so results never mix (the report name stays the same).
"""
# ---- plan settings ----------------------------------------------------------
MIN_UP = 0.3            # buy only if the price is at least this % above today's open (0 = just green)
MAX_RANK = 5            # refill empty slots from ranks 4..MAX_RANK by dollar volume (3 = no refill)
CAPITAL = 10000        # trading capital for share counts; None = OVERNIGHT_CAPITAL in .env, else 25,000
SPY_BAND = 1            # switch stays ON until SPY is this % below its 200-day average (0 = old rule)
BELOW_BETA_MAX = 2      # beta limit on value-2 and value-3 nights
BOUNCE_PCT = 2          # bounce night: SPY at least this % above its lowest close of the last BOUNCE_DAYS (0 = off)
BOUNCE_DAYS = 10
BOUNCE_MAX_BELOW = 1.5  # bounce night only while SPY is at most this % below its 200-day average
INTRADAY_BETA = True    # no daily beta yet (under 60 days, e.g. a recent IPO)? estimate it from 15-minute returns
YOUNG_SMA_DAYS = 60     # under 200 days of history: use the average of all closes so far (needs this many; 0 = off)
SKIP_HANGING_MAN = True # skip a stock whose lower wick is 40%+ of today's range at a new 20-day high (False = only warn)
SKIP_GAP = 2            # skip a stock that opened this many normal daily ranges above yesterday's close (0 = off)
LOW_MOVE = 2.5          # report line: advise not to trade when the top 5 stocks' normal daily move averages below this %
                        # (advice only, picks unchanged; 0 = no line)
STOP_BELOW_PEAK = 8     # plan health: at a month end, this % or more below the plan's highest value = STOP, hold the index
RESTART_WITHIN = 4      # ... and trade again once it is back within this % of the peak (STOP_BELOW_PEAK = 0: no line)
UNIVERSE = "sp500+ndx"  # stocks to rank: "sp500" or "sp500+ndx" (S&P 500 plus Nasdaq-100 members)
LOG_NAME = "live_picks_spy"    # log file: overnight_gap/<LOG_NAME>.csv (a tag is added if a setting above is changed)
REPORT_TITLE = "SPY Picks"     # title of the report page and the phone alert
REPORT_NAME = "overnight_spy"  # report file: reports/<REPORT_NAME>_<date>_<time>.html
# -----------------------------------------------------------------------------

import os
import runpy
import sys

for flag, value in (("--min-up", MIN_UP), ("--max-rank", MAX_RANK), ("--capital", CAPITAL),
                    ("--spy-band", SPY_BAND), ("--below-beta", BELOW_BETA_MAX), ("--bounce-pct", BOUNCE_PCT),
                    ("--bounce-days", BOUNCE_DAYS), ("--bounce-max-below", BOUNCE_MAX_BELOW),
                    ("--young-sma-days", YOUNG_SMA_DAYS), ("--universe", UNIVERSE), ("--report-name", REPORT_NAME),
                    ("--log-name", LOG_NAME), ("--report-title", REPORT_TITLE),
                    ("--skip-gap", SKIP_GAP), ("--low-move", LOW_MOVE),
                    ("--health-stop", STOP_BELOW_PEAK), ("--health-back", RESTART_WITHIN)):
    if value is not None and flag not in sys.argv:
        sys.argv += [flag, str(value)]
if INTRADAY_BETA and "--intraday-beta" not in sys.argv:
    sys.argv.append("--intraday-beta")
sys.argv.append("--skip-hanging-man" if SKIP_HANGING_MAN else "--warn-hanging-man")

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "overnight_gap", "live_picker_g2refill.py"),
               run_name="__main__")
