"""
Candidate plan - overnight top green, tweak 5: the EXIT.

The current plan always sells at the next open. With daily bars these exits can be tested:
  X-close    hold until the next close (a full day instead of one night)
  X-gapup    sell at the open, unless it opened 1%+ above the entry: then hold to the close
  X-gapdown  sell at the open, unless it opened below the entry: then hold to the close
Same picks as the current plan. Stop while held into the day: if the low touches 8% below the entry
the trade counts at -8.2% (the same stop model as the open).

Not testable here: selling in after-hours / pre-market, or at 10:00 - those need minute bars. Use
overnight_3ll/ah_exit.py (Alpaca extended-hours replay) for the after-hours exits.

Run from the repo root:
  python candidate_plans/run_overnight_tweak_exit.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "Tweak 5 - the exit (daily bars only)"


def _day_ret(P):
    """close t -> close t+1, with the stop at the open and during day t+1."""
    s = E.STOP_PCT / 100
    floor = -s - E.STOP_SLIP_PCT / 100
    to_close = P.next_close / P.close - 1
    if not E.STOP_PCT:
        return to_close
    hit = (P.next_open <= P.close * (1 - s)) | (P.next_low <= P.close * (1 - s))
    return to_close.where(~hit, floor)


def exit_plan(rule):
    def plan(P):
        W = E.current_plan(P)
        at_open = E.apply_stop(P.ret)
        full = _day_ret(P)
        if rule == "close":
            R = full
        elif rule == "gapup":
            R = full.where(P.ret >= 0.01, at_open)
        else:
            R = full.where(P.ret < 0, at_open)
        return W, R
    return plan


PLANS = {
    "X-close hold to next close": exit_plan("close"),
    "X-gapup hold to close if open >= +1%": exit_plan("gapup"),
    "X-gapdown hold to close if open < entry": exit_plan("gapdown"),
}


def main():
    a = E.cli(__doc__).parse_args()
    E.STOP_PCT = a.stop_pct
    E.compare(E.Panel(a.earnings, a.refresh), PLANS, TITLE, a.stop_pct, a.cost_bps, out_name="tweak5_exit")


if __name__ == "__main__":
    main()
