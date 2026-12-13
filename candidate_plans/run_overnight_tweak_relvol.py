"""
Candidate plan - overnight top green, tweak 3: rank by RELATIVE volume instead of raw dollar volume.

Raw dollar volume picks the same few megacaps most nights. Relative volume (today's volume / the
stock's average of the previous 20 days) picks stocks with unusual interest today. A liquidity
floor keeps it to heavily traded names:
  R50   top 3 by relative volume among the 50 most-traded (dollar volume) eligible stocks
  R100  same among the top 100
  R1    top 3 by dollar volume among stocks trading above their own 20-day average volume
Then the same checks as the current plan (SMA200s, no earnings, green, no replacement).

Live note: at 15:30-15:45 New York the day's volume is not complete (the closing auction is still to
come), so a live version would compare volume so far with the full-day average. The ranking across
stocks still works because every stock is measured at the same moment; the R1 threshold of 1.0
would need to be lower live (about 0.85-0.9).

Run from the repo root:
  python candidate_plans/run_overnight_tweak_relvol.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "Tweak 3 - rank by relative volume"


def relvol_within(n_liquid):
    def plan(P):
        elig = P.eligible()
        liquid = P.rank(P.dollar_vol, elig) <= n_liquid
        rk = P.rank(P.rel_vol, liquid & P.rel_vol.notna())
        pick = (rk <= E.TOP) & P.filters() & P.market()
        return pick.astype(float) * E.SLOT
    return plan


def dvol_above_avg(P):
    rk = P.rank(P.dollar_vol, P.eligible() & (P.rel_vol >= 1.0))
    return ((rk <= E.TOP) & P.filters() & P.market()).astype(float) * E.SLOT


PLANS = {
    "R50 rel. volume, top-50 liquid": relvol_within(50),
    "R100 rel. volume, top-100 liquid": relvol_within(100),
    "R1 $ volume, rel. volume >= 1": dvol_above_avg,
}


def main():
    a = E.cli(__doc__).parse_args()
    E.compare(E.Panel(a.earnings, a.refresh), PLANS, TITLE, a.stop_pct, a.cost_bps, out_name="tweak3_relvol")


if __name__ == "__main__":
    main()
