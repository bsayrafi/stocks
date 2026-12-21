"""
Candidate plan - overnight top green, tweak 6: POSITION SIZING.

The current plan puts 1/3 of capital in each pick and keeps empty slots in cash. These variants:
  S-invvol  inverse-volatility: the night's picks share (number of picks / 3) of capital in
            proportion to 1 / (20-day volatility of daily returns), max 1/2 in one stock
  S-full    spread the capital over the night's picks, max 1/2 in one stock
            (3 picks = 1/3 each, 2 picks = 1/2 each, 1 pick = 1/2)
Same picks as the current plan.

Stops: only the 8% stop is modelled (on the next open). A tighter stop cannot be judged with daily
bars - it can fire in after-hours and recover by the open - so test it with overnight_gap/ah_exit.py.

Run from the repo root:
  python candidate_plans/run_overnight_tweak_sizing.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "Tweak 6 - position sizing"


def s_invvol(P):
    W = E.current_plan(P)
    picked = W > 0
    inv = (1 / P.vol20).where(picked)
    w = inv.div(inv.sum(axis=1), axis=0) * (picked.sum(axis=1) * E.SLOT).values[:, None]
    return w.clip(upper=0.5).fillna(0.0)


def s_full(P):
    picked = E.current_plan(P) > 0
    n = picked.sum(axis=1).replace(0, E.np.nan)
    w = picked.astype(float).div(n, axis=0).clip(upper=0.5)
    return w.fillna(0.0)


PLANS = {"S-invvol inverse-volatility weights": s_invvol, "S-full capital over picks (max 1/2)": s_full}


def main():
    a = E.cli(__doc__).parse_args()
    E.compare(E.Panel(a.earnings, a.refresh), PLANS, TITLE, a.stop_pct, a.cost_bps, out_name="tweak6_sizing")


if __name__ == "__main__":
    main()
