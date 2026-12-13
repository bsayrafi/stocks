"""
Candidate plan - overnight top green, tweak 2: REFILL dropped slots from the next ranks.

The current plan drops a top-3 name that fails a check (red, below its SMA200, earnings) and leaves
the slot in cash. These variants walk down the dollar-volume ranking and take the first 3 names
that pass every check:
  B5   refill from ranks 4-5
  B10  refill from ranks 4-10
Everything else is the current plan.

Run from the repo root:
  python candidate_plans/run_overnight_tweak_backfill.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "Tweak 2 - refill dropped slots from the next ranks"


def backfill(max_rank):
    def plan(P):
        rk = P.rank(P.dollar_vol, P.eligible())
        ok = P.filters() & P.market() & (rk <= max_rank)
        order = rk.where(ok).rank(axis=1, method="first")          # 1 = best-ranked name that passes
        return (order <= E.TOP).astype(float) * E.SLOT
    return plan


PLANS = {
    "B5 refill from ranks 4-5": backfill(5),
    "B10 refill from ranks 4-10": backfill(10),
}


def main():
    a = E.cli(__doc__).parse_args()
    E.compare(E.Panel(a.earnings, a.refresh), PLANS, TITLE, a.stop_pct, a.cost_bps, out_name="tweak2_backfill")


if __name__ == "__main__":
    main()
