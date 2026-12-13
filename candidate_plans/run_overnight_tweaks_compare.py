"""
All overnight top-green tweaks side by side, against the current plan, in one table.

Each tweak also has its own runner (candidate_plans/run_overnight_tweak_*.py) with a short note on
what it changes. Results go to candidate_plans/overnight_tweaks/results/.

Run from the repo root:
  python candidate_plans/run_overnight_tweaks_compare.py
  python candidate_plans/run_overnight_tweaks_compare.py --earnings yahoo     # full earnings history
  python candidate_plans/run_overnight_tweaks_compare.py --cost-bps 5
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from overnight_tweaks import engine as E  # noqa: E402
import run_overnight_tweak_backfill as t2  # noqa: E402
import run_overnight_tweak_exit as t5  # noqa: E402
import run_overnight_tweak_relvol as t3  # noqa: E402
import run_overnight_tweak_sizing as t6  # noqa: E402
import run_overnight_tweak_strong_green as t1  # noqa: E402
import run_overnight_tweak_weekend as t4  # noqa: E402


def main():
    a = E.cli(__doc__).parse_args()
    E.STOP_PCT = a.stop_pct
    plans = {}
    for m in (t1, t2, t3, t4, t5, t6):
        plans.update(m.PLANS)
    P = E.Panel(a.earnings, a.refresh)
    E.compare(P, plans, "Overnight top green - all tweaks vs the current plan", a.stop_pct, a.cost_bps,
              out_name="compare_all", extra_text=t4.breakdown(P, P.start))


if __name__ == "__main__":
    main()
