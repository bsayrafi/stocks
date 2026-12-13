"""
Candidate plan - overnight top green, tweak 4: WEEKEND (and holiday) nights.

Friday nights hold for ~65 hours instead of ~17.5, with the same one-night edge. These variants:
  W-skip  no trades on nights followed by a weekend or market holiday
  W-half  half-size positions on those nights
The report also splits the current plan's trades into weeknights and longer nights.

Run from the repo root:
  python candidate_plans/run_overnight_tweak_weekend.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "Tweak 4 - weekend and holiday nights"


def long_night(P):
    return E.pd.DataFrame(E.np.repeat((P.days_held > 1).values[:, None], len(P.tickers), axis=1),
                          index=P.dates, columns=P.tickers)


def w_skip(P):
    return E.current_plan(P) * (~long_night(P)).astype(float)


def w_half(P):
    return E.current_plan(P) * E.np.where(long_night(P), 0.5, 1.0)


PLANS = {"W-skip weekend/holiday nights": w_skip, "W-half size on weekend/holiday nights": w_half}


def breakdown(P, start):
    _, tr, _ = E.run_plan(P, E.current_plan)
    tr = tr[tr.index.get_level_values(0) >= start]
    dh = P.days_held.reindex(tr.index.get_level_values(0)).values
    wd = P.weekday.reindex(tr.index.get_level_values(0)).values
    rows = []
    for name, m in [("weeknight (1 day)", dh == 1), ("weekend/holiday (2+ days)", dh > 1)] + \
                   [(f"  {d} nights", wd == i) for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"])]:
        r = tr["net"][m]
        rows.append(f"  {name:28} trades {len(r):5d}  avg {1e4 * r.mean():6.1f} bps  win {100 * (r > 0).mean():5.1f}%  "
                    f"worst {100 * r.min():6.1f}%")
    return f"Current plan's trades by night (from {start:%Y-%m-%d}, net of costs):\n" + "\n".join(rows)


def main():
    a = E.cli(__doc__).parse_args()
    P = E.Panel(a.earnings, a.refresh)
    E.compare(P, PLANS, TITLE, a.stop_pct, a.cost_bps, out_name="tweak4_weekend", extra_text=breakdown(P, P.start))


if __name__ == "__main__":
    main()
