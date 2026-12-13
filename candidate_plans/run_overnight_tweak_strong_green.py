"""
Candidate plan - overnight top green, tweak 1: a STRONGER green candle.

The current plan buys any of the top 3 that closed above its open. In the backtests the green-day
filter carries most of the edge, so these variants ask for more than "green":
  G1  close in the top third of the day's range   (close - low) / (high - low) >= 2/3
  G2  up at least 0.5% from the open
  G3  green AND up on the day (close above yesterday's close too)
Everything else is the current plan (top 3 by dollar volume, SMA200s, no earnings, no replacement).

Run from the repo root:
  python candidate_plans/run_overnight_tweak_strong_green.py
  python candidate_plans/run_overnight_tweak_strong_green.py --earnings yahoo --cost-bps 5
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "Tweak 1 - stronger green candle"
PLANS = {
    "G1 close in top 1/3 of range": lambda P: E.current_plan(P, extra_pass=P.range_pos >= 2 / 3),
    "G2 up >= 0.5% from open": lambda P: E.current_plan(P, extra_pass=P.close / P.open - 1 >= 0.005),
    "G3 green + up on the day": lambda P: E.current_plan(P, extra_pass=P.day_ret > 0),
}


def kept_vs_dropped(P):
    """The current plan's trades split by each check: are the dropped trades really the weak ones?"""
    import math
    _, tr, _ = E.run_plan(P, E.current_plan)
    idx = tr.index
    col = lambda df: df.stack().reindex(idx)
    up_open, rp, dr = col(P.close / P.open - 1), col(P.range_pos), col(P.day_ret)

    def st(r):
        if len(r) < 2:
            return "n/a"
        return f"n {len(r):4d} avg {1e4 * r.mean():6.1f} bps t {r.mean() / (r.std() / math.sqrt(len(r))):5.2f}"
    out = []
    for lab, start in [("full", P.start), ("clean", P.clean_start)]:
        m = idx.get_level_values(0) >= start
        r = tr["net"][m]
        out.append(f"  [{lab} window, from {start:%Y-%m-%d}]")
        for th in (0.0025, 0.005, 0.0075, 0.01, 0.015):
            k = up_open[m] >= th
            out.append(f"    up >= {100 * th:4.2f}% from open : kept {st(r[k])} | dropped {st(r[~k])}")
        k = rp[m] >= 2 / 3
        out.append(f"    close in top 1/3      : kept {st(r[k])} | dropped {st(r[~k])}")
        k = dr[m] > 0
        out.append(f"    up on the day         : kept {st(r[k])} | dropped {st(r[~k])}")
    return "Current plan's trades, kept vs dropped by each stricter check (net of costs):\n" + "\n".join(out)


def main():
    a = E.cli(__doc__).parse_args()
    P = E.Panel(a.earnings, a.refresh)
    E.compare(P, PLANS, TITLE, a.stop_pct, a.cost_bps, out_name="tweak1_strong_green", extra_text=kept_vs_dropped(P))


if __name__ == "__main__":
    main()
