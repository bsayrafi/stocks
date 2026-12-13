"""
Candidate plan - overnight top green, G2 combined with other ideas.

G2 = the current plan, but a pick must close at least 0.5% above its open (not just green).
Combinations tested against the current plan and plain G2:

  PART 1 - picks (daily bars, ~9 years)
    G2+B5   refill: walk ranks 1-5 by dollar volume, take the first 3 that pass every check incl. G2
    G2+RV   G2 and relative volume >= 1 (today's volume >= the stock's 20-day average), no replacement
    G2+B5+RV  both
  plus: G2's trades split by relative volume, to see whether volume says anything once G2 is applied

  PART 2 - exit with a trailing stop (30-minute bars from cache/bt_bars.pkl, regular hours only)
    Instead of selling at the open, hold into the next day with a trailing stop and sell at the
    close if it never triggers:
      TS 1% / TS 2%          every trade; stop = highest price since the open - 1% / 2%
      TS-up 1% / TS-up 2%    only when the stock opened above the entry (a gap up); otherwise sell
                             at the open as now
    Compared on the same trades with "sell at the open". Covers only the period and stocks in
    bt_bars.pkl (Feb 2025 - Sep 2026, 191 stocks), so it is a small sample.
    Fills: the stop fills at the stop price, or at the bar's open if the bar opened below it; the
    stop is checked against the trail set by EARLIER bars (a bar's own high cannot raise its stop).
    A trailing stop during after-hours / pre-market cannot be tested here (no extended-hours bars);
    that needs overnight_3ll/ah_exit.py with Alpaca data.

Run from the repo root:
  python candidate_plans/run_overnight_tweak_g2_combos.py
  python candidate_plans/run_overnight_tweak_g2_combos.py --earnings yahoo --g2 0.75
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overnight_tweaks import engine as E  # noqa: E402

TITLE = "G2 combinations - stronger green (up >= {g2:g}% from open) with refill / relative volume / trailing stop"
BARS = os.path.join(E.ROOT, "cache", "bt_bars.pkl")


def g2_pass(P, g2):
    return P.close / P.open - 1 >= g2 / 100


def picks(g2=0.5, max_rank=3, min_rv=None):
    """Walk the dollar-volume ranking down to max_rank and take the first 3 that pass every check."""
    def plan(P):
        rk = P.rank(P.dollar_vol, P.eligible())
        ok = P.filters() & P.market() & g2_pass(P, g2) & (rk <= max_rank)
        if min_rv is not None:
            ok &= P.rel_vol >= min_rv
        order = rk.where(ok).rank(axis=1, method="first")
        return (order <= E.TOP).astype(float) * E.SLOT
    return plan


def make_plans(g2):
    return {
        f"G2 up >= {g2:g}% from open": picks(g2),
        "G2+B5 refill from ranks 4-5": picks(g2, max_rank=5),
        "G2+RV rel. volume >= 1": picks(g2, min_rv=1.0),
        "G2+B5+RV": picks(g2, max_rank=5, min_rv=1.0),
    }


def relvol_split(P, g2):
    _, tr, _ = E.run_plan(P, picks(g2))
    rv = P.rel_vol.stack().reindex(tr.index)
    out = [f"G2 trades split by relative volume (net of costs):"]
    for lab, start in [("full", P.start), ("clean", P.clean_start)]:
        m = tr.index.get_level_values(0) >= start
        out.append(f"  [{lab} window, from {start:%Y-%m-%d}]")
        for lo, hi in [(0, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 1.8), (1.8, 99)]:
            k = m & (rv >= lo).values & (rv < hi).values
            r = tr["net"][k]
            if len(r) > 1:
                t = r.mean() / (r.std() / math.sqrt(len(r)))
                out.append(f"    rel. volume {lo:>3}-{hi if hi < 99 else '':<4}: n {len(r):4d}  avg {1e4 * r.mean():6.1f} bps  t {t:5.2f}")
    return "\n".join(out)


# ----------------------------------------------------------------------------
# Part 2: trailing stop on 30-minute bars
# ----------------------------------------------------------------------------
def trail_exit(bars, trail_pct):
    """bars: one day's 30-min bars (open/high/low/close, in time order). Returns the exit price
    as a multiple of the day's first open."""
    o0 = bars["open"].iloc[0]
    peak = o0
    for o, h, l in zip(bars["open"].values, bars["high"].values, bars["low"].values):
        stop = peak * (1 - trail_pct / 100)
        if l <= stop:
            return min(stop, o) / o0
        peak = max(peak, h)
    return bars["close"].iloc[-1] / o0


def trailing_report(P, g2, cost_bps, stop_pct):
    if not os.path.exists(BARS):
        return "PART 2 skipped: cache/bt_bars.pkl not found."
    b = pd.read_pickle(BARS)
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values(["symbol", "date", "slot"])
    day = {k: g for k, g in b.groupby(["symbol", "date"])}
    lines = ["PART 2 - EXIT WITH A TRAILING STOP (30-minute bars, regular hours)"]
    rows = []
    for pname, plan in [(f"G2", picks(g2)), ("G2+B5", picks(g2, max_rank=5))]:
        W = plan(P)
        tr = W.stack()
        tr = tr[tr > 0]
        recs = []
        for (d, t), w in tr.items():
            x = P.exit_date.get(d)
            g = day.get((t, x))
            if g is None or len(g) < 10:
                continue
            gap = P.ret.at[d, t]                     # close t -> open t+1 (adjusted daily data)
            recs.append(dict(date=d, ticker=t, w=w, gap=gap, bars=g))
        if not recs:
            continue
        n0 = len(recs)
        first, last = min(r["date"] for r in recs), max(r["date"] for r in recs)
        floor = -stop_pct / 100 - E.STOP_SLIP_PCT / 100 if stop_pct else -9
        variants = {"sell at open (now)": None, "TS 1%": (1, False), "TS 2%": (2, False),
                    "TS-up 1%": (1, True), "TS-up 2%": (2, True)}
        res = {}
        for vname, spec in variants.items():
            rets = []
            for r in recs:
                gap = r["gap"]
                if stop_pct and gap <= -stop_pct / 100:
                    rets.append(floor)
                    continue
                if spec is None or (spec[1] and gap <= 0):
                    rets.append(gap)
                    continue
                mult = trail_exit(r["bars"], spec[0])
                rets.append((1 + gap) * mult - 1)
            res[vname] = np.array(rets) - cost_bps / 1e4
        base = res["sell at open (now)"]
        for vname, r in res.items():
            d = r - base
            sd = d.std()
            rows.append(dict(picks=pname, exit=vname, trades=len(r), win_pct=100 * (r > 0).mean(),
                             avg_bps=1e4 * r.mean(), worst_pct=100 * r.min(),
                             vs_open_bps=1e4 * d.mean(),
                             t_vs_open=d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else np.nan))
        lines.append(f"  {pname}: {n0} trades with bars, nights {first:%Y-%m-%d} -> {last:%Y-%m-%d}")
    tb = pd.DataFrame(rows).set_index(["picks", "exit"])
    lines += ["", tb.to_string(float_format=lambda v: f"{v:,.2f}"), "",
              "  vs_open_bps = average change per trade vs selling at the open (same trades);",
              "  t_vs_open = its t-stat (|t| < 2 is easily noise). Per-trade only: a held position also",
              "  ties up the capital during the day, which this table ignores."]
    return "\n".join(lines), tb


def main():
    ap = E.cli(__doc__)
    ap.add_argument("--g2", type=float, default=0.5, help="minimum %% gain from the open (default 0.5)")
    a = ap.parse_args()
    E.STOP_PCT = a.stop_pct
    P = E.Panel(a.earnings, a.refresh)
    E.compare(P, make_plans(a.g2), TITLE.format(g2=a.g2), a.stop_pct, a.cost_bps,
              out_name="tweak7_g2_combos", extra_text=relvol_split(P, a.g2))
    out = trailing_report(P, a.g2, a.cost_bps, a.stop_pct)
    text = out[0] if isinstance(out, tuple) else out
    print("\n" + text)
    with open(os.path.join(E.RESULTS, "tweak7_g2_combos.txt"), "a", encoding="utf-8") as fh:
        fh.write("\n\n" + text + "\n")
    if isinstance(out, tuple):
        out[1].to_csv(os.path.join(E.RESULTS, "tweak7_g2_combos_trailing.csv"), float_format="%.4f")


if __name__ == "__main__":
    main()
