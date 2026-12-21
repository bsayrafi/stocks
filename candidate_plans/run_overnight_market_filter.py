#!/usr/bin/env python3
"""
candidate_plans/run_overnight_market_filter.py - faster market filters for the overnight plans.

The plans trade only while SPY is above its 200-day average. That filter is slow: it switches off
weeks into a decline and back on weeks into a recovery. This tests filters built from SPY's
velocity (how fast it moves) and acceleration (whether that speed is rising), and shorter averages,
on both CURRENT (top 3 green) and G2 + refill ranks 4-5.

Definitions (SPY close, known at the buy day's close)
  velocity     = % change of SPY's 20-day EMA over the last 10 days (a smoothed speed)
  acceleration = velocity today - velocity 10 days ago (is the speed rising?)
  ROC20        = SPY's own % change over 20 days

Filters ("on" = trading allowed that night)
  F0  SMA200                      SPY > 200-day average (the plans now)
  F1  SMA100                      SPY > 100-day average
  F2  SMA50                       SPY > 50-day average
  F3  ROC20 > 0                   SPY higher than 20 days ago
  F4  velocity > 0                smoothed trend pointing up
  F5  SMA200 & velocity > 0       stricter: also switches off when the trend rolls over above the 200-day
  F6  SMA200 | (SMA50 & vel > 0 & acc > 0)   back on early: below the 200-day only in a fresh, speeding-up recovery
  F7  F5 | (SMA50 & vel > 0 & acc > 0)       both: off earlier and back on earlier
  F8  velocity > 0 | acceleration > 0        on unless the trend is down AND still speeding down

The report shows, for each filter: nights on, switches per year (whipsaw), results for both plans
(full period and each half), and how many trading days earlier/later it switched off and back on
than the 200-day filter around each decline.

Data: the full test's data when it has been run (cache/overnight_full_test/prices.pkl: point-in-time
S&P 500, full earnings history), otherwise --offline (cache_3ll_prices.pkl, earnings from 2021).
Stop: 8% on the next open (daily bars). Checks on the final close.

Usage (repo root)
  python candidate_plans/run_overnight_market_filter.py
  python candidate_plans/run_overnight_market_filter.py --offline
"""
import argparse
import datetime as dt
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, "overnight_gap")):
    if p not in sys.path:
        sys.path.insert(0, p)
from overnight_tweaks import engine as E  # noqa: E402
import run_overnight_g2_refill_full_test as F  # noqa: E402

PLANS = {"CURRENT": (0.0, 3), "G2+refill": (0.5, 5)}


def load_panel(offline, years=10):
    snaps = F.snapshot_sets(F.load_membership(offline), pd.Timestamp(dt.date.today())
                            - pd.DateOffset(years=years) - pd.DateOffset(days=420))
    full = os.path.join(F.CACHE_DIR, "prices.pkl")
    if not offline and os.path.exists(full):
        data = pd.read_pickle(full)["data"]
        import backtest_3ll_overnight as bt
        ev = bt.earnings_events([t for t in data if t != "SPY"])
        earn = {t: set(E._norm_ny(pd.DatetimeIndex(v))) for t, v in ev.items() if len(v)}
        src = "full test data (point-in-time S&P 500, full earnings history)"
    else:
        if not offline:
            print("No full-test data yet (run run_overnight_g2_refill_full_test.py first) - using --offline")
        data = F.offline_prices()
        earn, _, _ = E.load_earnings([t for t in data if t != "SPY"], "cache")
        src = "OFFLINE (stocks in cache_3ll_prices.pkl, point-in-time membership, earnings from 2021)"
    return F.FullPanel(data, snaps, earn, years), src


def filters(spy):
    sma = lambda n: spy > spy.rolling(n).mean()
    ema = spy.ewm(span=20, adjust=False).mean()
    vel = ema.pct_change(10)
    acc = vel - vel.shift(10)
    roc20 = spy.pct_change(20)
    f0, f50 = sma(200), sma(50)
    fresh = f50 & (vel > 0) & (acc > 0)
    f5 = f0 & (vel > 0)
    return {
        "F0 SMA200 (now)": f0,
        "F1 SMA100": sma(100),
        "F2 SMA50": f50,
        "F3 ROC20 > 0": roc20 > 0,
        "F4 velocity > 0": vel > 0,
        "F5 SMA200 & vel > 0": f5,
        "F6 SMA200 | fresh recovery": f0 | fresh,
        "F7 F5 | fresh recovery": f5 | fresh,
        "F8 vel > 0 | acc > 0": (vel > 0) | (acc > 0),
    }, dict(vel=vel, acc=acc)


def weights(P, thr, max_rank, mkt):
    rk = P.ranks()
    up = P.close / P.open - 1
    strong = up > 0 if thr == 0 else up >= thr / 100
    ok = P.above_sma & ~P.earnings & strong & P.market_frame(mkt.reindex(P.dates).fillna(False)) & (rk <= max_rank)
    order = rk.where(ok).rank(axis=1, method="first")
    return (order <= 3).astype(float) / 3


def _nearest_switch(f, k, to_on, before=60, after=20):
    """Trading days between the filter's switch nearest to night k and k (+ = the filter switched first)."""
    lo, hi = max(1, k - before), min(len(f) - 1, k + after)
    v = f.values.astype(bool)
    sw = [i for i in range(lo, hi + 1) if (v[i] and not v[i - 1]) == to_on and v[i] != v[i - 1]]
    if not sw:
        return np.nan
    return k - min(sw, key=lambda i: abs(i - k))


def timing(f0, f, start, end):
    """For each 200-day decline (off >= 10 nights): trading days the filter switched off before / back
    on before the 200-day filter (positive = earlier)."""
    f0, f = f0.loc[start:end], f.loc[start:end]
    idx = f0.index
    off = (~f0).astype(int)
    runs = (off.diff().fillna(0) != 0).cumsum()
    rows = []
    for _, g in off[off == 1].groupby(runs[off == 1]):
        if len(g) < 10:
            continue
        s, e = idx.get_loc(g.index[0]), idx.get_loc(g.index[-1]) + 1     # e = first night back on (F0)
        lead_off = _nearest_switch(f, s, to_on=False)
        lead_on = _nearest_switch(f, e, to_on=True) if e < len(f) else np.nan
        rows.append(dict(decline=f"{idx[s]:%Y-%m-%d}", nights=len(g), off_earlier=lead_off, on_earlier=lead_on))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cost-bps", type=float, default=2.0)
    a = ap.parse_args()
    P, src = load_panel(a.offline)
    end = P.end
    R = E.apply_stop(P.ret, 8)
    spy = P.spy.reindex(P.dates)
    flt, extra = filters(spy)
    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    lines = ["Overnight plans - faster market filters (velocity / acceleration / shorter averages)", "=" * 82, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | "
             f"cost {a.cost_bps:g} bps | data: {src}", ""]

    # filter behaviour
    rows = []
    for n, f in flt.items():
        s = f.loc[P.start:end]
        sw = (s.astype(int).diff().abs() == 1).sum()
        rows.append(dict(filter=n, nights_on_pct=100 * s.mean(), switches_per_year=sw / (len(s) / 252),
                         now="ON" if bool(f.loc[:end].iloc[-1]) else "off"))
    lines += ["FILTER BEHAVIOUR", pd.DataFrame(rows).set_index("filter").to_string(float_format=lambda v: f"{v:.1f}"),
              f"  SPY on {end:%Y-%m-%d}: {spy.loc[end]:.2f} | SMA50 {spy.rolling(50).mean().loc[end]:.2f} | "
              f"SMA200 {spy.rolling(200).mean().loc[end]:.2f} | velocity {100 * extra['vel'].loc[end]:+.2f}% | "
              f"acceleration {100 * extra['acc'].loc[end]:+.2f}%", ""]

    # results
    for pname, (thr, mr) in PLANS.items():
        res = {n: F.run(P, weights(P, thr, mr, f), R, a.cost_bps) for n, f in flt.items()}
        base = res["F0 SMA200 (now)"][0]
        for lab, s0, s1 in [("FULL", P.start, end), ("FIRST HALF", P.start, P.dates[P.dates < mid][-1]),
                            ("SECOND HALF", mid, end)]:
            rws = [E.summarize(n, d.loc[:s1], tr, ex, base.loc[:s1], s0, s1) for n, (d, tr, ex) in res.items()]
            tb, txt = F.table(rws)
            cols = ["trades", "avg_bps", "cagr", "max_dd", "sharpe", "expo_pct", "vs_cur_bps_yr", "t_vs_cur"]
            tb2 = tb[cols].copy()
            tb2 = tb2.rename(columns={"vs_cur_bps_yr": "vs_F0_bps_yr", "t_vs_cur": "t_vs_F0"})
            lines += [f"{pname} - {lab} {s0:%Y-%m-%d} -> {s1:%Y-%m-%d}",
                      tb2.to_string(float_format=lambda v: f"{v:,.2f}"), ""]
        yt = pd.DataFrame({n: E.yearly(d.loc[P.start:end]) for n, (d, _, _) in res.items()}).T
        lines += [f"{pname} - RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]

    # timing
    lines += ["TIMING vs the 200-day filter around each decline (trading days; + = earlier, - = later)"]
    trows = []
    for n, f in flt.items():
        if n.startswith("F0"):
            continue
        for r in timing(flt["F0 SMA200 (now)"], f, P.start, end):
            trows.append(dict(filter=n, **r))
    tt = pd.DataFrame(trows)
    if len(tt):
        lines += [tt.pivot_table(index="filter", columns="decline", values="off_earlier", aggfunc="first")
                  .to_string(float_format=lambda v: f"{v:+.0f}"),
                  "  ^ switched OFF this many days before the 200-day filter", "",
                  tt.pivot_table(index="filter", columns="decline", values="on_earlier", aggfunc="first")
                  .to_string(float_format=lambda v: f"{v:+.0f}"),
                  "  ^ switched back ON this many days before the 200-day filter (decline = start date)", ""]
    lines += ["vs_F0_bps_yr = extra return per year vs the 200-day filter (100 = 1%/yr); t_vs_F0 = its t-stat",
              "(|t| < 2 is easily noise). Nine filters on one history: expect one to look good by luck - trust a",
              "filter only if it helps both plans AND both halves."]
    text = "\n".join(lines)
    print(text)
    os.makedirs(E.RESULTS, exist_ok=True)
    out = os.path.join(E.RESULTS, f"market_filter_{dt.date.today():%Y-%m-%d}" + ("_offline" if "OFFLINE" in src else "") + ".txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nSaved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
