#!/usr/bin/env python3
"""
candidate_plans/run_overnight_spy_bounce_test.py - trade early SPY rebounds before SPY gets back above its
200-day average.

Base: the agreed 3-value SPY filter (claude/overnight-plan-0.3-refill-spy-hysteresis.md):
    0 = off | 1 = on, SPY above SMA200 | 2 = on, SPY 0-1% below SMA200 (beta <= 2); 0 can only go to 1.

Bounce rules - checked each night the agreed filter is 0 (no memory: true tonight -> trade tonight), only while
SPY is no more than --max-dist % below its 200-day average. A bounce night trades like value 2 (beta <= 2).
  bounce X%   : SPY tonight (15:45 price) is at least X% above its lowest close of the previous 10 trading days
  SMA10 up    : SPY tonight is above its 10-day average (today's price included) and that average is rising
                (higher than yesterday's)
  3 up days   : SPY's last 3 closes were each higher than the day before (known before tonight)
Each rule at full size (up to 3 positions) and "max 2" (at most 2 positions on bounce nights, each still 1/3).

Same data and machinery as the band / re-entry tests (full-test caches; 15:45 Alpaca checks; 8% stop replayed
on Alpaca extended-hours bars where cached - new nights need the Alpaca keys, else the daily-bar stop; IBKR fees).

Usage (repo root)
  python candidate_plans/run_overnight_spy_bounce_test.py
  python candidate_plans/run_overnight_spy_bounce_test.py --max-dist 3 --bounces 2,3,4,5
Report: candidate_plans/overnight_tweaks/results/spy_bounce_test_<date>.txt (+ _trades.csv)
"""
import argparse
import datetime as dt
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
import run_overnight_spy_band_test as B  # noqa: E402
import run_overnight_spy_reentry_test as RE  # noqa: E402

PLANS = {"CURRENT (top 3 green)": (0.0, 3), "0.3% + refill 4-5": (0.3, 5)}
BASE = "agreed 3-value plan"


def weights_top(P, thr, max_rank, on, above_sma200, beta_cap, top):
    """weights_below_beta with a per-night number of positions (top: Series of 3 or 2).
    beta_cap: a number (applied on nights SPY is below its average) or a Series of per-night caps."""
    rk = P.ranks()
    up = P.dec_up
    strong = up > 0 if thr == 0 else up >= thr / 100
    if isinstance(beta_cap, pd.Series):
        capf = pd.DataFrame(np.repeat(beta_cap.reindex(P.dates).values[:, None], len(P.tickers), axis=1),
                            index=P.dates, columns=P.tickers)
        beta_ok = (P.beta <= capf) | ~P.market_frame(~above_sma200)
    else:
        beta_ok = (P.beta <= beta_cap) | ~P.market_frame(~above_sma200)
    ok = P.dec_above & ~P.earnings & strong & P.market_frame(on) & (rk <= max_rank) & beta_ok
    order = rk.where(ok).rank(axis=1, method="first")
    lim = pd.DataFrame(np.repeat(top.values[:, None], len(P.tickers), axis=1), index=P.dates, columns=P.tickers)
    return (order <= lim).astype(float) / F.TOP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--band", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0, help="beta cap on value-2 nights")
    ap.add_argument("--bounce-beta", type=float, default=None,
                    help="beta cap on bounce nights (value 3); default = --beta. 3 = the normal rule (no extra check)")
    ap.add_argument("--max-dist", type=float, default=3.0, help="bounce rules only while SPY is at most this %% below SMA200")
    ap.add_argument("--bounces", default="2,3,4,5", help="bounce sizes (%% above the 10-day low)")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20)
    a = ap.parse_args()

    first_day = pd.Timestamp(dt.date.today()) - pd.DateOffset(years=10) - pd.DateOffset(days=420)
    try:
        hist = F.load_membership(True)
    except SystemExit:
        hist = F.load_membership(False)
    snaps = F.snapshot_sets(hist, first_day)
    members = sorted(set().union(*[s for _, s in snaps]))
    wanted = sorted({c for s in members for c in F.ALIASES.get(s, []) + [s]} | {"SPY"})
    data = F.download_prices(wanted, first_day, refresh=False)
    import backtest_3ll_overnight as bt
    ev = bt.earnings_events([t for t in data if t != "SPY"], max_age_days=365)
    earn = {t: set(E._norm_ny(pd.DatetimeIndex(v))) for t, v in ev.items() if len(v)}
    P = F.FullPanel(data, snaps, earn, 10)
    import ah_exit
    try:
        hdr = ah_exit.headers()
    except SystemExit as e:
        print(f"  {e} - using cached Alpaca data only")
        hdr = None
    dec = F.alpaca_1545(P, 6, hdr)
    P.apply_1545(dec)
    ratio, _ = B.spy_ratio(P, dec)
    p = RE.spy_decision_price(P, dec)
    c = P.spy.reindex(P.dates).astype(float)
    end, win = P.end, slice(P.start, P.end)

    agreed = RE.state_series(ratio, a.band, None)
    sma_on = (ratio > 0).fillna(False)
    zone = (agreed == 0) & (ratio > -a.max_dist / 100) & (ratio <= 0)

    low10 = c.shift(1).rolling(10).min()
    sma10_d = (c.rolling(9).sum().shift(1) + p) / 10
    sma10_y = c.rolling(10).mean().shift(1)
    up3 = (c.shift(1) > c.shift(2)) & (c.shift(2) > c.shift(3)) & (c.shift(3) > c.shift(4))
    rules = {f"bounce {x:g}%": (p / low10 - 1 >= x / 100) for x in
             [float(v) for v in a.bounces.split(",") if v.strip()]}
    rules["SMA10 up"] = (p > sma10_d) & (sma10_d > sma10_y)
    rules["3 up days"] = up3

    bbeta = a.beta if a.bounce_beta is None else a.bounce_beta
    variants = {BASE: (agreed > 0, pd.Series(3, index=P.dates), pd.Series(False, index=P.dates))}
    for rn, cond in rules.items():
        bnight = zone & cond.fillna(False)
        for size, k in (("", 3), (", max 2", 2)):
            top = pd.Series(np.where(bnight, k, 3), index=P.dates)
            variants[rn + size] = ((agreed > 0) | bnight, top, bnight)

    def caps(bn):
        cap = pd.Series(a.beta, index=P.dates)
        cap[bn.reindex(P.dates).fillna(False).values] = bbeta
        return cap
    W = {(pn, vn): weights_top(P, thr, mr, on, sma_on, caps(bn), top)
         for pn, (thr, mr) in PLANS.items() for vn, (on, top, bn) in variants.items()}
    print("Stop replay (Alpaca extended-hours bars; new nights downloaded and cached) ...")
    ah, n_cells, raw = F.stop_returns(P, list(W.values()), a.stop_pct, a.slip, hdr)
    R = F.returns_matrix(P, a.stop_pct, ah)
    stopped = {k: v[0] for k, v in ah.items()}
    res = {k: F.run_ibkr(P, w, R, a.capital, raw, stopped) for k, w in W.items()}

    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    halves = [(P.start, P.dates[P.dates < mid][-1]), (mid, end)]
    cur = None
    lines = ["Overnight plans - trading early SPY rebounds below the 200-day average", "=" * 72, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | base = agreed 3-value "
             f"filter ({a.band:g}% hysteresis, beta <= {a.beta:g} below) | bounce nights beta <= {bbeta:g} | "
             f"bounce rules while SPY is 0-{a.max_dist:g}% below "
             f"SMA200 and the filter is 0 | IBKR fees, capital {a.capital:,.0f} | stop replayed for {len(ah):,} of "
             f"{n_cells:,} trades", "",
             f"Nights the agreed filter is 0 with SPY 0-{a.max_dist:g}% below its average: {int(zone.loc[win].sum())}", ""]

    fb = [dict(rule=vn, bounce_nights=int(b.loc[win].sum()),
               episodes=int((b.astype(bool) & ~b.astype(bool).shift(1, fill_value=False)).loc[win].sum()))
          for vn, (_, _, b) in variants.items() if not vn.endswith("max 2")]
    lines += ["BOUNCE NIGHTS (filter 0, rule true, SPY within range)",
              pd.DataFrame(fb).set_index("rule").to_string(), ""]

    cols = ["trades", "win_pct", "avg_bps", "cagr", "max_dd", "sharpe", "expo_pct"]
    added = []
    for pn in PLANS:
        base = res[(pn, BASE)][0]
        rows = []
        for vn, (_, _, bn) in variants.items():
            d, tr, ex = res[(pn, vn)]
            r = E.summarize(vn, d, tr, ex, base, P.start, end)
            hv = [E.summarize("", d.loc[:s1], tr, ex, base.loc[:s1], s0, s1)["vs_cur_bps_yr"] for s0, s1 in halves]
            yrs = E.yearly(d.loc[win]) - E.yearly(base.loc[win])
            rows.append({**{k: r[k] for k in ["plan"] + cols}, "vs_agreed_bps_yr": r["vs_cur_bps_yr"],
                         "t_vs_agreed": r["t_vs_cur"], "1st_half": hv[0], "2nd_half": hv[1],
                         "years_ahead": f"{int((yrs > 0).sum())}/{int((yrs.abs() > 1e-9).sum())}",
                         "ending_value": a.capital * (1 + d.loc[win]).prod()})
            if vn != BASE:
                td = tr.index.get_level_values(0)
                tt = tr[(td >= P.start) & (td <= end)]
                x = tt[bn.reindex(tt.index.get_level_values(0)).values]["net"]
                g = RE.grp(x)
                added.append(dict(plan=pn, rule=vn, trades=g["trades"], win_pct=g["win_pct"], avg_bps=g["avg_bps"],
                                  median_bps=g["median_bps"], t_stat=g["t_stat"], worst_pct=g["worst_pct"],
                                  sum_net_pct=100 * x.sum()))
        lines += [f"{pn} - FULL PERIOD (vs the agreed 3-value plan)",
                  pd.DataFrame(rows).set_index("plan").to_string(float_format=lambda v: f"{v:,.2f}"), ""]
        yt = pd.DataFrame({vn: E.yearly(res[(pn, vn)][0].loc[win]) for vn in variants if not vn.endswith("max 2")})
        lines += [f"{pn} - RETURN BY YEAR (%) (full-size versions)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]

    lines += ["BOUNCE-NIGHT TRADES ONLY (net of fees, per trade; normal trades average about +22 bps)",
              pd.DataFrame(added).set_index(["plan", "rule"]).to_string(float_format=lambda v: f"{v:,.2f}"), ""]

    # episodes (0.3% + refill, full size)
    pn = "0.3% + refill 4-5"
    for vn, (_, _, bn) in variants.items():
        if vn == BASE or vn.endswith("max 2"):
            continue
        b = bn.loc[win]
        if not b.any():
            continue
        tr = res[(pn, vn)][1]
        ep, grp_id = [], (b != b.shift(1)).cumsum()
        for _, seg in b[b].groupby(grp_id[b]):
            d0, d1 = seg.index[0], seg.index[-1]
            t = tr[(tr.index.get_level_values(0) >= d0) & (tr.index.get_level_values(0) <= d1)]
            t = t[bn.reindex(t.index.get_level_values(0)).values]
            ep.append(dict(start=f"{d0:%Y-%m-%d}", end=f"{d1:%Y-%m-%d}", nights=len(seg),
                           spy_vs_sma200_at_start=100 * ratio.loc[d0], trades=len(t),
                           tickers=" ".join(t.index.get_level_values(1)), sum_net_pct=100 * t["net"].sum()))
        lines += [f"{pn} - EPISODES: {vn}",
                  pd.DataFrame(ep).to_string(index=False, float_format=lambda v: f"{v:+.2f}"), ""]

    lines += ["Caution: several rules and sizes on one history; bounce nights are few. Trust a rule only if it helps",
              "both plans and both halves, its bounce trades are clearly positive on their own, and the episodes show",
              "it is not just one or two lucky rebounds."]
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(E.RESULTS, exist_ok=True)
    tag = "" if (a.max_dist == 3.0 and bbeta == a.beta) else f"_D{a.max_dist:g}_bbeta{bbeta:g}"
    out = os.path.join(E.RESULTS, f"spy_bounce_test_{dt.date.today():%Y-%m-%d}{tag}.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    allt = []
    for (pn, vn), (d, tr, ex) in res.items():
        t = tr.reset_index()
        t.columns = ["date", "ticker"] + list(t.columns[2:])
        t = t[t["date"] >= P.start]
        t.insert(0, "rule", vn)
        t.insert(0, "plan", pn)
        t["bounce_night"] = variants[vn][2].reindex(pd.DatetimeIndex(t["date"])).values
        t["spy_vs_sma200_pct"] = 100 * ratio.reindex(pd.DatetimeIndex(t["date"])).values
        allt.append(t)
    pd.concat(allt).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
