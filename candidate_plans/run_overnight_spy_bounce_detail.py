#!/usr/bin/env python3
"""
candidate_plans/run_overnight_spy_bounce_detail.py - detailed look at the "bounce off the low" rule.

Rule (see run_overnight_spy_bounce_test.py): on nights the agreed 3-value SPY filter is 0 and SPY is no more
than D% below its 200-day average, trade (like value 2: beta <= 2) if SPY's 15:45 price is at least X% above
its lowest close of the previous N trading days. No memory: true tonight -> trade tonight.

Sections
  A. Parameter grid: X (bounce %) x N (low window, days) x D (max distance below SMA200) -> extra return vs the
     agreed plan, for 0.3% + refill (all D) and the current plan (main D). Look for a smooth region.
  B. Main setting (default X=2, N=10, D=3): drop the best / worst 1-3 episodes -> how much rests on a few rebounds.
  C. Main setting: bounce-night trades split by SPY distance, bounce size, night number in the episode, rank,
     beta, and whether SPY was up or down on the day at 15:45.
  D. Main setting: every bounce-night trade.

Same data and machinery as the other SPY tests (full-test caches; 15:45 Alpaca checks; 8% stop replay where
cached - new nights need the Alpaca keys, else the daily-bar stop; IBKR fees).

Usage (repo root)
  python candidate_plans/run_overnight_spy_bounce_detail.py
  python candidate_plans/run_overnight_spy_bounce_detail.py --main 2,10,3
Report: candidate_plans/overnight_tweaks/results/spy_bounce_detail_<date>.txt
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
import run_overnight_spy_band_test as B  # noqa: E402
import run_overnight_spy_reentry_test as RE  # noqa: E402
import run_overnight_spy_bounce_test as BT  # noqa: E402

PLANS = {"CURRENT (top 3 green)": (0.0, 3), "0.3% + refill 4-5": (0.3, 5)}
NEW = "0.3% + refill 4-5"


def fl(v, f="{:+.0f}"):
    return "" if pd.isna(v) else f.format(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--band", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--bounces", default="1,1.5,2,2.5,3,4")
    ap.add_argument("--windows", default="5,10,15,20")
    ap.add_argument("--dists", default="2,3,4,5")
    ap.add_argument("--main", default="2,10,3", help="X,N,D of the main setting")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20)
    a = ap.parse_args()
    Xs = [float(v) for v in a.bounces.split(",")]
    Ns = [int(v) for v in a.windows.split(",")]
    Ds = [float(v) for v in a.dists.split(",")]
    mX, mN, mD = (float(v) for v in a.main.split(","))
    mN = int(mN)

    # ---- data (same as the other SPY tests) ----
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
    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    halves = [(P.start, P.dates[P.dates < mid][-1]), (mid, end)]

    agreed = RE.state_series(ratio, a.band, None)
    agreed_on = agreed > 0
    sma_on = (ratio > 0).fillna(False)
    three = pd.Series(3, index=P.dates)
    bounce = {n: p / c.shift(1).rolling(n).min() - 1 for n in Ns}

    def bnights(X, N, D):
        return ((agreed == 0) & (ratio > -D / 100) & (ratio <= 0) & (bounce[N] >= X / 100)).fillna(False)

    # all weights first, so one stop replay covers every trade
    W = {}
    for pn, (thr, mr) in PLANS.items():
        W[(pn, "agreed")] = BT.weights_top(P, thr, mr, agreed_on, sma_on, a.beta, three)
        for X in Xs:
            for N in Ns:
                for D in Ds:
                    if pn != NEW and D != mD:
                        continue
                    W[(pn, (X, N, D))] = BT.weights_top(P, thr, mr, agreed_on | bnights(X, N, D), sma_on, a.beta, three)
    print(f"{len(W)} variants; stop replay (Alpaca extended-hours bars; new nights downloaded and cached) ...")
    ah, n_cells, raw = F.stop_returns(P, list(W.values()), a.stop_pct, a.slip, hdr)
    R = F.returns_matrix(P, a.stop_pct, ah)
    stopped = {k: v[0] for k, v in ah.items()}
    run = lambda w: F.run_ibkr(P, w, R, a.capital, raw, stopped)
    res = {}
    for i, (k, w) in enumerate(W.items(), 1):
        res[k] = run(w)
        if i % 25 == 0:
            print(f"  {i}/{len(W)}")

    def vs(pn, key, base_key="agreed"):
        d, tr, ex = res[(pn, key)]
        base = res[(pn, base_key)][0]
        r = E.summarize("", d, tr, ex, base, P.start, end)
        hv = [E.summarize("", d.loc[:s1], tr, ex, base.loc[:s1], s0, s1)["vs_cur_bps_yr"] for s0, s1 in halves]
        return r, hv

    lines = ["Overnight plans - 'bounce off the low' SPY rule in detail", "=" * 58, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | base = agreed 3-value "
             f"filter | bounce nights trade with beta <= {a.beta:g} | IBKR fees, capital {a.capital:,.0f} | stop replayed "
             f"for {len(ah):,} of {n_cells:,} trades",
             f"Rule: filter 0, SPY 0-D% below SMA200, SPY 15:45 price >= X% above its lowest close of the previous N days.",
             f"Main setting: X={mX:g}%, N={mN}, D={mD:g}%", ""]

    # ---- A. grid ----
    lines += ["A. PARAMETER GRID - extra return vs the agreed plan (bps/yr; 100 = 1%/yr). Rows N = low window (days),",
              "   columns X = bounce size (%). Worst drawdown is listed only where it differs from the agreed plan.", ""]
    base_dd = {pn: E.curve(res[(pn, "agreed")][0].loc[win])["max_dd"] for pn in PLANS}
    for pn in (NEW, "CURRENT (top 3 green)"):
        for D in (Ds if pn == NEW else [mD]):
            g = pd.DataFrame(index=[f"N={n}" for n in Ns], columns=[f"X={x:g}%" for x in Xs], dtype=object)
            gt = g.copy()
            gh = g.copy()
            dd_notes = []
            for N in Ns:
                for X in Xs:
                    r, hv = vs(pn, (X, N, D))
                    g.loc[f"N={N}", f"X={X:g}%"] = fl(r["vs_cur_bps_yr"])
                    gt.loc[f"N={N}", f"X={X:g}%"] = fl(r["t_vs_cur"], "{:+.1f}")
                    gh.loc[f"N={N}", f"X={X:g}%"] = f"{fl(hv[0])}/{fl(hv[1])}"
                    if abs(r["max_dd"] - base_dd[pn]) > 0.05:
                        dd_notes.append(f"X={X:g}% N={N}: {r['max_dd']:.1f}%")
            lines += [f"{pn} | D = {D:g}% (SPY at most {D:g}% below its average)",
                      "  extra return (bps/yr):", g.to_string(),
                      "  t-stat:", gt.to_string(),
                      "  1st half / 2nd half (bps/yr):", gh.to_string(),
                      "  worst drawdown changed: " + ("; ".join(dd_notes) if dd_notes else
                                                       f"none (all {base_dd[pn]:.1f}%)"), ""]

    # ---- main setting details ----
    key = (mX, mN, mD)
    bn = bnights(mX, mN, mD)
    d_m, tr_m, _ = res[(NEW, key)]
    td = tr_m.index.get_level_values(0)
    tr_m = tr_m[(td >= P.start) & (td <= end)]
    bt_tr = tr_m[bn.reindex(tr_m.index.get_level_values(0)).values].copy()
    b = bn.loc[win]
    gid = (b != b.shift(1)).cumsum()
    episodes = []
    for _, seg in b[b].groupby(gid[b]):
        d0, d1 = seg.index[0], seg.index[-1]
        t = bt_tr[(bt_tr.index.get_level_values(0) >= d0) & (bt_tr.index.get_level_values(0) <= d1)]
        episodes.append(dict(start=d0, end=d1, nights=len(seg), trades=len(t),
                             sum_net=t["net"].sum() if len(t) else 0.0, dates=list(seg.index)))
    epi = pd.DataFrame(episodes)

    # ---- B. leave-out ----
    lines += [f"B. MAIN SETTING ({NEW}, X={mX:g}%, N={mN}, D={mD:g}%): DROPPING THE BEST / WORST EPISODES",
              f"   {len(epi)} episodes, {int(b.sum())} bounce nights, {len(bt_tr)} bounce trades", ""]
    rows = []
    thr, mr = PLANS[NEW]
    traded = epi[epi["trades"] > 0].sort_values("sum_net")
    for lab, drop in [("all episodes", [])] + \
                     [(f"without best {k}", list(traded.tail(k).index)) for k in (1, 2, 3, 4)] + \
                     [(f"without worst {k}", list(traded.head(k).index)) for k in (1, 2, 3)]:
        off = pd.Series(False, index=P.dates)
        for i in drop:
            off.loc[epi.loc[i, "dates"]] = True
        w = BT.weights_top(P, thr, mr, agreed_on | (bn & ~off), sma_on, a.beta, three)
        d, tr, ex = run(w)
        base = res[(NEW, "agreed")][0]
        r = E.summarize(lab, d, tr, ex, base, P.start, end)
        tdd = tr.index.get_level_values(0)
        x = tr[(tdd >= P.start) & (tdd <= end)]
        x = x[(bn & ~off).reindex(x.index.get_level_values(0)).values]["net"]
        rows.append(dict(version=lab, dropped=", ".join(f"{epi.loc[i, 'start']:%Y-%m-%d} ({100 * epi.loc[i, 'sum_net']:+.1f}%)"
                                                        for i in drop) or "-",
                         bounce_trades=len(x), avg_bps=1e4 * x.mean() if len(x) else np.nan,
                         vs_agreed_bps_yr=r["vs_cur_bps_yr"], t=r["t_vs_cur"], cagr=r["cagr"], max_dd=r["max_dd"]))
    lines += [pd.DataFrame(rows).set_index("version").to_string(float_format=lambda v: f"{v:,.2f}"), ""]

    # ---- C. breakdowns ----
    dates = bt_tr.index.get_level_values(0)
    tick = bt_tr.index.get_level_values(1)
    night_no = {}
    for _, e in epi.iterrows():
        for k, d in enumerate(e["dates"], 1):
            night_no[d] = k
    spy_day = (p / c.shift(1) - 1)
    bt_tr["spy_vs_sma200_pct"] = 100 * ratio.reindex(dates).values
    bt_tr["bounce_pct"] = 100 * bounce[mN].reindex(dates).values
    bt_tr["night_in_episode"] = [night_no.get(d, np.nan) for d in dates]
    bt_tr["rank"] = [P.ranks().at[d, s] for d, s in zip(dates, tick)]
    bt_tr["beta"] = [P.beta.at[d, s] for d, s in zip(dates, tick)]
    bt_tr["spy_today_pct"] = 100 * spy_day.reindex(dates).values
    bt_tr["stock_up_from_open_pct"] = [100 * P.dec_up.at[d, s] for d, s in zip(dates, tick)]

    def split(col, bins, labels=None):
        cut = pd.cut(bt_tr[col], bins, labels=labels)
        out = {lab: RE.grp(bt_tr["net"][cut == lab]) for lab in cut.cat.categories}
        df = pd.DataFrame(out).T[["trades", "win_pct", "avg_bps", "median_bps", "t_stat", "worst_pct"]]
        df["sum_net_pct"] = [100 * bt_tr["net"][cut == lab].sum() for lab in cut.cat.categories]
        return df.to_string(float_format=lambda v: f"{v:,.2f}")

    lines += [f"C. MAIN SETTING: BOUNCE-NIGHT TRADES SPLIT ({len(bt_tr)} trades; normal trades average about +22 bps)", "",
              "SPY distance below its 200-day average (%)",
              split("spy_vs_sma200_pct", [-mD - 0.01] + [v for v in (-2.0, -1.0) if v > -mD - 0.01] + [0.0001]), "",
              f"Bounce size: SPY above its {mN}-day low (%)",
              split("bounce_pct", [0, 3, 4, 6, 100], ["2-3%", "3-4%", "4-6%", "6%+"]), "",
              "Night number within the episode",
              split("night_in_episode", [0, 1, 2, 3, 100], ["1st night", "2nd", "3rd", "4th+"]), "",
              "Rank (dollar volume)",
              split("rank", [0, 3, 5], ["ranks 1-3", "ranks 4-5 (refill)"]), "",
              "Stock beta",
              split("beta", [-10, 1.25, 1.5, 2.01], ["<= 1.25", "1.25-1.5", "1.5-2"]), "",
              "SPY on the day at 15:45 (vs yesterday's close)",
              split("spy_today_pct", [-100, 0, 1, 100], ["SPY down today", "up 0-1%", "up 1%+"]), "",
              "The stock's own move from today's open (%)",
              split("stock_up_from_open_pct", [0, 1, 2, 100], ["0.3-1%", "1-2%", "2%+"]), ""]

    # ---- D. trade list ----
    tl = bt_tr.reset_index()[["date", "ticker", "rank", "beta", "spy_vs_sma200_pct", "bounce_pct", "spy_today_pct",
                              "night_in_episode", "stock_up_from_open_pct", "net"]].copy()
    tl["net"] = 100 * tl["net"]
    tl["date"] = tl["date"].dt.strftime("%Y-%m-%d")
    tl = tl.rename(columns={"net": "net_pct", "spy_vs_sma200_pct": "spy_vs_sma200", "stock_up_from_open_pct": "stock_vs_open",
                            "night_in_episode": "night"})
    lines += [f"D. MAIN SETTING: EVERY BOUNCE-NIGHT TRADE (%)",
              tl.to_string(index=False, float_format=lambda v: f"{v:+.2f}"), "",
              "Caution: a grid on one history always has a best cell. Judge the region, the halves and section B,",
              "not the single best number."]
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(E.RESULTS, exist_ok=True)
    tag = "" if a.main == "2,10,3" else f"_X{mX:g}_N{mN}_D{mD:g}"
    out = os.path.join(E.RESULTS, f"spy_bounce_detail_{dt.date.today():%Y-%m-%d}{tag}.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nSaved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
