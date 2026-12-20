#!/usr/bin/env python3
"""
candidate_plans/run_overnight_spy_band_test.py - relax the SPY 200-day filter by a band.

Today both overnight plans trade only while SPY is above its 200-day average (checked at 15:45 New York
with today's price). This tests letting them trade while SPY is at most B% BELOW the average:

    trade if  SPY_1545 > SMA200 x (1 - B/100)          (B = 0 is today's rule)

Bands tested: 0 (now), 0.25, 0.5, 0.75, 1, 1.5, 2, 3 %, and no market filter at all.
Plus "hysteresis" versions: switch OFF only when SPY falls B% below the average, but switch back ON
only when SPY is above the average again (fewer on/off flips near the line).

Both plans: CURRENT (top 3 green, no refill) and 0.3% + refill ranks 4-5 (the new plan).

Same data and machinery as candidate_plans/run_overnight_g2_refill_full_test.py:
  point-in-time S&P 500, full Yahoo earnings history, 15:45 Alpaca decision prices, 8% stop replayed
  on Alpaca extended-hours bars, IBKR Tiered fees on real share counts.
Uses the full test's caches (cache/overnight_full_test/, overnight_3ll/earnings_cache.pkl) so the
numbers for B = 0 match the full test. Nights that only the wider bands trade were not traded by the
full test, so their extended-hours bars are downloaded from Alpaca on the first run (keys in .env;
a few minutes, cached afterwards). Without keys those few trades use the daily-bar stop.

The key question is in the "EXTRA NIGHTS" table: the trades a band adds (SPY between B% below and the
average). If those trades are about break-even or negative, the band only adds risk.

Usage (repo root)
  python candidate_plans/run_overnight_spy_band_test.py
  python candidate_plans/run_overnight_spy_band_test.py --capital 25000
  python candidate_plans/run_overnight_spy_band_test.py --bands 0,0.5,1,2
  python candidate_plans/run_overnight_spy_band_test.py --bands 0 --hyst 1,2 --below-beta 1,1.25,1.5,2
      (hysteresis bands; on nights SPY is below its average, also require beta <= the cap)
Report: candidate_plans/overnight_tweaks/results/spy_band_test_<date>.txt (+ _trades.csv)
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
for p in (HERE, ROOT, os.path.join(ROOT, "overnight_3ll")):
    if p not in sys.path:
        sys.path.insert(0, p)
from overnight_tweaks import engine as E  # noqa: E402
import run_overnight_g2_refill_full_test as F  # noqa: E402

PLANS = {"CURRENT (top 3 green)": (0.0, 3), "0.3% + refill 4-5": (0.3, 5)}


# ----------------------------------------------------------------------------
# SPY distance from its 200-day average at decision time
# ----------------------------------------------------------------------------
def spy_ratio(P, dec):
    """SPY / SMA200 - 1 per night, using the 15:45 Alpaca price where cached (as the live picker
    does), else the close - exactly the inputs of the full test's SPY filter."""
    p = P.spy.reindex(P.dates).astype(float).copy()
    src = pd.Series("close", index=P.dates)
    for d, row in dec.items():
        if d not in p.index:
            continue
        sp = row.get("SPY")
        if sp and sp[0] and sp[0] > 0:
            o = P.spy_open_adj.loc[d]
            if np.isfinite(o):
                p.loc[d] = sp[1] * o / sp[0]
                src.loc[d] = "15:45"
    sma = (P.spy_s199.reindex(P.dates) + p) / 200
    return p / sma - 1, src


def band_filter(ratio, band_pct, hysteresis=False):
    if band_pct is None:                                   # no market filter
        return pd.Series(True, index=ratio.index)
    lo = -band_pct / 100
    if not hysteresis:
        return (ratio > lo).fillna(False)
    on, out = False, []
    for r in ratio.values:
        if not np.isfinite(r):
            out.append(False)
            continue
        if r > 0:
            on = True
        elif r <= lo:
            on = False
        out.append(on)                                     # between: keep yesterday's state
    return pd.Series(out, index=ratio.index)


def weights(P, thr, max_rank, mkt):
    P.dec_spy_ok = mkt
    return F.plan_weights(P, thr, max_rank, decision=True)


def weights_below_beta(P, thr, max_rank, mkt, above_sma200, beta_cap):
    """Like weights(), but on nights SPY is below its 200-day average (traded only because of the band)
    a stock must also have 1-year beta <= beta_cap. The ranking is unchanged: a high-beta stock is
    skipped like any stock that fails a check, and the next rank (up to max_rank) fills its slot."""
    rk = P.ranks()
    up = P.dec_up
    strong = up > 0 if thr == 0 else up >= thr / 100
    below = P.market_frame(~above_sma200)
    beta_ok = (P.beta <= beta_cap) | ~below
    ok = P.dec_above & ~P.earnings & strong & P.market_frame(mkt) & (rk <= max_rank) & beta_ok
    order = rk.where(ok).rank(axis=1, method="first")
    return (order <= F.TOP).astype(float) / F.TOP


def latest_spy_status():
    """SPY vs its 200-day average on the latest available close (Yahoo), for 'would it trade now?'."""
    try:
        import yfinance as yf
        s = yf.download("SPY", period="2y", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
        sma = s.rolling(200).mean()
        r = s.iloc[-1] / sma.iloc[-1] - 1
        low = s.iloc[-20:] / sma.iloc[-20:] - 1
        return (f"SPY latest close {s.index[-1]:%Y-%m-%d}: {s.iloc[-1]:.2f} vs SMA200 {sma.iloc[-1]:.2f} -> "
                f"{100 * r:+.2f}% from the average (last 20 days: low {100 * low.min():+.2f}%, "
                f"high {100 * low.max():+.2f}%)")
    except Exception as e:                                 # no internet etc.
        return f"SPY latest status: not available ({e})"


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--bands", default="0,0.25,0.5,0.75,1,1.5,2,3", help="%% below SMA200 still allowed")
    ap.add_argument("--hyst", default="1,2", help="bands also tested with hysteresis")
    ap.add_argument("--below-beta", default="",
                    help="beta caps for below-SMA200 nights, applied to each hysteresis band (e.g. 1,1.5,2)")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20)
    a = ap.parse_args()
    bands = [float(x) for x in a.bands.split(",") if x.strip()]
    hyst = [float(x) for x in a.hyst.split(",") if x.strip()]
    caps = [float(x) for x in a.below_beta.split(",") if x.strip()]
    if 0.0 not in bands:
        bands = [0.0] + bands

    # ---- data: identical to the full test, from its caches ----
    first_day = pd.Timestamp(dt.date.today()) - pd.DateOffset(years=10) - pd.DateOffset(days=420)
    try:
        hist = F.load_membership(True)                     # cached membership file (no download)
    except SystemExit:
        hist = F.load_membership(False)
    snaps = F.snapshot_sets(hist, first_day)
    members = sorted(set().union(*[s for _, s in snaps]))
    wanted = sorted({c for s in members for c in F.ALIASES.get(s, []) + [s]} | {"SPY"})
    data = F.download_prices(wanted, first_day, refresh=False)
    import backtest_3ll_overnight as bt
    ev = bt.earnings_events([t for t in data if t != "SPY"], max_age_days=365)   # the full test's earnings cache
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
    full_test_spy_ok = P.dec_spy_ok.copy()
    ratio, rsrc = spy_ratio(P, dec)
    end = P.end
    win = slice(P.start, end)
    chk = band_filter(ratio, 0.0)
    mismatch = int((chk.loc[win] != full_test_spy_ok.loc[win].astype(bool)).sum())

    # ---- filters ----
    flt = {}
    for b in bands:
        flt["SMA200 (now)" if b == 0 else f"{b:g}% below ok"] = band_filter(ratio, b)
    for b in hyst:
        flt[f"{b:g}% below, hysteresis"] = band_filter(ratio, b, hysteresis=True)
    if not caps:
        flt["no market filter"] = band_filter(ratio, None)
    base_name = "SMA200 (now)"

    Wall = {(pn, fn): weights(P, thr, mr, f) for pn, (thr, mr) in PLANS.items() for fn, f in flt.items()}
    sma_on = flt[base_name]
    for b in hyst:
        hf = band_filter(ratio, b, hysteresis=True)
        for c in caps:
            fn = f"{b:g}% hyst, beta<={c:g} below"
            flt[fn] = hf
            for pn, (thr, mr) in PLANS.items():
                Wall[(pn, fn)] = weights_below_beta(P, thr, mr, hf, sma_on, c)
    P.dec_spy_ok = full_test_spy_ok

    print("Stop replay (Alpaca extended-hours bars; new nights are downloaded and cached) ...")
    ah, n_cells, raw = F.stop_returns(P, list(Wall.values()), a.stop_pct, a.slip, hdr)
    R = F.returns_matrix(P, a.stop_pct, ah)
    stopped = {k: v[0] for k, v in ah.items()}
    res = {k: F.run_ibkr(P, w, R, a.capital, raw, stopped) for k, w in Wall.items()}

    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    halves = [("1st half", P.start, P.dates[P.dates < mid][-1]), ("2nd half", mid, end)]
    nights = len(ratio.loc[win])
    lines = ["Overnight plans - relaxing the SPY 200-day filter by a band", "=" * 60, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | "
             f"IBKR Tiered fees, starting capital {a.capital:,.0f} | {a.stop_pct:g}% stop replayed on Alpaca "
             f"extended-hours bars for {len(ah):,} of {n_cells:,} trades",
             f"SPY check at 15:45 for {(rsrc.loc[win] == '15:45').sum():,} of {nights:,} nights (rest: close). "
             f"Band 0 vs the full test's SPY filter: {mismatch} nights differ (should be 0).",
             "Rule: trade if SPY > SMA200 x (1 - band). Hysteresis: off below SMA200 x (1 - band), back on only "
             "above SMA200.", ""]

    # ---- how often SPY sits in each zone ----
    rz = ratio.loc[win]
    zones = [(-np.inf, -0.03), (-0.03, -0.02), (-0.02, -0.01), (-0.01, -0.005), (-0.005, 0), (0, np.inf)]
    zr = [dict(zone=(f"{100 * lo:+.1f}% .. {100 * hi:+.1f}%" if np.isfinite(lo) and np.isfinite(hi)
                     else (f"below {100 * hi:+.1f}%" if np.isfinite(hi) else "above the average")),
               nights=int(((rz > lo) & (rz <= hi)).sum())) for lo, hi in zones]
    lines += ["WHERE SPY SAT vs ITS 200-DAY AVERAGE (nights)",
              pd.DataFrame(zr).set_index("zone").to_string(), ""]
    fb = []
    for fn, f in flt.items():
        s = f.loc[win]
        fb.append(dict(filter=fn, nights_on=int(s.sum()), extra_nights=int((s & ~flt[base_name].loc[win]).sum()),
                       switches_per_year=(s.astype(int).diff().abs() == 1).sum() / (len(s) / 252)))
    lines += ["FILTER BEHAVIOUR", pd.DataFrame(fb).set_index("filter").to_string(float_format=lambda v: f"{v:.1f}"),
              ""]

    cols = ["trades", "win_pct", "avg_bps", "cagr", "max_dd", "sharpe", "expo_pct", "vs_cur_bps_yr", "t_vs_cur"]
    extra_rows, all_trades = [], []
    for pn in PLANS:
        base = res[(pn, base_name)][0]
        rows = [E.summarize(fn, *res[(pn, fn)], base, P.start, end) for fn in flt]
        tb, _ = F.table(rows)
        tb = tb[cols].rename(columns={"vs_cur_bps_yr": "vs_now_bps_yr", "t_vs_cur": "t_vs_now"})
        for lab, s0, s1 in halves:
            tb[f"{lab} vs now"] = [E.summarize("", res[(pn, fn)][0].loc[:s1], res[(pn, fn)][1], res[(pn, fn)][2],
                                               base.loc[:s1], s0, s1)["vs_cur_bps_yr"] for fn in flt]
        yrs = {fn: E.yearly(res[(pn, fn)][0].loc[win]) - E.yearly(base.loc[win]) for fn in flt}
        tb["years_ahead"] = [f"{int((yrs[fn] > 0).sum())}/{int((yrs[fn] != 0).sum())}" for fn in flt]
        tb["ending_value"] = [a.capital * (1 + res[(pn, fn)][0].loc[win]).prod() for fn in flt]
        lines += [f"{pn} - FULL PERIOD",
                  tb.to_string(float_format=lambda v: f"{v:,.2f}"),
                  "  vs_now_bps_yr = extra return per year vs the SMA200 rule (100 = 1%/yr); t_vs_now = its t-stat;",
                  "  '... vs now' columns = the same per half (bps/yr); years_ahead = years better / years different.",
                  ""]
        yt = pd.DataFrame({fn: E.yearly(res[(pn, fn)][0].loc[win]) for fn in flt})
        lines += [f"{pn} - RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]

        # trades the band adds: nights the band allows but SMA200 does not
        bset = flt[base_name]
        for fn, f in flt.items():
            if fn == base_name:
                continue
            tr = res[(pn, fn)][1]
            d = tr.index.get_level_values(0)
            tr = tr[(d >= P.start) & (d <= end)]
            d = tr.index.get_level_values(0)
            x = tr[(~bset.reindex(d).values) & f.reindex(d).values]["net"]
            sd = x.std()
            extra_rows.append(dict(plan=pn, filter=fn, extra_trades=len(x),
                                   win_pct=100 * (x > 0).mean() if len(x) else np.nan,
                                   avg_bps=1e4 * x.mean() if len(x) else np.nan,
                                   median_bps=1e4 * x.median() if len(x) else np.nan,
                                   t_stat=x.mean() / (sd / math.sqrt(len(x))) if len(x) > 1 and sd > 0 else np.nan,
                                   worst_pct=100 * x.min() if len(x) else np.nan,
                                   stops=int(sum(stopped.get(k, False) for k in x.index))))
        for fn in flt:
            t = res[(pn, fn)][1].reset_index()
            t.columns = ["date", "ticker"] + list(t.columns[2:])
            t = t[t["date"] >= P.start]
            t.insert(0, "filter", fn)
            t.insert(0, "plan", pn)
            t["spy_vs_sma200_pct"] = 100 * ratio.reindex(pd.DatetimeIndex(t["date"])).values
            all_trades.append(t)

    ex = pd.DataFrame(extra_rows).set_index(["plan", "filter"])
    lines += ["EXTRA NIGHTS - only the trades a filter adds (nights SPY was below its 200-day average but the",
              "filter still traded). Net of IBKR fees, per trade.",
              ex.to_string(float_format=lambda v: f"{v:,.2f}"),
              "  For comparison: the full test's normal trades average about +22 bps net. Extra trades near zero or",
              "  negative mean the band adds exposure without adding return.", ""]

    # ---- by distance band (0.3% + refill): where exactly does the edge stop? ----
    def grp(t, key):
        g = t.groupby(key, observed=True)["net"]
        return pd.DataFrame({"trades": g.size(), "win_pct": 100 * g.apply(lambda s: (s > 0).mean()),
                             "avg_bps": 1e4 * g.mean(), "median_bps": 1e4 * g.median(),
                             "t_stat": g.apply(lambda s: s.mean() / (s.std() / math.sqrt(len(s)))
                                               if len(s) > 1 and s.std() > 0 else np.nan)})

    allt = pd.concat(all_trades)
    pn = "0.3% + refill 4-5"
    if "no market filter" in flt:
        t = allt[(allt["plan"] == pn) & (allt["filter"] == "no market filter")].copy()
        bins = [-100, -5, -3, -2, -1.5, -1, -0.5, 0, 1, 2, 3, 5, 100]
        t["spy_zone"] = pd.cut(t["spy_vs_sma200_pct"], bins)
        lines += [f"{pn}: EVERY TRADE WITH NO MARKET FILTER, GROUPED BY SPY's DISTANCE FROM ITS 200-DAY AVERAGE (%)",
                  grp(t, "spy_zone").to_string(float_format=lambda v: f"{v:,.2f}"),
                  "  (no filter changes which nights are traded, not which stocks - so this shows the per-trade edge",
                  "  in each zone directly)", ""]

    if caps:   # extra trades of the plain hysteresis bands, by the stock's beta
        bbins = [-10, 1.0, 1.25, 1.5, 2.0, 10]
        for b in hyst:
            fn = f"{b:g}% below, hysteresis"
            t = allt[(allt["filter"] == fn) & (allt["spy_vs_sma200_pct"] <= 0)].copy()
            t["beta"] = [P.beta.at[d, s] for d, s in zip(t["date"], t["ticker"])]
            t["beta_zone"] = pd.cut(t["beta"], bbins)
            lines += [f"EXTRA TRADES OF '{fn}' (SPY below its average), BY THE STOCK'S 1-YEAR BETA",
                      grp(t, ["plan", "beta_zone"]).to_string(float_format=lambda v: f"{v:,.2f}"), ""]

    lines += [latest_spy_status(), "",
              "Caution: one history, several bands - a small gain for one band (|t| < 2) is easily luck. Trust a band",
              "only if it helps both plans, both halves, and its extra trades are clearly positive on their own."]
    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(E.RESULTS, exist_ok=True)
    out = os.path.join(E.RESULTS, f"spy_band_test_{dt.date.today():%Y-%m-%d}" + ("_beta" if caps else "") + ".txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    pd.concat(all_trades).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
