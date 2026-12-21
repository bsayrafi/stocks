#!/usr/bin/env python3
"""
candidate_plans/run_overnight_spy_reentry_test.py - let the 3-value SPY filter go from 0 straight to 2
when SPY's momentum turns up.

The agreed 3-value filter (claude/overnight-plan-0.3-refill-spy-hysteresis.md):
    0 = off | 1 = on, SPY above its 200-day average | 2 = on, SPY 0-1% below its average (beta <= 2)
    SPY 1% or more below -> 0;  above -> 1;  0-1% below -> 2 if last night was 1 or 2, else stays 0.
    So 0 can only go to 1.

This tests a re-entry: from 0, go to 2 (trade with beta <= 2) when SPY is back within 1% below its average
AND a momentum condition holds tonight. Once in 2 the normal rules apply (above -> 1, 1%+ below -> 0,
in the band -> stays 2), whether or not the condition still holds.

Momentum (SPY, today's price = the 15:45 Alpaca price, like the SMA200 check; earlier days = closes)
  velocity     = % change of SPY's 20-day EMA over the last 10 trading days
  acceleration = velocity tonight - velocity 10 trading days ago
  SMA50        = SPY above its 50-day average (today's price included)

Entry conditions tested (0 -> 2 allowed when ...)
  never (agreed plan) | velocity > 0 | acceleration > 0 | velocity > 0 & acceleration > 0 |
  SPY > SMA50 | velocity > 0 & SPY > SMA50 | always (= plain 1% band with beta <= 2 below)

Same data and machinery as run_overnight_spy_band_test.py / the 13 Dec full test (caches). Nights that only
these rules trade get their extended-hours stop bars from Alpaca on the first run (keys in .env), else the
daily-bar stop.

Usage (repo root)
  python candidate_plans/run_overnight_spy_reentry_test.py
  python candidate_plans/run_overnight_spy_reentry_test.py --band 1 --beta 2 --capital 180000
Report: candidate_plans/overnight_tweaks/results/spy_reentry_test_<date>.txt (+ _trades.csv)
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

PLANS = {"CURRENT (top 3 green)": (0.0, 3), "0.3% + refill 4-5": (0.3, 5)}
BASE = "never (agreed plan)"


def spy_decision_price(P, dec):
    """SPY price at decision time on the adjusted scale: 15:45 where cached, else the close."""
    p = P.spy.reindex(P.dates).astype(float).copy()
    for d, row in dec.items():
        if d not in p.index:
            continue
        sp = row.get("SPY")
        if sp and sp[0] and sp[0] > 0:
            o = P.spy_open_adj.loc[d]
            if np.isfinite(o):
                p.loc[d] = sp[1] * o / sp[0]
    return p


def momentum(P, p_dec):
    """velocity / acceleration / SMA50 at decision time (today's 15:45 price, earlier closes)."""
    c = P.spy.reindex(P.dates).astype(float)
    alpha = 2 / (20 + 1)
    ema_c = c.ewm(span=20, adjust=False).mean()                    # close-based EMA (known for past days)
    ema_d = alpha * p_dec + (1 - alpha) * ema_c.shift(1)           # tonight's EMA with the 15:45 price
    vel_c = ema_c.pct_change(10)
    vel_d = ema_d / ema_c.shift(10) - 1
    acc_d = vel_d - vel_c.shift(10)
    sma50 = (c.rolling(49).sum().shift(1) + p_dec) / 50
    return dict(vel=vel_d, acc=acc_d, above50=p_dec > sma50)


def state_series(ratio, band_pct, entry_ok):
    """0/1/2 per night. entry_ok: bool Series (0 -> 2 allowed tonight), or None = never."""
    lo = -band_pct / 100
    s, out = 0, []
    ok = entry_ok.reindex(ratio.index).fillna(False).values if entry_ok is not None else None
    for i, r in enumerate(ratio.values):
        if not np.isfinite(r):
            s = 0
        elif r > 0:
            s = 1
        elif r <= lo:
            s = 0
        elif s > 0:
            s = 2
        elif ok is not None and ok[i]:
            s = 2
        else:
            s = 0
        out.append(s)
    return pd.Series(out, index=ratio.index)


def grp(x):
    sd = x.std()
    return dict(trades=len(x), win_pct=100 * (x > 0).mean() if len(x) else np.nan,
                avg_bps=1e4 * x.mean() if len(x) else np.nan, median_bps=1e4 * x.median() if len(x) else np.nan,
                t_stat=x.mean() / (sd / math.sqrt(len(x))) if len(x) > 1 and sd > 0 else np.nan,
                worst_pct=100 * x.min() if len(x) else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--band", type=float, default=1.0, help="%% below SMA200 for value 2 (default 1)")
    ap.add_argument("--beta", type=float, default=2.0, help="beta cap on value-2 nights (default 2)")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20)
    a = ap.parse_args()

    # ---- data: identical to the full test / band test, from the caches ----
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
    m = momentum(P, spy_decision_price(P, dec))
    end, win = P.end, slice(P.start, P.end)

    conds = {BASE: None,
             "velocity > 0": m["vel"] > 0,
             "acceleration > 0": m["acc"] > 0,
             "velocity > 0 & accel > 0": (m["vel"] > 0) & (m["acc"] > 0),
             "SPY > SMA50": m["above50"],
             "velocity > 0 & SPY > SMA50": (m["vel"] > 0) & m["above50"],
             "always (plain band)": pd.Series(True, index=P.dates)}
    states = {n: state_series(ratio, a.band, c) for n, c in conds.items()}
    sma_only = (ratio > 0).fillna(False)                               # old rule
    states_all = {"SMA200 only (old rule)": sma_only.astype(int), **states}

    W = {}
    for pn, (thr, mr) in PLANS.items():
        for n, s in states_all.items():
            W[(pn, n)] = B.weights_below_beta(P, thr, mr, s > 0, sma_only, a.beta)
    print("Stop replay (Alpaca extended-hours bars; new nights downloaded and cached) ...")
    ah, n_cells, raw = F.stop_returns(P, list(W.values()), a.stop_pct, a.slip, hdr)
    R = F.returns_matrix(P, a.stop_pct, ah)
    stopped = {k: v[0] for k, v in ah.items()}
    res = {k: F.run_ibkr(P, w, R, a.capital, raw, stopped) for k, w in W.items()}

    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    halves = [(P.start, P.dates[P.dates < mid][-1]), (mid, end)]
    cur = res[("CURRENT (top 3 green)", "SMA200 only (old rule)")][0]
    lines = ["Overnight plans - SPY filter re-entry from 0 straight to 2 (momentum conditions)", "=" * 80, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | band {a.band:g}% | "
             f"beta <= {a.beta:g} on value-2 nights | IBKR fees, capital {a.capital:,.0f} | stop replayed for "
             f"{len(ah):,} of {n_cells:,} trades", ""]

    # filter behaviour
    fb = []
    base_on = states[BASE].loc[win] > 0
    for n, s in states_all.items():
        s = s.loc[win]
        on = s > 0
        reentry = int(((s == 2) & (s.shift(1) == 0)).sum())
        fb.append(dict(filter=n, nights_on=int(on.sum()), value2_nights=int((s == 2).sum()),
                       reentries_0_to_2=reentry, nights_vs_agreed=int(on.sum() - base_on.sum()),
                       switches_per_year=(on.astype(int).diff().abs() == 1).sum() / (len(s) / 252)))
    lines += ["FILTER BEHAVIOUR", pd.DataFrame(fb).set_index("filter").to_string(float_format=lambda v: f"{v:.1f}"), ""]

    cols = ["trades", "win_pct", "avg_bps", "cagr", "max_dd", "sharpe", "expo_pct"]
    extra = []
    for pn in PLANS:
        base = res[(pn, BASE)][0]
        rows = []
        for n in states_all:
            d, tr, ex = res[(pn, n)]
            r = E.summarize(n, d, tr, ex, base, P.start, end)
            rc = E.summarize(n, d, tr, ex, cur, P.start, end)
            hv = [E.summarize("", d.loc[:s1], tr, ex, base.loc[:s1], s0, s1)["vs_cur_bps_yr"] for s0, s1 in halves]
            yrs = E.yearly(d.loc[win]) - E.yearly(base.loc[win])
            rows.append({**{k: r[k] for k in ["plan"] + cols},
                         "vs_agreed_bps_yr": r["vs_cur_bps_yr"], "t_vs_agreed": r["t_vs_cur"],
                         "1st_half": hv[0], "2nd_half": hv[1],
                         "years_ahead": f"{int((yrs > 0).sum())}/{int((yrs.abs() > 1e-9).sum())}",
                         "vs_CURRENT_bps_yr": rc["vs_cur_bps_yr"],
                         "ending_value": a.capital * (1 + d.loc[win]).prod()})
            # trades on nights this rule trades but the agreed plan does not
            if n != BASE:
                td = tr.index.get_level_values(0)
                tt = tr[(td >= P.start) & (td <= end)]
                td = tt.index.get_level_values(0)
                s_n, s_b = states_all[n].reindex(td).values, states[BASE].reindex(td).values
                x = tt[(s_n > 0) & (s_b == 0)]["net"]
                y = tt[(s_n == 0) & (s_b > 0)]["net"]
                extra.append(dict(plan=pn, filter=n, **{f"added_{k}": v for k, v in grp(x).items()
                                                        if k in ("trades", "win_pct", "avg_bps", "t_stat", "worst_pct")},
                                  dropped_trades=len(y), dropped_avg_bps=1e4 * y.mean() if len(y) else np.nan))
        tb = pd.DataFrame(rows).set_index("plan")
        lines += [f"{pn} - FULL PERIOD (vs the agreed 3-value plan; last column vs the CURRENT plan with SMA200)",
                  tb.to_string(float_format=lambda v: f"{v:,.2f}"), ""]
        yt = pd.DataFrame({n: E.yearly(res[(pn, n)][0].loc[win]) for n in states_all})
        lines += [f"{pn} - RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]

    lines += ["TRADES ADDED / DROPPED vs the agreed 3-value plan (net of fees, per trade)",
              pd.DataFrame(extra).set_index(["plan", "filter"]).to_string(float_format=lambda v: f"{v:,.2f}"),
              "  added = nights this rule trades and the agreed plan does not (the 0 -> 2 re-entries and the band",
              "  nights that follow). dropped = the reverse (should be 0: the rules only add nights). Normal trades",
              "  average about +22 bps.", ""]

    # list the re-entry episodes for the 0.3% + refill plan
    pn = "0.3% + refill 4-5"
    ep = []
    for n in conds:
        if n == BASE:
            continue
        s = states[n].loc[win]
        starts = s.index[(s == 2) & (s.shift(1) == 0)]
        tr = res[(pn, n)][1]
        for d0 in starts:
            after = s.loc[d0:]
            stop_i = after[after != 2]
            d1 = stop_i.index[0] if len(stop_i) else end
            nxt = int(stop_i.iloc[0]) if len(stop_i) else -1
            seg = tr[(tr.index.get_level_values(0) >= d0) & (tr.index.get_level_values(0) < d1)]
            ep.append(dict(filter=n, start=f"{d0:%Y-%m-%d}", nights_in_2=int((after.loc[:d1] == 2).sum()) - (0 if not len(stop_i) else 0),
                           ended_in={1: "1 (above)", 0: "0 (off)"}.get(nxt, "-"), trades=len(seg),
                           sum_net_pct=100 * seg["net"].sum() if len(seg) else 0.0))
    if ep:
        lines += [f"{pn}: RE-ENTRY EPISODES (0 -> 2) - start night, nights spent in 2, how it ended, trades, summed net %",
                  pd.DataFrame(ep).to_string(index=False, float_format=lambda v: f"{v:+.2f}"), ""]

    lines += ["Caution: these conditions are tried on top of a rule that was itself chosen on this history. A re-entry",
              "rule adds only a handful of nights; trust it only if it helps both plans and both halves, and its added",
              "trades are clearly positive on their own."]
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(E.RESULTS, exist_ok=True)
    out = os.path.join(E.RESULTS, f"spy_reentry_test_{dt.date.today():%Y-%m-%d}.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    allt = []
    for (pn, n), (d, tr, ex) in res.items():
        t = tr.reset_index()
        t.columns = ["date", "ticker"] + list(t.columns[2:])
        t = t[t["date"] >= P.start]
        t.insert(0, "filter", n)
        t.insert(0, "plan", pn)
        t["spy_state"] = states_all[n].reindex(pd.DatetimeIndex(t["date"])).values
        t["spy_vs_sma200_pct"] = 100 * ratio.reindex(pd.DatetimeIndex(t["date"])).values
        allt.append(t)
    pd.concat(allt).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
