#!/usr/bin/env python3
"""
candidate_plans/run_overnight_young_sma_test.py - young stocks and the "above its own 200-day average" check.

Today a stock with fewer than 200 trading days (a recent IPO or spin-off) has no 200-day average and always fails
the check. Tested here: under 200 days, compare with the average of ALL closes so far instead (needs at least
--min-days, default 60, the same minimum the daily beta needs; from 200 days on, the normal 200-day average).

Plans: 0.3% + refill (SPY > SMA200) and 0.3% + refill + the 4-value SPY filter, each on the S&P 500 and on the
S&P 500 + Nasdaq-100 (point-in-time; see run_overnight_ndx_universe_test.py), strict vs "average so far".
Young-stock checks use the close (no 15:45 price for this one check) - a small simplification.

Usage (repo root)
  python candidate_plans/run_overnight_young_sma_test.py
  python candidate_plans/run_overnight_young_sma_test.py --cached-only --min-days 60
Report: candidate_plans/overnight_tweaks/results/young_sma_test_<date>.txt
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
import run_overnight_spy_bounce_test as BT  # noqa: E402
import run_overnight_ndx_universe_test as NX  # noqa: E402

PLANS = {"0.3% + refill": "sma", "0.3% + refill + SPY filter": "filter"}


def young_above(P, min_days):
    """dec_above with 'average of all closes so far' for stocks with min_days..199 days of history."""
    n = P.close.notna().cumsum()
    young = P.close.rolling(200).mean().isna() & (n >= min_days)
    exp_mean = P.close.expanding(min_periods=min_days).mean()
    return P.dec_above.where(~young, P.close > exp_mean), young


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--min-days", type=int, default=60)
    ap.add_argument("--cached-only", action="store_true")
    a = ap.parse_args()

    sp_snaps, data = NX.load_base(a.cached_only)
    h = NX.ndx_history(a.cached_only)
    nx_snaps = NX.combined_snapshots(sp_snaps, h, sp_snaps[0][0])
    alias_of = {x: k for k, v in F.ALIASES.items() for x in v}
    spy_idx = data["SPY"].index
    ndx_all = set(h[(h["opt_out"].isna()) | (h["opt_out"] > spy_idx[0])]["symbol"])
    need = sorted(t for t in ndx_all if t not in data and alias_of.get(t, t) not in data)
    extra = NX.extra_prices(need, spy_idx[0], spy_idx[-1], a.cached_only)
    data_nx = {**data, **{t: df for t, df in extra.items() if t not in data}}
    import backtest_3ll_overnight as bt
    tick = [t for t in data_nx if t != "SPY"]
    if a.cached_only:
        c = pd.read_pickle(bt.EARNINGS_CACHE)["events"] if os.path.exists(bt.EARNINGS_CACHE) else {}
        ev = {t: c.get(t, []) for t in tick}
    else:
        ev = bt.earnings_events(tick, max_age_days=3650)
    earn = {t: set(E._norm_ny(pd.DatetimeIndex(v))) for t, v in ev.items() if len(v)}
    import ah_exit
    hdr = None
    if not a.cached_only:
        try:
            hdr = ah_exit.headers()
        except SystemExit as e:
            print(f"  {e} - cached Alpaca data only")

    res, young_tr = {}, {}
    for uni, (d_, s_) in {"S&P 500": (data, sp_snaps), "S&P 500 + Nasdaq-100": (data_nx, nx_snaps)}.items():
        P = F.FullPanel(d_, s_, earn, 10)
        dec = F.alpaca_1545(P, 6, hdr)
        P.apply_1545(dec)
        strict_above = P.dec_above.copy()
        yab, young = young_above(P, a.min_days)
        ratio, _ = B.spy_ratio(P, dec)
        agreed = RE.state_series(ratio, 1.0, None)
        sma_on = (ratio > 0).fillna(False)
        p = RE.spy_decision_price(P, dec)
        c = P.spy.reindex(P.dates).astype(float)
        bn = ((agreed == 0) & (ratio > -0.015) & (ratio <= 0) & (p / c.shift(1).rolling(10).min() - 1 >= 0.02)).fillna(False)
        three = pd.Series(3, index=P.dates)
        W = {}
        for rule, above in (("strict 200-day", strict_above), (f"average so far ({a.min_days}+ days)", yab)):
            P.dec_above = above
            for pn, kind in PLANS.items():
                on = sma_on if kind == "sma" else (agreed > 0) | bn
                W[(pn, uni, rule)] = BT.weights_top(P, 0.3, 5, on, sma_on, 3.0 if kind == "sma" else 2.0, three)
        print(f"Stop replay ({uni}) ...")
        ah, n_cells, raw = F.stop_returns(P, list(W.values()), 8.0, 0.2, hdr)
        R = F.returns_matrix(P, 8.0, ah)
        stopped = {k: v[0] for k, v in ah.items()}
        for k, w in W.items():
            res[k] = F.run_ibkr(P, w, R, a.capital, raw, stopped) + (P,)
            if "average" in k[2]:
                tr = res[k][1]
                td = tr.index.get_level_values(0)
                tr = tr[(td >= P.start) & (td <= P.end)]
                isy = np.array([bool(young.at[d, t]) for d, t in tr.index])
                young_tr[k] = tr[isy]

    P = res[next(iter(res))][3]
    end, win = P.end, slice(P.start, P.end)
    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    lines = ["Overnight plans - young stocks: 'average so far' instead of failing the 200-day check", "=" * 72, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | min days "
             f"{a.min_days} | IBKR fees, capital {a.capital:,.0f}" + (" | CACHED DATA ONLY" if a.cached_only else ""), ""]
    rows = []
    for (pn, uni, rule), (d, tr, ex, _) in res.items():
        base = res[(pn, uni, "strict 200-day")][0]
        r = E.summarize(f"{pn} | {uni} | {rule}", d, tr, ex, base, P.start, end)
        row = {k: r[k] for k in ["plan", "trades", "win_pct", "avg_bps", "cagr", "max_dd", "sharpe"]}
        if "average" in rule:
            y = young_tr[(pn, uni, rule)]["net"]
            row.update(vs_strict_bps_yr=r["vs_cur_bps_yr"], t=r["t_vs_cur"], young_trades=len(y),
                       young_avg_bps=1e4 * y.mean() if len(y) else np.nan,
                       young_worst=100 * y.min() if len(y) else np.nan)
        rows.append(row)
    lines += [pd.DataFrame(rows).set_index("plan").to_string(float_format=lambda v: f"{v:,.2f}"), ""]
    for k, y in young_tr.items():
        if len(y):
            g = y["net"].groupby(y.index.get_level_values(1)).agg(["size", "mean"])
            lines += [f"Young-stock trades - {k[0]} | {k[1]}: " +
                      ", ".join(f"{t} {int(n)} ({1e4 * m:+.0f} bps)" for t, (n, m) in g.sort_values("size", ascending=False).iterrows()),
                      "  " + ", ".join(f"{d:%Y-%m-%d} {t} {100 * v:+.1f}%" for (d, t), v in y["net"].items())[:900], ""]
    text = "\n".join(lines)
    print("\n" + text)
    out = os.path.join(E.RESULTS, f"young_sma_test_{dt.date.today():%Y-%m-%d}" + ("_cached" if a.cached_only else "") + ".txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nSaved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
