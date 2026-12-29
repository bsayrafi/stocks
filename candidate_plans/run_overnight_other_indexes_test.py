#!/usr/bin/env python3
"""
candidate_plans/run_overnight_other_indexes_test.py - the overnight plan (0.3% + refill, 4-value SPY filter:
1% hysteresis, bounce 2% / 10 days / 1.5%, beta <= 2 when below) on other U.S. indexes instead of the S&P 500.

Universes (all point-in-time; everything else in the plan is unchanged, SPY stays the market filter)
  S&P 500                the plan as agreed (baseline)
  Nasdaq-100             Nasdaq-100 members only
  Nasdaq-100 ex TSLA     the same without Tesla
  Dow 30                 Dow Jones Industrial Average members only
  S&P 500 ex NDX+Dow     S&P 500 members that are in neither the Nasdaq-100 nor the Dow (no shared mega caps)
  S&P 500 less-traded    S&P 500 members ranked below 250 by average dollar volume of the previous 63 days
                         (a rough stand-in for mid caps; NOT the S&P MidCap 400)

Two versions of the decision checks:
  close    every universe judged on the final close - like for like, needs no Alpaca data
  15:45    Alpaca 15:45 prices where cached / downloadable, the close elsewhere (coverage is printed)
SPY's own filter always uses 15:45 prices. 8% stop: replayed on Alpaca extended-hours bars where available, else
the next open. With the Alpaca keys in .env the missing bars are downloaded and cached (first run: maybe an hour).

Usage (repo root)
  python candidate_plans/run_overnight_other_indexes_test.py
  python candidate_plans/run_overnight_other_indexes_test.py --cached-only      # no downloads
Report: candidate_plans/overnight_tweaks/results/other_indexes_test_<date>.txt (+ _trades.csv)
"""
import argparse
import copy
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
import run_overnight_ndx_universe_test as N  # noqa: E402
import run_overnight_spy_band_test as B  # noqa: E402
import run_overnight_spy_bounce_test as BT  # noqa: E402
import run_overnight_spy_reentry_test as RE  # noqa: E402

DOW_URL = "https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/dow30.csv"
DOW_CSV = os.path.join(ROOT, "cache", "universe", "dow30_history.csv")
BASE = "S&P 500"


def dow_history():
    if not os.path.exists(DOW_CSV):
        import urllib.request
        os.makedirs(os.path.dirname(DOW_CSV), exist_ok=True)
        urllib.request.urlretrieve(DOW_URL, DOW_CSV)
    h = pd.read_csv(DOW_CSV, parse_dates=["opt_in", "opt_out"])
    h["symbol"] = h["symbol"].str.strip().str.replace(".", "-", regex=False)
    return h


def interval_mask(P, h):
    """Membership mask from (symbol, opt_in, opt_out) rows; also the members with no price column."""
    M = pd.DataFrame(False, index=P.dates, columns=P.tickers)
    col, missing = set(P.tickers), {}
    for r in h.itertuples():
        out = r.opt_out if pd.notna(r.opt_out) else pd.Timestamp.max
        days = (P.dates >= r.opt_in) & (P.dates < out)
        live = days & (P.dates >= P.start) & (P.dates <= P.end)
        if not live.any():
            continue
        y = next((c for c in F.ALIASES.get(r.symbol, []) + [r.symbol] if c in col), None)
        if y is None:
            missing[r.symbol] = int(live.sum())
        else:
            M.loc[days, y] = True
    return M & P.close.notna(), missing


def with_members(P, mask):
    Q = copy.copy(P)                       # shares the price / decision frames, own membership and ranks
    Q.member = mask
    Q.__dict__.pop("_rk", None)
    return Q


def share_prices(P, cells, raw):
    """Unadjusted close per trade: Alpaca's where replayed, else Yahoo's close x the split factor of the
    nearest replayed night of that stock (1 if it has none). Only used for share counts, i.e. fees."""
    fac = {}
    for (d, t), px in raw.items():
        fac.setdefault(t, []).append((d, px / P.raw_close.at[d, t]))
    fac = {t: (pd.DatetimeIndex([d for d, _ in v]), np.array([x for _, x in v]))
           for t, v in ((t, sorted(v)) for t, v in fac.items())}
    out = dict(raw)
    for d, t in cells:
        if (d, t) not in out:
            f = 1.0
            if t in fac:
                f = fac[t][1][np.argmin(np.abs(fac[t][0] - d))]
            out[(d, t)] = float(P.raw_close.at[d, t]) * f
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--cached-only", action="store_true")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20)
    a = ap.parse_args()

    sp_snaps, data = N.load_base(a.cached_only)
    hn, hd = N.ndx_history(a.cached_only), dow_history()
    extra = pd.read_pickle(N.EXTRA_PRICES)["data"] if os.path.exists(N.EXTRA_PRICES) else {}
    data = {**data, **{t: df for t, df in extra.items() if t not in data}}
    import backtest_3ll_overnight as bt
    events = pd.read_pickle(bt.EARNINGS_CACHE)["events"]
    earn = {t: set(E._norm_ny(pd.DatetimeIndex(events[t]))) for t in data if len(events.get(t, []))}

    P = F.FullPanel(data, sp_snaps, earn, 10)
    P.raw_close = pd.DataFrame({t: data[t]["Close"] for t in P.tickers}).reindex(P.dates)
    sp = P.member.copy()
    nx, miss_n = interval_mask(P, hn)
    dj, miss_d = interval_mask(P, hd)
    adv = P.dollar_vol.rolling(63, min_periods=40).mean().shift(1).where(sp)
    nx_x = nx.copy()
    nx_x["TSLA"] = False
    U = {BASE: sp, "Nasdaq-100": nx, "Nasdaq-100 ex TSLA": nx_x, "Dow 30": dj,
         "S&P 500 ex NDX+Dow": sp & ~nx & ~dj,
         "S&P 500 less-traded": sp & (adv.rank(axis=1, ascending=False) > 250)}

    hdr = None
    if not a.cached_only:
        import ah_exit
        try:
            hdr = ah_exit.headers()
        except SystemExit as e:
            print(f"  {e} - using cached Alpaca data only")
    dec = {}
    for m in U.values():
        dec = F.alpaca_1545(with_members(P, m), 6, hdr)
    ratio, _ = B.spy_ratio(P, dec)
    p = RE.spy_decision_price(P, dec)
    c = P.spy.reindex(P.dates).astype(float)
    agreed = RE.state_series(ratio, 1.0, None)
    sma_on = (ratio > 0).fillna(False)
    bounce = ((agreed == 0) & (ratio > -0.015) & (ratio <= 0) & (p / c.shift(1).rolling(10).min() - 1 >= 0.02)).fillna(False)
    on, three = (agreed > 0) | bounce, pd.Series(3, index=P.dates)

    P45 = copy.copy(P)
    P45.apply_1545(dec)
    W, cover = {}, {}
    win = slice(P.start, P.end)
    for u, m in U.items():
        for lab, base in (("close", P), ("15:45", P45)):
            Q = with_members(base, m)
            W[(u, lab)] = BT.weights_top(Q, 0.3, 5, on, sma_on, 2.0, three)
            if lab == "15:45":
                top = (Q.ranks() <= 5).loc[win] & P.market_frame(on).loc[win]
                cover[u] = 100 * (top & (Q.dec_source.loc[win] == "15:45")).values.sum() / top.values.sum()
    ah, n_cells, raw = F.stop_returns(P, list(W.values()), a.stop_pct, a.slip, hdr)
    R = F.returns_matrix(P, a.stop_pct, ah)
    stopped = {k: v[0] for k, v in ah.items()}
    cells = set()
    for w in W.values():
        s = w.loc[win].stack()
        cells |= set(s[s > 0].index)
    px = share_prices(P, cells, raw)
    res = {k: F.run_ibkr(P, w, R, a.capital, px, stopped) for k, w in W.items()}

    mid = P.dates[P.dates >= P.start + (P.end - P.start) / 2][0]
    halves = [(P.start, P.dates[P.dates < mid][-1]), (mid, P.end)]
    L = ["Overnight plan (0.3% + refill + SPY filter) on other U.S. indexes", "=" * 66, "",
         f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {P.end:%Y-%m-%d} | IBKR fees, capital "
         f"{a.capital:,.0f} | stop replayed for {len(ah):,} of {n_cells:,} trades (rest: next open)",
         f"Nasdaq-100 members without prices (nights): {miss_n}", f"Dow members without prices (nights): {miss_d}",
         "Average members with prices: " + ", ".join(f"{u} {m.loc[win].sum(axis=1).mean():.0f}" for u, m in U.items()),
         "Rank 1-5 slots with a 15:45 price: " + ", ".join(f"{u} {v:.0f}%" for u, v in cover.items()), ""]
    for lab in ("close", "15:45"):
        rows, base = [], res[(BASE, lab)][0]
        for u in U:
            d, tr, ex = res[(u, lab)]
            r = E.summarize(u, d, tr, ex, base, P.start, P.end)
            h = [E.curve(d.loc[s0:s1])["cagr"] for s0, s1 in halves]
            x = d.loc[win]
            slip5 = E.curve(F.run(P, W[(u, lab)], R, 5.8)[0].loc[win])["cagr"]
            spd = base.loc[win]
            rows.append(dict(universe=u, trades=r["trades"], win_pct=r["win_pct"], avg_bps=r["avg_bps"],
                             t_nightly=x.mean() / x.std() * np.sqrt(len(x)), cagr=r["cagr"], max_dd=r["max_dd"],
                             sharpe=r["sharpe"], expo_pct=r["expo_pct"], cagr_half1=h[0], cagr_half2=h[1],
                             cagr_plus5bps=slip5, vs_sp_bps_yr=r["vs_cur_bps_yr"], t_vs_sp=r["t_vs_cur"],
                             corr_sp=x.corr(spd), years_up=f"{int((E.yearly(x) > 0).sum())}/{len(E.yearly(x))}"))
        L += [f"CHECKS AT THE {'CLOSE (like for like)' if lab == 'close' else '15:45 PRICE where available, else the close'}",
              pd.DataFrame(rows).set_index("universe").to_string(float_format=lambda v: f"{v:,.2f}"), ""]
        yt = pd.DataFrame({u: E.yearly(res[(u, lab)][0].loc[win]) for u in U})
        yt["SPY hold"] = E.yearly(P.spy.pct_change().fillna(0).loc[win])
        L += [f"RETURN BY YEAR (%) - {lab}", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]
    sh = set(res[(BASE, "close")][1].loc[P.start:].index)
    for u in U:
        t = res[(u, "close")][1]
        g = t.groupby(level=1)["net"].agg(["size", "mean", "sum"]).sort_values("size", ascending=False).head(10)
        ov = 100 * np.mean([k in sh for k in t.index])
        L += [f"{u}: {ov:.0f}% of trades are also S&P 500 plan trades | top names (trades, avg bps): "
              + ", ".join(f"{n} {int(r['size'])} ({1e4 * r['mean']:+.0f})" for n, r in g.iterrows())]
    # value-2 / value-3 nights, and nights the plan sits out
    L += ["", "TRADES BY SPY FILTER VALUE (close checks, avg net bps)"]
    val = pd.Series(np.where(bounce, 3, agreed), index=P.dates)
    rows = []
    for u in U:
        t = res[(u, "close")][1]["net"]
        v = val.reindex(t.index.get_level_values(0)).values
        rows.append({"universe": u, **{f"{k}{i}": x for i in (1, 2, 3) for k, x in
                                       (("n", int((v == i).sum())), ("bps", 1e4 * t[v == i].mean()))}})
    L += [pd.DataFrame(rows).set_index("universe").to_string(float_format=lambda v: f"{v:,.1f}"), "",
          "cagr_plus5bps = CAGR at a flat 5.8 bps per round trip (fees + 5 bps slippage). t_nightly = t-stat of the",
          "average nightly return. corr_sp = correlation of nightly returns with the S&P 500 version."]
    text = "\n".join(L)
    print("\n" + text)
    out = os.path.join(E.RESULTS, f"other_indexes_test_{dt.date.today():%Y-%m-%d}" + ("" if hdr else "_cached") + ".txt")
    os.makedirs(E.RESULTS, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    allt = []
    for (u, lab), (_, tr, _) in res.items():
        t = tr.reset_index()
        t.insert(0, "checks", lab)
        t.insert(0, "universe", u)
        allt.append(t)
    pd.concat(allt).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
