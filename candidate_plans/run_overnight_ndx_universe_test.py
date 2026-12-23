#!/usr/bin/env python3
"""
candidate_plans/run_overnight_ndx_universe_test.py - add Nasdaq-100 members that are not in the S&P 500 to the
overnight plans' universe, and compare with the S&P 500 only.

Universe per night: S&P 500 members on that date (fja05680/sp500, as in the full test) PLUS Nasdaq-100 members on
that date (point-in-time history from github.com/unliftedq/index-constitution, history/nasdaq100.csv). Everything
else is unchanged: leave out beta > 3, rank by dollar volume, the same checks, picks, stops and IBKR fees.

Plans compared, each S&P 500 only vs S&P 500 + Nasdaq-100:
  CURRENT        top 3 green, SPY above SMA200
  0.3% + refill  ranks 1-5, 0.3% above the open, SPY above SMA200
  SPY filter     0.3% + refill with the 4-value SPY filter (1% hysteresis, bounce 2% / 10 days / 1.5%, beta <= 2
                 on value-2/3 nights) - the plan in overnight_gap/PLAN_overnight_spyfilter.md

Data (all cached after the first run):
  - Nasdaq-100 history  -> cache/universe/nasdaq100_history.csv (downloaded from GitHub if missing)
  - daily prices of Nasdaq-100 names never in the S&P 500 -> cache/overnight_full_test/prices_ndx_extra.pkl
    (Yahoo, same date range as the full test's prices.pkl, which is not touched)
  - earnings dates for those names -> overnight_gap/earnings_cache.pkl (Yahoo, only the missing ones)
  - 15:45 Alpaca prices and extended-hours stop bars for nights they reach the top ranks (Alpaca keys in .env)
  First run: roughly 10-20 minutes of downloads. Without network / keys it still runs on what is cached (names that
  were in the S&P 500 at some point, e.g. TSLA before Dec 2020, are already cached) and says what is missing.

Usage (repo root, a terminal with internet)
  python candidate_plans/run_overnight_ndx_universe_test.py
  python candidate_plans/run_overnight_ndx_universe_test.py --cached-only      # no downloads
Report: candidate_plans/overnight_tweaks/results/ndx_universe_test_<date>.txt (+ _trades.csv)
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

NDX_URL = "https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/nasdaq100.csv"
NDX_CSV = os.path.join(ROOT, "cache", "universe", "nasdaq100_history.csv")
EXTRA_PRICES = os.path.join(F.CACHE_DIR, "prices_ndx_extra.pkl")
PLANS = {"CURRENT (top 3 green)": (0.0, 3, "sma"), "0.3% + refill": (0.3, 5, "sma"),
         "0.3% + refill + SPY filter": (0.3, 5, "filter")}


def ndx_history(cached_only):
    if not os.path.exists(NDX_CSV):
        if cached_only:
            raise SystemExit(f"{NDX_CSV} missing - run once without --cached-only")
        import urllib.request
        os.makedirs(os.path.dirname(NDX_CSV), exist_ok=True)
        print(f"Downloading Nasdaq-100 history from GitHub ...")
        urllib.request.urlretrieve(NDX_URL, NDX_CSV)
    h = pd.read_csv(NDX_CSV, parse_dates=["opt_in", "opt_out"])
    h["symbol"] = h["symbol"].str.strip().str.replace(".", "-", regex=False)
    return h


def ndx_members(h, d):
    m = h[(h["opt_in"] <= d) & (h["opt_out"].isna() | (h["opt_out"] > d))]
    return set(m["symbol"])


def combined_snapshots(sp_snaps, h, start):
    """[(date, S&P members | Nasdaq-100 members)] at every change date of either index."""
    dates = sorted({d for d, _ in sp_snaps} | {d for d in h["opt_in"] if d > start} |
                   {d for d in h["opt_out"].dropna() if d > start} | {sp_snaps[0][0]})
    sp_dates = [d for d, _ in sp_snaps]
    out, k = [], 0
    for d in dates:
        while k + 1 < len(sp_dates) and sp_dates[k + 1] <= d:
            k += 1
        out.append((d, set(sp_snaps[k][1]) | ndx_members(h, d)))
    return out


def extra_prices(tickers, start, end, cached_only):
    """Daily bars for tickers not in the full test's price cache (Yahoo, own cache file)."""
    cache = pd.read_pickle(EXTRA_PRICES) if os.path.exists(EXTRA_PRICES) else {"data": {}, "tried": []}
    todo = [t for t in tickers if t not in cache["data"] and t not in cache["tried"]]
    if todo and not cached_only:
        try:
            import yfinance as yf
            print(f"Downloading daily prices for {len(todo)} Nasdaq-100 names from Yahoo ...")
            raw = yf.download(todo, start=start.strftime("%Y-%m-%d"),
                              end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), auto_adjust=False,
                              group_by="ticker", threads=True, progress=False)
            got = 0
            for t in todo:
                try:
                    df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    df = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].dropna(subset=["Close", "Open"])
                    df = df[df["Volume"] > 0]
                    if len(df) >= 60:
                        df.index = pd.to_datetime(df.index).tz_localize(None)
                        cache["data"][t] = df
                        got += 1
                except KeyError:
                    pass
            if got == 0:
                print("  Yahoo returned nothing (no internet?) - nothing cached, try again later")
            else:
                cache["tried"] = sorted(set(cache["tried"]) | set(todo))   # no prices = delisted, don't retry
                pd.to_pickle(cache, EXTRA_PRICES)
                print(f"  got {got} of {len(todo)} (the rest have no Yahoo history, mostly delisted)")
        except Exception as e:
            print(f"  price download failed ({type(e).__name__}: {e}) - using what is cached")
    return cache["data"]


def load_base(cached_only):
    first_day = pd.Timestamp(dt.date.today()) - pd.DateOffset(years=10) - pd.DateOffset(days=420)
    try:
        hist = F.load_membership(True)
    except SystemExit:
        hist = F.load_membership(False)
    snaps = F.snapshot_sets(hist, first_day)
    members = sorted(set().union(*[s for _, s in snaps]))
    wanted = sorted({c for s in members for c in F.ALIASES.get(s, []) + [s]} | {"SPY"})
    data = F.download_prices(wanted, first_day, refresh=False)
    return snaps, data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--cached-only", action="store_true", help="no downloads: use only cached data")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20)
    a = ap.parse_args()

    sp_snaps, data = load_base(a.cached_only)
    spy_idx = data["SPY"].index
    h = ndx_history(a.cached_only)
    start0 = sp_snaps[0][0]
    nx_snaps = combined_snapshots(sp_snaps, h, start0)

    # Nasdaq-100 names that were not S&P members at some point in the window
    win_dates = spy_idx[spy_idx >= spy_idx[-1] - pd.DateOffset(years=11)]
    alias_of = {a2: k for k, v in F.ALIASES.items() for a2 in v}
    ndx_all = set(h[(h["opt_out"].isna()) | (h["opt_out"] > win_dates[0])]["symbol"])
    in_data = {t for t in ndx_all if t in data or alias_of.get(t, t) in data}
    need = sorted(ndx_all - in_data)
    extra = extra_prices(need, data["SPY"].index[0], spy_idx[-1], a.cached_only)
    data_nx = {**data, **{t: df for t, df in extra.items() if t not in data}}
    missing = sorted(set(need) - set(extra))

    import backtest_3ll_overnight as bt
    tick_nx = [t for t in data_nx if t != "SPY"]
    if a.cached_only:
        c = pd.read_pickle(bt.EARNINGS_CACHE)["events"] if os.path.exists(bt.EARNINGS_CACHE) else {}
        ev = {t: c.get(t, []) for t in tick_nx}
    else:
        ev = bt.earnings_events(tick_nx, max_age_days=3650)       # only names not cached yet are fetched
    earn = {t: set(E._norm_ny(pd.DatetimeIndex(v))) for t, v in ev.items() if len(v)}
    no_earn = sorted(t for t in extra if not ev.get(t))

    print("Building panels (S&P 500 only, and S&P 500 + Nasdaq-100) ...")
    P0 = F.FullPanel(data, sp_snaps, earn, 10)
    P1 = F.FullPanel(data_nx, nx_snaps, earn, 10)
    import ah_exit
    hdr = None
    if not a.cached_only:
        try:
            hdr = ah_exit.headers()
        except SystemExit as e:
            print(f"  {e} - using cached Alpaca data only")
    for P in (P0, P1):
        P.dec = F.alpaca_1545(P, 6, hdr)
        P.apply_1545(P.dec)
    # S&P membership on the combined panel's grid -> which picks are Nasdaq-100-only names
    sp_mem = P0.member.reindex(index=P1.dates, columns=P1.tickers, fill_value=False)
    ndx_only = P1.member & ~sp_mem

    res, trades_all, nights = {}, [], {}
    for lab, P in (("S&P 500", P0), ("S&P 500 + Nasdaq-100", P1)):
        ratio, _ = B.spy_ratio(P, P.dec)
        agreed = RE.state_series(ratio, 1.0, None)
        sma_on = (ratio > 0).fillna(False)
        p = RE.spy_decision_price(P, P.dec)
        c = P.spy.reindex(P.dates).astype(float)
        bnight = ((agreed == 0) & (ratio > -0.015) & (ratio <= 0) & (p / c.shift(1).rolling(10).min() - 1 >= 0.02)).fillna(False)
        three = pd.Series(3, index=P.dates)
        W = {}
        for pn, (thr, mr, kind) in PLANS.items():
            if kind == "sma":
                W[pn] = BT.weights_top(P, thr, mr, sma_on, sma_on, 3.0, three)
            else:
                W[pn] = BT.weights_top(P, thr, mr, (agreed > 0) | bnight, sma_on, 2.0, three)
        print(f"Stop replay for {lab} ...")
        ah, n_cells, raw = F.stop_returns(P, list(W.values()), a.stop_pct, a.slip, hdr)
        R = F.returns_matrix(P, a.stop_pct, ah)
        stopped = {k: v[0] for k, v in ah.items()}
        for pn, w in W.items():
            res[(pn, lab)] = F.run_ibkr(P, w, R, a.capital, raw, stopped)
        nights[lab] = (len(ah), n_cells)
        # how often Nasdaq-100-only names rank 1-5 and their 15:45 coverage
        if lab != "S&P 500":
            rk = P.ranks().loc[P.start:P.end]
            top5 = (rk <= 5) & ndx_only.loc[P.start:P.end]
            nights["ndx_top5_nights"] = int(top5.any(axis=1).sum())
            nights["ndx_top5_cells"] = int(top5.values.sum())
            src = P.dec_source.loc[P.start:P.end]
            nights["ndx_top5_at_1545"] = int((top5 & (src == "15:45")).values.sum())
            nights["ndx_names_top5"] = top5.sum().sort_values(ascending=False)
            nights["ndx_names_top5"] = nights["ndx_names_top5"][nights["ndx_names_top5"] > 0]

    P = P1
    end, win = P.end, slice(P.start, P.end)
    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    halves = [(P.start, P.dates[P.dates < mid][-1]), (mid, end)]
    lines = ["Overnight plans - adding Nasdaq-100 members that are not in the S&P 500", "=" * 72, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {end:%Y-%m-%d} | IBKR fees, capital "
             f"{a.capital:,.0f} | point-in-time S&P 500 + Nasdaq-100 (unliftedq/index-constitution)",
             f"Nasdaq-100 names needing extra prices: {len(need)}; got {len(set(need) & set(extra))}; no prices "
             f"(mostly delisted) {len(missing)}: {' '.join(missing) if missing else '-'}",
             f"Extra names without earnings dates (earnings check can't skip them): {' '.join(no_earn) if no_earn else '-'}",
             f"Stop replayed on Alpaca bars: S&P {nights['S&P 500'][0]:,}/{nights['S&P 500'][1]:,} trades, "
             f"S&P+NDX {nights['S&P 500 + Nasdaq-100'][0]:,}/{nights['S&P 500 + Nasdaq-100'][1]:,} (rest: daily-bar stop)",
             f"Nasdaq-100-only names in ranks 1-5: {nights['ndx_top5_nights']} nights, {nights['ndx_top5_cells']} rank slots "
             f"({nights['ndx_top5_at_1545']} with 15:45 Alpaca prices, rest judged on the close)", ""]
    lines += ["Nasdaq-100-only names: nights in ranks 1-5",
              "  " + ", ".join(f"{t} {n}" for t, n in nights["ndx_names_top5"].head(25).items()), ""]

    cols = ["trades", "win_pct", "avg_bps", "cagr", "max_dd", "sharpe", "expo_pct"]
    rows, extra_rows = [], []
    for pn in PLANS:
        base = res[(pn, "S&P 500")][0]
        for lab in ("S&P 500", "S&P 500 + Nasdaq-100"):
            d, tr, ex = res[(pn, lab)]
            r = E.summarize(f"{pn} | {lab}", d, tr, ex, base, P.start, end)
            hv = [E.summarize("", d.loc[:s1], tr, ex, base.loc[:s1], s0, s1)["vs_cur_bps_yr"] for s0, s1 in halves]
            yrs = E.yearly(d.loc[win]) - E.yearly(base.loc[win])
            row = {**{k: r[k] for k in ["plan"] + cols}, "ending_value": a.capital * (1 + d.loc[win]).prod()}
            if lab != "S&P 500":
                row.update(vs_sp_bps_yr=r["vs_cur_bps_yr"], t=r["t_vs_cur"], first_half=hv[0], second_half=hv[1],
                           years_ahead=f"{int((yrs > 0).sum())}/{int((yrs.abs() > 1e-9).sum())}")
                td = tr.index.get_level_values(0)
                tt = tr[(td >= P.start) & (td <= end)]
                is_nx = np.array([bool(ndx_only.at[dd, tk]) if tk in ndx_only.columns else False
                                  for dd, tk in tt.index])
                x = tt[is_nx]["net"]
                g = RE.grp(x)
                by = x.groupby(x.index.get_level_values(1)).agg(["size", "mean", "sum"])
                by = by.sort_values("size", ascending=False)
                extra_rows.append((pn, g, by, x))
            rows.append(row)
    lines += ["FULL PERIOD - each plan with the S&P 500 only vs S&P 500 + Nasdaq-100",
              pd.DataFrame(rows).set_index("plan").to_string(float_format=lambda v: f"{v:,.2f}"),
              "  vs_sp_bps_yr = extra return per year from adding the Nasdaq-100 (100 = 1%/yr), t = its t-stat.", ""]
    for pn in PLANS:
        yt = pd.DataFrame({lab: E.yearly(res[(pn, lab)][0].loc[win]) for lab in ("S&P 500", "S&P 500 + Nasdaq-100")})
        yt["difference"] = yt.iloc[:, 1] - yt.iloc[:, 0]
        lines += [f"{pn} - RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]
    for pn, g, by, x in extra_rows:
        lines += [f"{pn}: TRADES IN NASDAQ-100-ONLY NAMES - {g['trades']} trades, win {g['win_pct']:.1f}%, avg "
                  f"{g['avg_bps']:+.1f} bps, median {g['median_bps']:+.1f} bps, t {g['t_stat']:+.2f}, worst "
                  f"{g['worst_pct']:+.2f}%"]
        if len(by):
            b2 = by.head(15).copy()
            b2["mean"] = 1e4 * b2["mean"]
            b2["sum"] = 100 * b2["sum"]
            b2.columns = ["trades", "avg_bps", "sum_net_pct"]
            lines += [b2.to_string(float_format=lambda v: f"{v:,.1f}")]
        lines += [""]
    lines += ["Normal trades in the S&P-only plans average about +22 bps net. Added names that average clearly less, or",
              "whose gain rests on one stock (e.g. TSLA in 2017-2020), are a weak reason to widen the universe."]
    if missing or not hdr:
        lines += ["", "NOTE: incomplete data in this run (see the lines at the top). Rerun on a machine with internet and",
                  "the Alpaca keys in .env for the complete test."]
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(E.RESULTS, exist_ok=True)
    out = os.path.join(E.RESULTS, f"ndx_universe_test_{dt.date.today():%Y-%m-%d}"
                       + ("_cached" if a.cached_only else "") + ".txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    allt = []
    for (pn, lab), (d, tr, ex) in res.items():
        t = tr.reset_index()
        t.columns = ["date", "ticker"] + list(t.columns[2:])
        t = t[t["date"] >= P.start]
        t.insert(0, "universe", lab)
        t.insert(0, "plan", pn)
        t["ndx_only"] = [bool(ndx_only.at[dd, tk]) if tk in ndx_only.columns and dd in ndx_only.index else False
                         for dd, tk in zip(t["date"], t["ticker"])]
        allt.append(t)
    pd.concat(allt).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
