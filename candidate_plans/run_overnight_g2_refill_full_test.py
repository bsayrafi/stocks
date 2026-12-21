#!/usr/bin/env python3
"""
candidate_plans/run_overnight_g2_refill_full_test.py - the full 10-year test of the overnight plans:
CURRENT (top 3 green) vs G2 (up >= 0.5% from the open) vs G2 + refill from ranks 4-5.

What it fixes compared with the quick tests (candidate_plans/overnight_tweaks/)
  1. Universe   : the S&P 500 AS IT WAS on each date (point-in-time membership, fja05680/sp500 via
                  common/survivorship_free_universe.py), not today's members. Renamed companies are
                  mapped to their current Yahoo symbol (FB -> META, ANTM -> ELV, ...). Members with no
                  Yahoo prices left (delisted/acquired) are listed in the report.
  2. Earnings   : full Yahoo earnings history (about 20 years per stock, overnight_gap/earnings_cache.pkl),
                  so every night is filtered, not only 2021 onward.
  3. Decision   : the checks use the price at 15:45 New York (Alpaca 1-minute bars), as the live picker
                  sees it, not the final close: green / up 0.5% from the open, own SMA200, SPY SMA200.
                  The trade still fills at the official close (MOC) and sells at the official open.
                  The ranking uses the full day's dollar volume (the top 5 rarely change in the last 15 min).
  4. Stop       : the 8% safety stop is replayed on Alpaca extended-hours minute bars (after-hours on day t
                  16:00-20:00, pre-market 04:00-09:30 on day t+1), with overnight_gap/ah_exit.py's rules:
                  fills at the stop or at the bar's open if it gapped below, minus --slip. No trigger -> the
                  official open. (Alpaca has no 20:00-04:00 overnight session.)
  5. Dividends  : the close -> open return includes a dividend on ex-dates (Yahoo adjusted prices);
                  the dollar-volume ranking uses unadjusted prices.
  6. Costs      : IBKR Pro Tiered fees per trade (overnight_tweaks/ibkr_fees.py): commission per share with the
                  USD 0.35 minimum, MOC / OPG exchange fees, clearing, pass-through, SEC / FINRA fees, on the real
                  share count (unadjusted Alpaca prices, whole shares, --capital growing with the account).
                  --cost-model flat --cost-bps N uses a flat cost instead.
  7. Robustness : each half of the period on its own, year by year, flat costs of 2 / 5 / 10 bps, other
                  thresholds (0.25%, 0.75%, 1%), refill depth (ranks 4, 4-5, 4-6), no stop, and the same
                  plans with final-close checks, to show how much the 15:45 decision changes.

Still not fixed (say it when you read the numbers)
  - Members whose prices are gone from Yahoo cannot be traded (listed in the report). The plan buys the
    most-traded stocks, which are nearly always mega caps that still exist, so the effect should be small.
  - The 0.5% threshold and the refill depth were chosen on this same history (in-sample). The halves
    and the threshold rows show whether the result depends on that choice.
  - Fills at the official close/open with a flat cost; no market impact.

Needs internet (Yahoo, GitHub, Alpaca) and the Alpaca keys in .env (APCA_API_KEY_ID / APCA_API_SECRET_KEY;
the free plan is fine - history only). First run: Yahoo prices ~5 min, earnings dates ~15-25 min,
Alpaca ~5,500 requests ~30 min (200/min on the free plan). Everything is cached in
cache/overnight_full_test/ and overnight_gap/earnings_cache.pkl; reruns take about a minute.
Stop it any time with Ctrl+C - downloads resume where they stopped.

Usage (from the repo root)
  python candidate_plans/run_overnight_g2_refill_full_test.py
  python candidate_plans/run_overnight_g2_refill_full_test.py --capital 50000      # fees depend on position size
  python candidate_plans/run_overnight_g2_refill_full_test.py --cost-model flat --cost-bps 5
  python candidate_plans/run_overnight_g2_refill_full_test.py --no-alpaca     # skip 3 and 4 (daily-bar stop, close checks)
  python candidate_plans/run_overnight_g2_refill_full_test.py --offline       # no downloads at all: today's members
                                                                             #   from cache_3ll_prices.pkl (a quick check)
  python candidate_plans/run_overnight_g2_refill_full_test.py --refresh       # download prices again
Report: candidate_plans/overnight_tweaks/results/g2_refill_full_test_<date>.txt (+ trades CSV).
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

CACHE_DIR = os.path.join(ROOT, "cache", "overnight_full_test")
MEMBERSHIP_CSV = os.path.join(ROOT, "cache", "universe", "sp500_membership_history.csv")
NY = "America/New_York"
TOP = 3
SHARE_CLASSES = {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA"}

# Membership symbol -> symbols to try on Yahoo, best first (renamed companies keep their history
# under the new symbol). Extend this if the report lists a big name as missing.
ALIASES = {
    "FB": ["META"], "ANTM": ["ELV"], "ABC": ["COR"], "RE": ["EG"], "FLT": ["CPAY"], "PEAK": ["DOC"],
    "HCP": ["DOC"], "PKI": ["RVTY"], "WLTW": ["WTW"], "BLL": ["BALL"], "HFC": ["DINO"], "JEC": ["J"],
    "NLOK": ["GEN"], "SYMC": ["GEN"], "FBHS": ["FBIN"], "COG": ["CTRA"], "LB": ["BBWI"],
    "VIAC": ["PSKY", "PARA"], "PARA": ["PSKY", "PARA"], "CBS": ["PSKY", "PARA"], "DISCA": ["WBD"],
    "HRS": ["LHX"], "UTX": ["RTX"], "DWDP": ["DD"], "BBT": ["TFC"], "CTL": ["LUMN"], "GPS": ["GAP"],
    "FISV": ["FI", "FISV"], "FI": ["FI", "FISV"], "CDAY": ["DAY"], "ADS": ["BFH"], "BHGE": ["BKR"],
    "ARNC": ["HWM"], "KORS": ["CPRI"], "WYN": ["WH"], "DPS": ["KDP"], "TSO": ["ANDV"],
}

PLAN_NAMES = ["CURRENT plan (top 3 green)", "G2 up >= 0.5% from open", "G2 + refill ranks 4-5",
              "G2 0.25% + refill ranks 4-5"]


# ----------------------------------------------------------------------------
# Universe
# ----------------------------------------------------------------------------
def load_membership(offline):
    if offline:
        if not os.path.exists(MEMBERSHIP_CSV):
            raise SystemExit(f"--offline needs {MEMBERSHIP_CSV}")
        return pd.read_csv(MEMBERSHIP_CSV, parse_dates=["date"]).sort_values("date")
    from common.survivorship_free_universe import _download_membership_history
    return _download_membership_history(MEMBERSHIP_CSV, max_age_days=7).sort_values("date")


def snapshot_sets(hist, start):
    hist = hist.sort_values("date")
    before = hist[hist["date"] <= start].tail(1)
    rows = pd.concat([before, hist[hist["date"] > start]])
    return [(d, {t.strip().replace(".", "-") for t in str(s).split(",") if t.strip()})
            for d, s in zip(rows["date"], rows["tickers"])]


# ----------------------------------------------------------------------------
# Prices
# ----------------------------------------------------------------------------
def download_prices(tickers, start, refresh):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "prices.pkl")
    if os.path.exists(path) and not refresh:
        c = pd.read_pickle(path)
        if c["start"] <= start and set(tickers) <= set(c["requested"]):
            print(f"Using cached prices (saved {c['saved']}; --refresh to update)")
            return c["data"]
    import yfinance as yf
    out = {}
    tickers = sorted(set(tickers))
    print(f"Downloading daily prices for {len(tickers)} tickers from Yahoo ...")
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        print(f"  {i + 1}-{i + len(chunk)} of {len(tickers)}")
        raw = yf.download(chunk, start=start.strftime("%Y-%m-%d"), auto_adjust=False, group_by="ticker",
                          threads=True, progress=False)
        for t in chunk:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].dropna(subset=["Close", "Open"])
                df = df[df["Volume"] > 0]
                if len(df) >= 60:
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    out[t] = df
            except KeyError:
                pass
    if "SPY" not in out:
        raise SystemExit("Yahoo download failed (no SPY) - try again later")
    pd.to_pickle({"start": start, "saved": str(dt.date.today()), "requested": tickers, "data": out}, path)
    return out


def offline_prices():
    data = pd.read_pickle(E.PRICE_CACHE)["data"]
    out = {}
    for t, df in data.items():
        if t.startswith("^") or t.endswith("=F"):
            continue
        df = df.copy()
        df["Adj Close"] = df["Close"]                     # that cache is already fully adjusted
        out[t] = df
    return out


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
class FullPanel:
    def __init__(self, data, snaps, earn_dates, years):
        tickers = sorted(t for t in data if t != "SPY")
        idx = data["SPY"].index
        f = lambda col: pd.DataFrame({t: data[t][col] for t in tickers}).reindex(idx)
        O, H, L, C, A, V = (f(c) for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume"))
        adj = A / C
        self.tickers, self.dates = tickers, idx
        self.open, self.close = O * adj, A                 # dividend- and split-adjusted
        self.dollar_vol = C * V                             # unadjusted for dividends
        spy = data["SPY"]["Adj Close"]
        self.spy = spy
        sr = data["SPY"]
        self.spy_open_adj = (sr["Open"] * sr["Adj Close"] / sr["Close"]).reindex(idx)
        self.spy_s199 = spy.rolling(199).sum().shift(1)
        self.spy_ok = spy > spy.rolling(200).mean()
        r, m = self.close.pct_change(), spy.pct_change()
        mx, mm = r.rolling(252, min_periods=60).mean(), m.rolling(252, min_periods=60).mean()
        n = r.notna().astype(float).rolling(252, min_periods=60).sum()
        cov = (r.mul(m, axis=0).rolling(252, min_periods=60).mean() - mx.mul(mm, axis=0)) * n / (n - 1)
        self.beta = cov.div(m.rolling(252, min_periods=60).var(), axis=0)
        self.s199 = self.close.rolling(199).sum().shift(1)  # SMA200 with today's price = (s199 + p) / 200
        self.above_sma = self.close > self.close.rolling(200).mean()
        self.ret = self.open.shift(-1) / self.close - 1
        self.exit_date = pd.Series(idx, index=idx).shift(-1)

        # point-in-time membership (latest snapshot on or before each date)
        snap_dates = np.array([d for d, _ in snaps], dtype="datetime64[ns]")
        pos = np.searchsorted(snap_dates, idx.values, side="right") - 1
        M = np.zeros((len(idx), len(tickers)), dtype=bool)
        col = {t: i for i, t in enumerate(tickers)}
        self.symbol_map = {}
        for k in np.unique(pos[pos >= 0]):
            cols = []
            for s in snaps[k][1]:
                y = self.map_symbol(s, col)
                if y is not None:
                    cols.append(col[y])
            M[np.nonzero(pos == k)[0][:, None], np.array(cols, dtype=int)[None, :]] = True
        self.member = pd.DataFrame(M, index=idx, columns=tickers) & self.close.notna()
        self.last_snapshot = snaps[-1][0]

        E_ = np.zeros((len(idx), len(tickers)), dtype=bool)
        dpos = {d: i for i, d in enumerate(idx)}
        for t, ds in earn_dates.items():
            if t not in col:
                continue
            for d in ds:
                i = dpos.get(d)
                if i is not None:
                    E_[i, col[t]] = True
                    if i > 0:
                        E_[i - 1, col[t]] = True
        self.earnings = pd.DataFrame(E_, index=idx, columns=tickers)
        self.earn_covered = {t: min(ds) for t, ds in earn_dates.items() if ds}

        warm = idx[min(len(idx) - 1, 260)]
        want = idx[-1] - pd.DateOffset(years=years)
        self.start = max(warm, idx[idx >= want][0])
        self.end = idx[-2]

        # decision-time values: start from the close, overwritten with 15:45 prices where available
        self.dec_up = self.close / self.open - 1            # = raw close / raw open - 1
        self.dec_above = self.above_sma.copy()
        self.dec_spy_ok = self.spy_ok.copy()
        self.dec_source = pd.DataFrame("close", index=idx, columns=tickers)

    def map_symbol(self, s, col):
        if s in self.symbol_map:
            return self.symbol_map[s]
        y = next((c for c in ALIASES.get(s, []) + [s] if c in col), None)
        self.symbol_map[s] = y
        return y

    def eligible(self):
        ok = self.member & (self.beta <= E.RANK_MAX_BETA) & self.dollar_vol.notna() & self.ret.notna()
        for sec, main in SHARE_CLASSES.items():
            if sec in ok and main in ok:
                a, b = ok[sec].copy(), ok[main].copy()
                sec_wins = self.dollar_vol[sec] > self.dollar_vol[main]
                ok[sec] = a & (sec_wins | ~b)
                ok[main] = b & (~sec_wins | ~a)
        return ok

    def ranks(self):
        if not hasattr(self, "_rk"):
            self._rk = self.dollar_vol.where(self.eligible()).rank(axis=1, ascending=False, method="first")
        return self._rk

    def apply_1545(self, dec):
        """dec: {date: {sym: (open_raw, price_1545_raw) or None}} from Alpaca."""
        n = 0
        col = {t: i for i, t in enumerate(self.tickers)}
        up = self.dec_up.to_numpy(copy=True)
        above = self.dec_above.to_numpy(dtype=bool, copy=True)
        src = self.dec_source.to_numpy(copy=True)
        oadj, s199 = self.open.values, self.s199.values
        dpos = {d: i for i, d in enumerate(self.dates)}
        spy_ok = self.dec_spy_ok.copy()
        for d, row in dec.items():
            i = dpos.get(d)
            if i is None:
                continue
            sp = row.get("SPY")
            for s, v in row.items():
                if s == "SPY" or not v or s not in col or not v[0] or v[0] <= 0:
                    continue
                j = col[s]
                o_raw, p_raw = v
                if not np.isfinite(oadj[i, j]):
                    continue
                p_adj = p_raw * oadj[i, j] / o_raw          # put the 15:45 price on the adjusted scale
                up[i, j] = p_raw / o_raw - 1
                if np.isfinite(s199[i, j]):
                    above[i, j] = (s199[i, j] + p_adj) / 200 < p_adj
                src[i, j] = "15:45"
                n += 1
            if sp and sp[0] and sp[0] > 0:
                spy_open_adj = self.spy_open_adj.iloc[i]           # SPY's 15:45 price on the adjusted scale
                if np.isfinite(spy_open_adj):
                    p_adj = sp[1] * spy_open_adj / sp[0]
                    if np.isfinite(self.spy_s199.iloc[i]):
                        spy_ok.iloc[i] = p_adj > (self.spy_s199.iloc[i] + p_adj) / 200
        self.dec_spy_ok = spy_ok
        self.dec_up = pd.DataFrame(up, index=self.dates, columns=self.tickers)
        self.dec_above = pd.DataFrame(above, index=self.dates, columns=self.tickers)
        self.dec_source = pd.DataFrame(src, index=self.dates, columns=self.tickers)
        return n

    def market_frame(self, ok_series):
        return pd.DataFrame(np.repeat(ok_series.values[:, None], len(self.tickers), axis=1),
                            index=self.dates, columns=self.tickers)


def plan_weights(P, thr_pct, max_rank, decision=True):
    """thr_pct: 0 = green (close/price above the open); else at least thr_pct % above the open."""
    rk = P.ranks()
    up = P.dec_up if decision else P.close / P.open - 1
    above = P.dec_above if decision else P.above_sma
    spy_ok = P.dec_spy_ok if decision else P.spy_ok
    strong = up > 0 if thr_pct == 0 else up >= thr_pct / 100
    ok = above & ~P.earnings & strong & P.market_frame(spy_ok) & (rk <= max_rank)
    order = rk.where(ok).rank(axis=1, method="first")
    return (order <= TOP).astype(float) / TOP


# ----------------------------------------------------------------------------
# Alpaca: 15:45 prices and extended-hours stop replay
# ----------------------------------------------------------------------------
def alpaca_1545(P, max_rank, hdr):
    import ah_exit
    path = os.path.join(CACHE_DIR, "decision_1545.pkl")
    cache = pd.read_pickle(path) if os.path.exists(path) else {}
    rk = P.ranks()
    cand = (rk <= max_rank).loc[P.start:P.end]
    todo = []
    for d, row in cand.iterrows():
        syms = list(row.index[row.values]) + ["SPY"]
        have = cache.get(d, {})
        need = [s for s in syms if s not in have]
        if need:
            todo.append((d, need))
    if todo and hdr is None:
        print(f"  {len(todo)} days not cached and no Alpaca keys - those use the close")
        todo = []
    if todo:
        print(f"Downloading 15:45 prices from Alpaca for {len(todo)} days "
              f"(~{math.ceil(len(todo) / 180)} min on the free plan; cached) ...")
    for k, (d, need) in enumerate(todo, 1):
        d0 = pd.Timestamp(d).tz_localize(NY)
        try:
            bars = ah_exit.get_bars(need, "1Min", d0 + pd.Timedelta(hours=9, minutes=30),
                                    d0 + pd.Timedelta(hours=15, minutes=45), hdr)
        except Exception as e:                                         # network hiccup: retry next run
            print(f"  {d:%Y-%m-%d}: failed ({e})")
            continue
        row = cache.setdefault(d, {})
        t_open, t_dec = d0 + pd.Timedelta(hours=9, minutes=30), d0 + pd.Timedelta(hours=15, minutes=45)
        for s in need:
            df = bars.get(s)
            if df is None or df.empty:
                row[s] = None
                continue
            reg = df[(df["t"] >= t_open) & (df["t"] < t_dec)]
            row[s] = (float(reg["o"].iloc[0]), float(reg["c"].iloc[-1])) if len(reg) else None
        if k % 100 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}")
            pd.to_pickle(cache, path)
    return cache


def alpaca_ah(trades, hdr):
    """trades: DataFrame[date, exit_date, ticker, close, next_open]. Returns ah_exit-style night cache."""
    import ah_exit
    path = os.path.join(CACHE_DIR, "ah_nights.pkl")
    cache = pd.read_pickle(path) if os.path.exists(path) else {}
    nights = trades.groupby(["date", "exit_date"])["ticker"].apply(lambda s: sorted(set(s)))
    todo = []
    for (d, x), syms in nights.items():
        have = cache.get((d, x))
        need = syms if have is None else [s for s in syms if s not in have["daily"] and s not in have.get("none", ())]
        if need:
            todo.append((d, x, need))
    if todo and hdr is None:
        print(f"  {len(todo)} nights not cached and no Alpaca keys - those use the daily-bar stop")
        todo = []
    if todo:
        print(f"Downloading extended-hours bars from Alpaca for {len(todo)} nights "
              f"(~{math.ceil(len(todo) * 2 / 180)} min on the free plan; cached) ...")
    for k, (d, x, need) in enumerate(todo, 1):
        try:
            got = ah_exit.fetch_night(d, x, need, hdr)
        except Exception as e:
            print(f"  {d:%Y-%m-%d}: failed ({e})")
            continue
        night = cache.setdefault((d, x), {"daily": {}, "mins": {}, "none": set()})
        for part in ("daily", "mins"):
            night[part].update(got[part])
        night["none"].update(s for s in need if s not in got["daily"])
        if k % 100 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}")
            pd.to_pickle(cache, path)
    return cache


def stop_returns(P, W_all, stop_pct, slip_pct, hdr):
    """{(date, ticker): (triggered, return)} from the extended-hours replay; None if not available."""
    import ah_exit
    cells = set()
    for W in W_all:
        s = W.loc[P.start:P.end].stack()
        cells |= set(s[s > 0].index)
    rows = [dict(date=d, exit_date=P.exit_date[d], ticker=t, close=P.close.at[d, t],
                 next_open=P.open.shift(-1).at[d, t]) for d, t in sorted(cells)]
    trades = pd.DataFrame(rows)
    cache = alpaca_ah(trades, hdr)
    recs = ah_exit.prepare(trades, cache)
    out, raw = {}, {}
    for r in recs:
        ret, kind = ah_exit.simulate(r, stop=stop_pct / 100, slip=slip_pct / 100)
        key = (pd.Timestamp(r["date"]), r["ticker"])
        out[key] = (kind == "early", ret)
        raw[key] = r["entry"]                         # official close, unadjusted (split-corrected like ah_exit)
    return out, len(trades), raw


# ----------------------------------------------------------------------------
# Simulation and report
# ----------------------------------------------------------------------------
def returns_matrix(P, stop_pct, ah):
    R = E.apply_stop(P.ret, stop_pct)                      # daily-bar approximation where no replay
    if ah and stop_pct:
        R = R.copy()
        raw = P.ret
        for (d, t), (hit, ret) in ah.items():
            if d in R.index and t in R.columns:
                R.at[d, t] = ret if hit else raw.at[d, t]
    return R


def run(P, W, R, cost):
    W = W.fillna(0.0)
    net = R - cost / 1e4
    daily = (W * net.fillna(0)).sum(axis=1)
    s = W.stack()
    s = s[s > 0]
    tr = pd.DataFrame({"weight": s, "ret": R.stack().reindex(s.index), "net": net.stack().reindex(s.index)})
    return daily, tr, W.sum(axis=1)


def run_ibkr(P, W, R, capital, raw, stopped):
    """Account simulation with IBKR Tiered fees: each night, weight x equity per stock, whole shares at the
    unadjusted close (raw), fees on the real share count. Returns (daily, trades, exposure) like run()."""
    from overnight_tweaks import ibkr_fees as fee
    W = W.loc[P.start:P.end].fillna(0.0)
    s = W.stack()
    s = s[s > 0]
    Rs = R.stack().reindex(s.index)
    by_date = {}
    for (d, t), w in s.items():
        by_date.setdefault(d, []).append((t, w))
    eq, daily, recs = float(capital), pd.Series(0.0, index=P.dates), []
    for d in W.index:
        if d not in by_date:
            continue
        pnl = 0.0
        for t, w in by_date[d]:
            r = Rs.get((d, t))
            if r is None or not np.isfinite(r):
                continue
            px = raw.get((d, t))
            approx = px is None
            if approx:
                px = float(P.close.at[d, t])                    # adjusted close: share count approximate
            sh = math.floor(w * eq / px)
            if sh <= 0:
                continue
            inv = sh * px
            f = fee.round_trip(sh, px, px * (1 + r), stopped.get((d, t), False))
            g = inv * r
            pnl += g - f
            recs.append(dict(date=d, ticker=t, weight=w, shares=sh, invested=inv, ret=r, fee=f,
                             net=(g - f) / inv, approx=approx))
        daily[d] = pnl / eq
        eq += pnl
    tr = pd.DataFrame(recs).set_index(["date", "ticker"])
    return daily, tr, W.sum(axis=1).reindex(P.dates, fill_value=0.0)


FMT = {"win_pct": "{:.1f}", "avg_bps": "{:.1f}", "t_trade": "{:.2f}", "worst_pct": "{:.1f}", "cagr": "{:.1f}",
       "max_dd": "{:.1f}", "sharpe": "{:.2f}", "expo_pct": "{:.0f}", "vs_cur_bps_yr": "{:+.0f}",
       "t_vs_cur": "{:+.2f}"}


def table(rows, first_is_base=True):
    tb = pd.DataFrame(rows).set_index("plan")
    show = tb.copy()
    for c, f in FMT.items():
        show[c] = show[c].map(lambda v, f=f: "" if pd.isna(v) else f.format(v))
    if first_is_base:
        show.loc[show.index[0], ["vs_cur_bps_yr", "t_vs_cur"]] = "-"
    return tb, show.to_string()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--cost-model", choices=["ibkr", "flat"], default="ibkr",
                    help="ibkr = IBKR Pro Tiered fees per trade (default); flat = --cost-bps per round trip")
    ap.add_argument("--cost-bps", type=float, default=2.0, help="flat cost per round trip (--cost-model flat)")
    ap.add_argument("--capital", type=float, default=25000.0, help="starting capital for share counts and fees")
    ap.add_argument("--stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.20, help="stop slippage in extended hours, %% (default 0.20)")
    ap.add_argument("--g2", type=float, default=0.5, help="G2 threshold, %% above the open (default 0.5)")
    ap.add_argument("--sweep", default="0,0.1,0.2,0.25,0.3,0.4,0.5,0.75,1.0",
                    help="thresholds (%% above the open) for the sweep table, all with refill from ranks 4-5")
    ap.add_argument("--no-alpaca", action="store_true", help="close-based checks, daily-bar stop")
    ap.add_argument("--offline", action="store_true", help="no downloads: today's members from cache_3ll_prices.pkl")
    ap.add_argument("--refresh", action="store_true", help="download prices again")
    a = ap.parse_args()
    use_alpaca = not (a.no_alpaca or a.offline)

    hist = load_membership(a.offline)
    first_day = pd.Timestamp(dt.date.today()) - pd.DateOffset(years=a.years) - pd.DateOffset(days=420)
    snaps = snapshot_sets(hist, first_day)
    members = sorted(set().union(*[s for _, s in snaps]))
    wanted = sorted({c for s in members for c in ALIASES.get(s, []) + [s]} | {"SPY"})
    print(f"S&P 500 point-in-time: {len(members)} different members since {first_day:%Y-%m-%d} "
          f"(membership file up to {snaps[-1][0]:%Y-%m-%d})")

    if a.offline:
        data = offline_prices()
        earn, _, src = E.load_earnings([t for t in data if t != "SPY"], "cache")
    else:
        data = download_prices(wanted, first_day, a.refresh)
        import backtest_3ll_overnight as bt
        print("Earnings dates (Yahoo, cached for a week) ...")
        ev = bt.earnings_events([t for t in data if t != "SPY"])
        earn = {t: set(E._norm_ny(pd.DatetimeIndex(v))) for t, v in ev.items() if len(v)}
        src = "yahoo (full history)"

    P = FullPanel(data, snaps, earn, a.years)
    mapped = {s: y for s, y in P.symbol_map.items() if y is not None}
    missing = sorted(s for s, y in P.symbol_map.items() if y is None)
    used_members = P.member.loc[P.start:P.end]
    lines = [f"Overnight plans - full test: CURRENT vs G2 vs G2 + refill ranks 4-5 (0.5% and 0.25%)",
             "=" * 83, "",
             f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {P.end:%Y-%m-%d} | "
             f"G2 = up >= {a.g2:g}% from the open",
             f"Universe: S&P 500 point-in-time ({used_members.sum(axis=1).mean():.0f} members with prices per day on "
             f"average; {len(members)} different members in the window; membership file up to "
             f"{P.last_snapshot:%Y-%m-%d}, later dates use that list)"
             + (" - OFFLINE: only stocks in cache_3ll_prices.pkl (today's members)" if a.offline else ""),
             f"  renamed members mapped: " + ", ".join(f"{s}->{y}" for s, y in sorted(mapped.items()) if s != y),
             f"  members with no prices ({len(missing)}, cannot be traded): " + ", ".join(missing),
             f"Earnings: {src}"]

    # weights (decision-time checks filled in below when Alpaca is used)
    variants = {
        PLAN_NAMES[0]: (0.0, 3), PLAN_NAMES[1]: (a.g2, 3), PLAN_NAMES[2]: (a.g2, 5), PLAN_NAMES[3]: (0.25, 5),
    }
    robust = {
        "G2 0.75% + refill 4-5": (0.75, 5), "G2 1.0% + refill 4-5": (1.0, 5),
        "G2 + refill rank 4 only": (a.g2, 4), "G2 + refill ranks 4-6": (a.g2, 6),
    }
    ah, n_trades_ah, raw = None, 0, {}
    if use_alpaca:
        import ah_exit
        try:
            hdr = ah_exit.headers()
        except SystemExit as e:
            print(f"  {e} - using cached Alpaca data only")
            hdr = None
        dec = alpaca_1545(P, 6, hdr)
        n_dec = P.apply_1545(dec)
        lines.append(f"Decision checks: 15:45 New York prices from Alpaca for {n_dec:,} stock-days (ranks 1-6); "
                     f"the rest use the close")
    else:
        lines.append("Decision checks: the final close (no Alpaca)")

    W = {n: plan_weights(P, thr, mr, decision=True) for n, (thr, mr) in {**variants, **robust}.items()}
    sweep = [float(x) for x in a.sweep.split(",") if x.strip()]
    Ws = {thr: plan_weights(P, thr, 5, decision=True) for thr in sweep}
    Wc = {n + " (close checks)": plan_weights(P, thr, mr, decision=False) for n, (thr, mr) in variants.items()}
    if use_alpaca and a.stop_pct:
        ah, n_trades_ah, raw = stop_returns(P, list(W.values()) + list(Wc.values()) + list(Ws.values()),
                                            a.stop_pct, a.slip, hdr)
        hits = sum(1 for h, _ in ah.values() if h)
        lines.append(f"Stop: {a.stop_pct:g}% replayed on Alpaca extended-hours bars for {len(ah):,} of "
                     f"{n_trades_ah:,} trades ({hits} triggered); the rest use the next open (-{a.stop_pct:g}% "
                     f"- {E.STOP_SLIP_PCT:g}% if it gaps through)")
    else:
        lines.append(f"Stop: {a.stop_pct:g}% on the next open only (daily bars)")
    R = returns_matrix(P, a.stop_pct, ah)
    R0 = P.ret                                              # no stop

    stopped = {k: v[0] for k, v in ah.items()} if ah else {}
    if a.cost_model == "ibkr":
        go = lambda w, r: run_ibkr(P, w, r, a.capital, raw, stopped)
        cost_txt = (f"IBKR Pro Tiered fees on real share counts, starting capital {a.capital:,.0f} "
                    f"({'unadjusted Alpaca prices' if raw else 'ADJUSTED prices - share counts approximate'})")
    else:
        go = lambda w, r: run(P, w, r, a.cost_bps)
        cost_txt = f"flat {a.cost_bps:g} bps per round trip"
    lines.append(f"Costs: {cost_txt}")
    res = {n: go(w, R) for n, w in W.items()}
    res_c = {n: go(w, R) for n, w in Wc.items()}
    res_ns = {PLAN_NAMES[2] + " (no stop)": go(W[PLAN_NAMES[2]], R0)}
    base = res[PLAN_NAMES[0]][0]
    end = P.end

    def rows_for(rs, start, stop=None):
        return [E.summarize(n, d.loc[:stop] if stop else d, tr, ex, base.loc[:stop] if stop else base, start,
                            stop or end) for n, (d, tr, ex) in rs.items()]

    mid = P.dates[P.dates >= P.start + (end - P.start) / 2][0]
    lines += ["", "MAIN RESULT - full period"]
    tb_main, txt = table(rows_for({n: res[n] for n in PLAN_NAMES}, P.start))
    lines += [txt, ""]
    for lab, s0, s1 in [("FIRST HALF", P.start, P.dates[P.dates < mid][-1]), ("SECOND HALF", mid, end)]:
        _, txt = table(rows_for({n: res[n] for n in PLAN_NAMES}, s0, s1))
        lines += [f"{lab} {s0:%Y-%m-%d} -> {s1:%Y-%m-%d}", txt, ""]

    lines += ["ROBUSTNESS (full period, vs the current plan)"]
    _, txt = table(rows_for({PLAN_NAMES[0]: res[PLAN_NAMES[0]], **{n: res[n] for n in robust}, **res_ns,
                             **res_c}, P.start))
    lines += [txt, "  '(close checks)' = same plan judged on the final close instead of 15:45 "
                   "(what the quick tests did).", ""]

    # threshold sweep: is the chosen threshold in a stable region or a lucky spike?
    lines += ["THRESHOLD SWEEP - refill ranks 4-5, minimum % above the open (0 = just green)"]
    res_s = {thr: go(w, R) for thr, w in Ws.items()}
    srows = []
    halves = [(P.start, P.dates[P.dates < mid][-1]), (mid, end)]
    for thr, (d, tr, ex) in res_s.items():
        r = E.summarize(f"{thr:g}%", d, tr, ex, base, P.start, end)
        h = [E.summarize("", d.loc[:s1], tr, ex, base.loc[:s1], s0, s1)["vs_cur_bps_yr"] for s0, s1 in halves]
        yrs = E.yearly(d.loc[P.start:end]) - E.yearly(base.loc[P.start:end])
        srows.append(dict(threshold=f"{thr:g}%", trades=r["trades"], avg_bps=r["avg_bps"], cagr=r["cagr"],
                          max_dd=r["max_dd"], sharpe=r["sharpe"], vs_cur_bps_yr=r["vs_cur_bps_yr"],
                          t_vs_cur=r["t_vs_cur"], first_half=h[0], second_half=h[1],
                          years_ahead=f"{int((yrs > 0).sum())}/{len(yrs)}"))
    st = pd.DataFrame(srows).set_index("threshold")
    lines += [st.to_string(float_format=lambda v: f"{v:,.2f}"),
              "  first_half / second_half = extra return per year vs the current plan in each half (bps);",
              "  years_ahead = calendar years it beat the current plan. Look for a smooth region of good",
              "  thresholds, not the single best number.", ""]

    lines += ["COSTS - CAGR % (full period)"]
    ct = {}
    if a.cost_model == "ibkr":
        ct["IBKR tiered"] = {n: E.curve(res[n][0].loc[P.start:end])["cagr"] for n in PLAN_NAMES}
    for c in (0, 2, 5, 10):
        ct[f"flat {c} bps"] = {n: E.curve(run(P, W[n], R, c)[0].loc[P.start:end])["cagr"] for n in PLAN_NAMES}
    lines += [pd.DataFrame(ct).to_string(float_format=lambda v: f"{v:6.1f}"), ""]
    if a.cost_model == "ibkr":
        fr = []
        for n in PLAN_NAMES:
            t = res[n][1]
            yrs = t.index.get_level_values(0).year
            bps = 1e4 * t["fee"] / t["invested"]
            fr.append(dict(plan=n, trades=len(t), avg_fee_usd=t["fee"].mean(), avg_fee_bps=bps.mean(),
                           first_year_bps=bps[yrs == yrs.min()].mean(), last_year_bps=bps[yrs == yrs.max()].mean(),
                           min_commission_pct=100 * (t["shares"] * 0.0035 < 0.35).mean(),
                           total_fees_usd=t["fee"].sum(), approx_prices_pct=100 * t["approx"].mean()))
        lines += ["IBKR FEES PER ROUND TRIP (buy MOC + sell OPG, all fees)",
                  pd.DataFrame(fr).set_index("plan").to_string(float_format=lambda v: f"{v:,.2f}"),
                  "  min_commission_pct = trades under 100 shares, where the USD 0.35 minimum commission applies;",
                  "  fees in bps fall as the account (and so the share count per trade) grows.", ""]

    spy_d = P.spy.reindex(P.dates).pct_change().fillna(0).loc[P.start:end]
    yt = pd.DataFrame({n: E.yearly(res[n][0].loc[P.start:end]) for n in PLAN_NAMES})
    yt["SPY buy & hold"] = E.yearly(spy_d)
    sb = E.curve(spy_d)
    eqs = {n: a.capital * (1 + res[n][0].loc[P.start:end]).prod() for n in PLAN_NAMES}
    lines += ["RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"),
              "Ending value of " + f"{a.capital:,.0f}: " + " | ".join(f"{n} {v:,.0f}" for n, v in eqs.items()),
              f"SPY buy & hold: CAGR {sb['cagr']:.1f}% | max DD {sb['max_dd']:.1f}% | Sharpe {sb['sharpe']:.2f}", ""]

    tr = res[PLAN_NAMES[2]][1]
    tr = tr[tr.index.get_level_values(0) >= P.start]
    top = tr.index.get_level_values(1).value_counts().head(15)
    lines += [f"G2 + refill: most-traded names ({len(tr)} trades): " + ", ".join(f"{t} {n}" for t, n in top.items()),
              "",
              "Columns: avg_bps = average net return per trade (ignores size) | t_trade = t-stat of that average |",
              "  cagr / max_dd / sharpe = portfolio (3 slots of 1/3, cash when empty) | expo_pct = capital in use |",
              "  vs_cur_bps_yr = extra return per year vs the current plan (100 = 1%/yr) | t_vs_cur = t-stat of the",
              "  nightly difference vs the current plan (|t| < 2 is easily noise)."]
    text = "\n".join(lines)
    print("\n" + text)

    os.makedirs(E.RESULTS, exist_ok=True)
    tag = f"{dt.date.today():%Y-%m-%d}" + ("_offline" if a.offline else "") + ("_noalpaca" if a.no_alpaca else "")
    out = os.path.join(E.RESULTS, f"g2_refill_full_test_{tag}.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    allt = []
    for n in PLAN_NAMES:
        t = res[n][1].reset_index()
        t.columns = ["date", "ticker"] + list(t.columns[2:])
        t = t[t["date"] >= P.start]
        t.insert(0, "plan", n)
        t["checked_at"] = [P.dec_source.at[d, s] for d, s in zip(t["date"], t["ticker"])]
        t["stop_replayed"] = [(d, s) in ah if ah else False for d, s in zip(t["date"], t["ticker"])]
        allt.append(t)
    pd.concat(allt).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    tb_main.to_csv(out.replace(".txt", "_summary.csv"), float_format="%.4f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv, _summary.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
