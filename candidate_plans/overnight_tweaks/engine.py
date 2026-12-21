"""
engine.py - shared backtest engine for the overnight top-green tweaks (candidate plans).

Every tweak is compared with the CURRENT plan (overnight_gap/live_picker.py, default --top 3):
  0. SPY above its 200-day SMA, else no trades that night
  1. drop stocks with 1-year beta vs SPY > 3, one share class per company, rank the S&P 500 by
     dollar volume (volume x close), take the top 3
  2. drop - no replacement - any of the 3 that is below its own SMA200, reports earnings on day t
     or the next trading day, or closed at/below its open (red)
  3. buy at the close (each = 1/3 of capital), sell at the next open
  4. 8% safety stop (see STOP MODEL)

Same data and definitions as overnight_gap/backtest_3ll_overnight.py (adjusted Yahoo daily bars
from cache_3ll_prices.pkl, rolling 252-day beta, official close/open fills, flat round-trip cost).

STOP MODEL (daily bars cannot see the after-hours path): if the next open is 8% or more below the
entry, the trade is counted at -8% minus 0.20% slippage. The real stop can also fire on a dip that
recovers by the open, which this cannot see, so only the 8% stop is modelled and it is the same for
every plan. Tighter stops need the minute-bar replay in overnight_gap/ah_exit.py.

Earnings (--earnings):
  yahoo : overnight_gap/earnings_cache.pkl via backtest_3ll_overnight.earnings_events (about 20 years
          of dates; downloads once if the cache is missing or older than a week)
  cache : cache/earnings_dates.pkl from enrich_html_v2 (only the last ~25 reports per stock, so it
          covers about 2021 onward; earlier nights cannot be filtered for earnings)
  auto  : yahoo if yfinance is installed, else cache (default)
The report always shows the full 10 years AND the "clean" window where earnings dates are known for
almost every stock; with --earnings yahoo both windows are clean.

A plan is a function  plan(P) -> weights  (DataFrame dates x tickers, 1/3 = one normal slot),
optionally returning (weights, returns) when it changes the exit. P is the Panel below.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OVN = os.path.join(ROOT, "overnight_gap")
sys.path.insert(0, OVN)

PRICE_CACHE = os.path.join(OVN, "cache_3ll_prices.pkl")
V2_EARNINGS = os.path.join(ROOT, "cache", "earnings_dates.pkl")
RESULTS = os.path.join(HERE, "results")

SHARE_CLASSES = {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA"}   # same as the backtest / live picker
NON_STOCKS = {"SPY", "^VIX", "BZ=F", "^TNX"}

TOP = 3
SLOT = 1.0 / TOP
RANK_MAX_BETA = 3.0
SMA = 200
COST_BPS = 2.0
STOP_PCT = 8.0
STOP_SLIP_PCT = 0.20


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_prices(refresh=False):
    if refresh or not os.path.exists(PRICE_CACHE):
        import backtest_3ll_overnight as bt
        bt.download(bt.sp500_tickers(), 10, PRICE_CACHE, refresh=True)
    return pd.read_pickle(PRICE_CACHE)["data"]


def _norm_ny(idx):
    idx = pd.to_datetime(idx)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return idx.normalize()


def load_earnings(tickers, source="auto"):
    """Returns ({ticker: set of dates}, {ticker: first date covered}, source used)."""
    if source == "auto":
        try:
            import yfinance  # noqa: F401
            source = "yahoo"
        except ImportError:
            source = "cache"
    if source == "yahoo":
        import backtest_3ll_overnight as bt
        ev = bt.earnings_events(tickers)
        dates = {t: set(_norm_ny(pd.DatetimeIndex(v))) for t, v in ev.items() if len(v)}
    else:
        raw = pd.read_pickle(V2_EARNINGS)
        dates = {}
        for t in tickers:
            v = raw.get(t)
            df = v[1] if isinstance(v, tuple) else v
            if df is not None and len(df):
                dates[t] = set(_norm_ny(df.index))
    first = {t: min(d) for t, d in dates.items() if d}
    return dates, first, source


# ----------------------------------------------------------------------------
# Panel: wide frames (dates x tickers)
# ----------------------------------------------------------------------------
class Panel:
    def __init__(self, earnings="auto", refresh=False):
        data = load_prices(refresh)
        tickers = sorted(t for t in data if t not in NON_STOCKS and not t.startswith("^") and not t.endswith("=F"))
        idx = data["SPY"].index
        f = lambda col: pd.DataFrame({t: data[t][col] for t in tickers}).reindex(idx)
        self.tickers = tickers
        self.dates = idx
        self.open, self.high, self.low, self.close, self.volume = (f(c) for c in ("Open", "High", "Low", "Close", "Volume"))
        o, h, l, c, v = self.open, self.high, self.low, self.close, self.volume

        spy = data["SPY"]["Close"]
        self.spy_ok = spy > spy.rolling(SMA).mean()                     # market filter (rule 0)
        spy_r = spy.pct_change()
        r = c.pct_change()
        mean_x, mean_m = r.rolling(252, min_periods=60).mean(), spy_r.rolling(252, min_periods=60).mean()
        cov = (r.mul(spy_r, axis=0)).rolling(252, min_periods=60).mean() - mean_x.mul(mean_m, axis=0)
        n = r.notna().astype(float).rolling(252, min_periods=60).sum()
        cov = cov * n / (n - 1)                                         # sample covariance, like pandas .cov
        self.beta = cov.div(spy_r.rolling(252, min_periods=60).var(), axis=0)

        self.dollar_vol = v * c
        self.rel_vol = v / v.rolling(20).mean().shift(1)
        self.above_sma = c > c.rolling(SMA).mean()
        self.green = c > o
        self.day_ret = c / c.shift(1) - 1
        self.range_pos = (c - l) / (h - l).replace(0, np.nan)          # 1 = closed at the high
        self.vol20 = r.rolling(20).std()

        self.next_open = o.shift(-1)
        self.next_low = l.shift(-1)
        self.next_close = c.shift(-1)
        self.ret = self.next_open / c - 1                                # the trade: close t -> open t+1
        nxt = pd.Series(idx, index=idx).shift(-1)
        self.exit_date = nxt
        self.days_held = (nxt - pd.Series(idx, index=idx)).dt.days      # 1 = weeknight, 3 = weekend
        self.weekday = pd.Series(idx.weekday, index=idx)

        # earnings on day t or on the next trading day -> earnings night
        self.earn_dates, first, self.earn_source = load_earnings(tickers, earnings)
        E = pd.DataFrame(False, index=idx, columns=tickers)
        pos = {d: i for i, d in enumerate(idx)}
        for t, ds in self.earn_dates.items():
            if t not in E:
                continue
            col = E.columns.get_loc(t)
            for d in ds:
                i = pos.get(d)
                if i is not None:
                    E.iat[i, col] = True
                    if i > 0:
                        E.iat[i - 1, col] = True
        self.earnings = E
        # clean window: earnings dates known for (almost) every stock that has prices
        starts = [max(first.get(t, idx[-1]), c[t].first_valid_index() or idx[-1]) for t in tickers]
        cs = pd.Series(starts).quantile(0.95)
        self.clean_start = idx[idx >= cs][0] + pd.offsets.MonthBegin(0) if (idx >= cs).any() else idx[-1]
        self.clean_start = idx[idx >= self.clean_start][0]
        self.start = idx[SMA + 60]                                       # SMA200 and beta warmed up

    # ---- ranking helpers -------------------------------------------------
    def eligible(self, max_beta=RANK_MAX_BETA):
        """Stocks that can be ranked: beta known and <= max_beta, one share class per company."""
        ok = (self.beta <= max_beta) & self.dollar_vol.notna() & self.ret.notna()
        for sec, main in SHARE_CLASSES.items():       # keep the more-traded class (before ranking)
            if sec in ok and main in ok:
                a, b = ok[sec].copy(), ok[main].copy()
                sec_wins = self.dollar_vol[sec] > self.dollar_vol[main]
                ok[sec] = a & (sec_wins | ~b)
                ok[main] = b & (~sec_wins | ~a)
        return ok

    def rank(self, key, mask):
        """1 = largest key among `mask` stocks each day; NaN outside the mask."""
        return key.where(mask).rank(axis=1, ascending=False, method="first")

    def filters(self):
        """Rule 2 checks (True = passes): own SMA200, no earnings tonight/tomorrow, green candle."""
        return self.above_sma & ~self.earnings & self.green

    def market(self):
        return pd.DataFrame(np.repeat(self.spy_ok.values[:, None], len(self.tickers), axis=1),
                            index=self.dates, columns=self.tickers)


# ----------------------------------------------------------------------------
# Plans
# ----------------------------------------------------------------------------
def current_plan(P, top=TOP, extra_pass=None):
    """The live plan. extra_pass: an additional check applied with the others (no replacement)."""
    rk = P.rank(P.dollar_vol, P.eligible())
    pick = (rk <= top) & P.filters() & P.market()
    if extra_pass is not None:
        pick &= extra_pass
    return pick.astype(float) * (1.0 / top)


def apply_stop(ret, stop_pct=STOP_PCT):
    if not stop_pct:
        return ret
    floor = -stop_pct / 100 - STOP_SLIP_PCT / 100
    return ret.where(ret > -stop_pct / 100, floor)


def run_plan(P, plan, stop_pct=STOP_PCT, cost_bps=COST_BPS):
    out = plan(P)
    W, R = out if isinstance(out, tuple) else (out, P.ret)
    R = apply_stop(R, stop_pct) if R is P.ret else R
    W = W.fillna(0.0)
    net = R - cost_bps / 1e4
    daily = (W * net.fillna(0)).sum(axis=1)
    trades = W.stack()
    trades = trades[trades > 0]
    tr = pd.DataFrame({"weight": trades,
                       "ret": R.stack().reindex(trades.index),
                       "net": net.stack().reindex(trades.index)})
    tr.index.names = ["date", "ticker"]
    return daily, tr, W.sum(axis=1)


# ----------------------------------------------------------------------------
# Stats and report
# ----------------------------------------------------------------------------
def curve(daily):
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 252
    sd = daily.std()
    return dict(cagr=100 * (eq.iloc[-1] ** (1 / yrs) - 1), max_dd=100 * (eq / eq.cummax() - 1).min(),
                sharpe=daily.mean() / sd * math.sqrt(252) if sd > 0 else np.nan)


def summarize(name, daily, tr, expo, base_daily, start, end=None):
    sl = slice(start, end)
    d, b = daily.loc[sl], base_daily.loc[sl]
    td = tr.index.get_level_values(0)
    t = tr[(td >= start) & (td <= end)] if end is not None else tr[td >= start]
    r = t["net"]
    sd = r.std()
    diff = d - b
    dsd = diff.std()
    row = dict(plan=name, trades=len(r), win_pct=100 * (r > 0).mean() if len(r) else np.nan,
               avg_bps=1e4 * r.mean() if len(r) else np.nan,
               t_trade=r.mean() / (sd / math.sqrt(len(r))) if len(r) > 1 and sd > 0 else np.nan,
               worst_pct=100 * r.min() if len(r) else np.nan,
               **curve(d), expo_pct=100 * expo.loc[sl].mean(),
               vs_cur_bps_yr=1e4 * diff.mean() * 252,
               t_vs_cur=diff.mean() / (dsd / math.sqrt(len(diff))) if dsd > 0 else np.nan)
    return row


def yearly(daily):
    return daily.groupby(daily.index.year).apply(lambda x: (1 + x).prod() - 1) * 100


def compare(P, plans, title, stop_pct=STOP_PCT, cost_bps=COST_BPS, out_name=None, extra_text=""):
    """plans: {name: plan function}. The current plan is always added first."""
    allp = {"CURRENT plan (top 3 green)": current_plan}
    allp.update(plans)
    res = {n: run_plan(P, f, stop_pct, cost_bps) for n, f in allp.items()}
    base = res["CURRENT plan (top 3 green)"][0]
    end = P.dates[-2]                                     # last night with a known next open

    lines = [f"{title}", "=" * len(title), "",
             f"Data: {len(P.tickers)} S&P 500 stocks (today's members - survivorship bias), "
             f"{P.start:%Y-%m-%d} -> {end:%Y-%m-%d}, official close/open fills, cost {cost_bps:g} bps round trip,",
             f"      {stop_pct:g}% stop modelled on the next open (-{stop_pct:g}% - {STOP_SLIP_PCT:g}% slippage). "
             f"Earnings source: {P.earn_source}.", ""]
    if extra_text:
        lines += [extra_text, ""]
    windows = [("FULL 10 YEARS", P.start)]
    if P.clean_start > P.start + pd.Timedelta(days=30):
        windows.append((f"CLEAN WINDOW {P.clean_start:%Y-%m-%d} -> (earnings dates known for ~all stocks)",
                        P.clean_start))
    else:
        windows[0] = ("FULL 10 YEARS (earnings dates known throughout)", P.start)
    fmt = {"win_pct": "{:.1f}", "avg_bps": "{:.1f}", "t_trade": "{:.2f}", "worst_pct": "{:.1f}",
           "cagr": "{:.1f}", "max_dd": "{:.1f}", "sharpe": "{:.2f}", "expo_pct": "{:.0f}",
           "vs_cur_bps_yr": "{:+.0f}", "t_vs_cur": "{:+.2f}"}
    tables = {}
    for wname, ws in windows:
        rows = [summarize(n, d, tr, ex, base, ws, end) for n, (d, tr, ex) in res.items()]
        tb = pd.DataFrame(rows).set_index("plan")
        tables[wname] = tb
        show = tb.copy()
        for c, f in fmt.items():
            show[c] = show[c].map(lambda v, f=f: "" if pd.isna(v) else f.format(v))
        show.loc[show.index[0], ["vs_cur_bps_yr", "t_vs_cur"]] = "-"
        lines += [wname, show.to_string(), ""]
    lines += ["Columns: avg_bps = average net return per trade (ignores position size) | t_trade = t-stat of the per-trade mean |",
              "  cagr / max_dd / sharpe = portfolio (3 slots of 1/3, cash when empty) | expo_pct = average capital in use |",
              "  vs_cur_bps_yr = extra portfolio return per year vs the current plan (bps; 100 = 1%/yr) |",
              "  t_vs_cur = t-stat of the nightly difference vs the current plan: |t| < 2 is easily noise.", ""]
    yt = pd.DataFrame({n: yearly(d.loc[P.start:end]) for n, (d, _, _) in res.items()}).T
    lines += ["PORTFOLIO RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]
    text = "\n".join(lines)
    print(text)
    if out_name:
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, f"{out_name}.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        for wname, tb in tables.items():
            tag = "full" if wname.startswith("FULL") else "clean"
            tb.to_csv(os.path.join(RESULTS, f"{out_name}_{tag}.csv"), float_format="%.4f")
        print(f"\nWritten: candidate_plans/overnight_tweaks/results/{out_name}.txt (+ CSV)")
    return tables, res


def cli(desc):
    import argparse
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--earnings", choices=["auto", "yahoo", "cache"], default="auto")
    ap.add_argument("--cost-bps", type=float, default=COST_BPS)
    ap.add_argument("--stop-pct", type=float, default=STOP_PCT, help="0 = no stop")
    ap.add_argument("--refresh", action="store_true", help="re-download prices (needs Yahoo)")
    return ap
