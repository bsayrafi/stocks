#!/usr/bin/env python3
"""
backtest_3ll_overnight.py

Plan under test
  Signal : 3 bars in a row (--signal):
             lowerlows  Low[t] < Low[t-1] < Low[t-2] < Low[t-3]   (default)
             red        Close < Open on each of the 3 bars
             down       Close < previous Close on each of the 3 bars
             topvol     each day, the --top stocks with the most shares traded
             topdvol    ... the most dollars traded (shares x close)
             toprvol    ... the highest volume vs their own 20-day average
  Entry  : buy at the close of day t
  Exit   : sell at the open of day t+1   (one night, ~17.5 h of exposure)

What it reports
  1. Per-trade stats for several variants, next to a CONTROL that buys every
     close and sells every next open. The control matters: overnight returns on
     US stocks are positive on their own, so the 3-lower-lows rule only adds
     something if it beats "every night".
  2. A simple portfolio: fixed slots (default 5), each = 1/5 of equity; if more
     stocks qualify than slots, take the ones that fell most over the 3 days.
  3. Year-by-year portfolio returns, so you can see whether the edge is steady
     or comes from one or two years (e.g. 2020, 2022).
  4. --today: which stocks qualify on the latest bar (run ~15:45 ET so a
     market-on-close order is still possible; today's low can still change
     in the last minutes).

Prices are split/dividend adjusted (auto_adjust=True), so the overnight return
includes the dividend on ex-dates, as it would for a real holder.

Caveats the numbers do NOT fix
  - Survivorship bias: the S&P 500 list is today's members.
  - Fills: assumes you get the official close and open (MOC / MOO orders).
    Costs are a flat round-trip figure (--cost-bps); try 5, 10, 20.
  - Earnings nights: use --skip-earnings (slow; queries each ticker).

Rows "+ SPY up day": only buy when SPY closed above its previous close that
day. "CONTROL: SPY up day" is every stock on those nights, the baseline for it.

Extra rows "+ lower vol": volume on each of the signal bars is below the
previous day's volume (selling drying up).

Usage
  python backtest_3ll_overnight.py                      # S&P 500, 10 years
  python backtest_3ll_overnight.py --tickers SPY,QQQ    # index ETFs only
  python backtest_3ll_overnight.py --years 15 --slots 10 --cost-bps 10
  python backtest_3ll_overnight.py --skip-earnings
  python backtest_3ll_overnight.py --today
  python backtest_3ll_overnight.py --signal topdvol --top 5 --cost-bps 2 --skip-earnings --green --max-beta 3
"""
import argparse
import math
import os
import sys
from io import StringIO

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                     # event_calendar.py lives next to this file


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
SP500_TABLE = os.path.join(HERE, "sp500_table.csv")


def sp500_table(max_age_days=7):
    """Symbol + GICS sector / sub-industry from Wikipedia, cached for a week."""
    import time as _t
    if os.path.exists(SP500_TABLE) and _t.time() - os.path.getmtime(SP500_TABLE) < max_age_days * 86400:
        return pd.read_csv(SP500_TABLE)
    import requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    t = pd.read_html(StringIO(html))[0]
    t = pd.DataFrame({"symbol": t["Symbol"].astype(str).str.replace(".", "-", regex=False),
                      "sector": t["GICS Sector"], "sub_industry": t["GICS Sub-Industry"]})
    t.to_csv(SP500_TABLE, index=False)
    return t


# S&P 500 companies with two share classes in the index -> one company. When both rank,
# only the more-traded class counts (the other is removed BEFORE ranking, so the next stock moves up).
SHARE_CLASSES = {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA"}


def company(ticker):
    return SHARE_CLASSES.get(ticker, ticker)


def sp500_tickers():
    return sorted(sp500_table()["symbol"].tolist())


def sub_industries():
    try:
        t = sp500_table()
        return dict(zip(t["symbol"], t["sub_industry"]))
    except Exception as e:
        print(f"  (no sub-industry data: {e})")
        return {}


def load_universe(args):
    if args.tickers:
        return [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if args.tickers_file:
        with open(args.tickers_file) as f:
            return [ln.strip().upper() for ln in f if ln.strip() and not ln.startswith("#")]
    return sp500_tickers()


def _is_index(t):
    return t.startswith("^") or t.endswith("=F")


def download(tickers, years, cache_path, refresh=False):
    """Return {ticker: DataFrame[Open, High, Low, Close]} (adjusted)."""
    import yfinance as yf

    want = sorted(set(tickers) | {"SPY", "^VIX", "BZ=F", "^TNX"})    # + Brent oil, 10-year yield
    if cache_path and os.path.exists(cache_path) and not refresh:
        cached = pd.read_pickle(cache_path)
        has_vol = all("Volume" in df.columns for t, df in cached["data"].items() if not _is_index(t))
        if cached.get("years") == years and set(want) <= set(cached["data"]) and has_vol:
            print(f"Using cached prices: {cache_path}")
            return {t: cached["data"][t] for t in want}

    print(f"Downloading {len(want)} tickers, {years}y daily from Yahoo ...")
    raw = yf.download(want, period=f"{years}y", interval="1d", auto_adjust=True,
                      group_by="ticker", threads=True, progress=False)
    out = {}
    for t in want:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            if _is_index(t):                          # VIX, 10y yield, oil futures: no stock volume
                df = df[["Open", "High", "Low", "Close"]].dropna()
            else:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df = df[df["Volume"] > 0]
            if len(df) > 250:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                out[t] = df
        except KeyError:
            pass
    missing = set(want) - set(out)
    if missing:
        print(f"  no/short data for {len(missing)}: {', '.join(sorted(missing)[:15])}"
              + (" ..." if len(missing) > 15 else ""))
    if cache_path and "SPY" in out and len(out) >= 50:   # never overwrite a good cache with a failed download
        pd.to_pickle({"years": years, "data": out}, cache_path)
    return out


EARNINGS_CACHE = os.path.join(HERE, "earnings_cache.pkl")


def earnings_events(tickers, refresh=False, max_age_days=7):
    """{ticker: [Timestamp (New York time, naive)]} from Yahoo, cached for a week.
    The time tells before-open (morning) from after-close (afternoon); 00:00 = unknown."""
    import time as _t
    cache = {}
    if os.path.exists(EARNINGS_CACHE) and not refresh:
        c = pd.read_pickle(EARNINGS_CACHE)
        if _t.time() - c.get("saved", 0) < max_age_days * 86400:
            cache = c["events"]
    todo = [t for t in tickers if t not in cache]
    if todo:
        import yfinance as yf
        print(f"Fetching earnings dates for {len(todo)} tickers (cached afterwards) ...")
        for i, t in enumerate(todo, 1):
            try:
                ed = yf.Ticker(t).get_earnings_dates(limit=80)
                idx = pd.to_datetime(ed.index) if ed is not None else pd.DatetimeIndex([])
                if getattr(idx, "tz", None) is not None:
                    idx = idx.tz_convert("America/New_York").tz_localize(None)
                cache[t] = list(idx)
            except Exception:
                cache[t] = []
            if i % 50 == 0:
                print(f"  earnings dates {i}/{len(todo)}")
        pd.to_pickle({"saved": _t.time(), "events": cache}, EARNINGS_CACHE)
    return {t: cache.get(t, []) for t in tickers}


def earnings_dates(tickers, refresh=False):
    """{ticker: set of dates} - earnings on day t or t+1 makes night t an earnings night."""
    ev = earnings_events(tickers, refresh)
    return {t: {pd.Timestamp(x).normalize() for x in v} for t, v in ev.items()}


# ----------------------------------------------------------------------------
# Events: macro calendar, S&P rebalance, peer earnings, oil and 10-year yield
# ----------------------------------------------------------------------------
EVENT_FLAGS = {   # name: (description, tradable = known at ~15:40 on the buy day)
    "fomc":       ("FOMC decision day (statement 2 pm)", True),
    "jobs":       ("jobs report at 8:30 next morning", True),
    "cpi":        ("CPI at 8:30 next morning", True),
    "macro":      ("any of FOMC / jobs / CPI", True),
    "rebal":      ("S&P rebalance announcement after the close", True),
    "peer":       ("a big same-industry peer reports tonight / before the open", True),
    "oil_day":    ("Brent oil up >= 3% on the buy day", True),
    "yield_day":  ("10-year yield up >= 10 bp on the buy day", True),
    "oil_next":   ("Brent oil up >= 3% the NEXT day (hindsight)", False),
    "yield_next": ("10-year yield up >= 10 bp the NEXT day (hindsight)", False),
}


def add_event_flags(nights, data, earn_events=None, subind=None, big_n=100):
    import event_calendar as ec
    d = nights["date"].dt.date
    x = nights["exit_date"].dt.date
    nights["fomc"] = d.isin(ec.FOMC)
    nights["jobs"] = x.isin(ec.JOBS)
    nights["cpi"] = x.isin(ec.CPI)
    nights["macro"] = nights["fomc"] | nights["jobs"] | nights["cpi"]
    nights["rebal"] = d.map(ec.is_rebalance_announcement).astype(bool)

    def by_date(series):
        return nights["date"].map(series).astype(float)
    if "BZ=F" in data:
        oil = data["BZ=F"]["Close"]
        chg = oil.pct_change()
        nights["oil_pct"] = 100 * by_date(chg)
        nights["oil_day"] = by_date(chg) >= 0.03
        nights["oil_next"] = by_date(chg.shift(-1)) >= 0.03
    if "^TNX" in data:
        y = data["^TNX"]["Close"]
        if y.median() > 20:                          # some feeds quote the yield x10
            y = y / 10
        dy = y.diff() * 100                          # basis points
        nights["yield_bp"] = by_date(dy)
        nights["yield_day"] = by_date(dy) >= 10
        nights["yield_next"] = by_date(dy.shift(-1)) >= 10
    for c in ("oil_day", "oil_next", "yield_day", "yield_next"):
        if c in nights:
            nights[c] = nights[c].fillna(False).astype(bool)

    nights["peer"] = False
    nights["peer_names"] = ""
    if earn_events and subind:
        big = set(nights.groupby("ticker")["dollar_vol"].median().nlargest(big_n).index)
        amc, bmo = {}, {}                            # (sub_industry, date) -> tickers
        for t, evs in earn_events.items():
            s = subind.get(t)
            if t not in big or not s:
                continue
            for e in evs:
                e = pd.Timestamp(e)
                day = e.date()
                if e.hour == 0:                      # time unknown: count it for both nights
                    amc.setdefault((s, day), set()).add(t)
                    bmo.setdefault((s, day), set()).add(t)
                elif e.hour >= 12:
                    amc.setdefault((s, day), set()).add(t)
                else:
                    bmo.setdefault((s, day), set()).add(t)
        rows = nights.index[nights["lower_lows"]]
        flag, names = [], []
        for i in rows:
            t, s = nights.at[i, "ticker"], subind.get(nights.at[i, "ticker"])
            p = (amc.get((s, d[i]), set()) | bmo.get((s, x[i]), set())) - {t}
            flag.append(bool(p))
            names.append(" ".join(sorted(p)))
        nights.loc[rows, "peer"] = flag
        nights.loc[rows, "peer_names"] = names
    return nights


def event_report(nights, plan_mask, all_dates, slots, cost_bps):
    """How the plan's trades did on each kind of event night, and what skipping them would do."""
    plan = nights[plan_mask].copy()
    if plan.empty:
        return
    plan["bps"] = plan["ret"] * 1e4
    worst = set(plan.nsmallest(50, "bps").index)
    base_daily, _ = portfolio(plan, all_dates, slots)
    base = curve_stats(base_daily)
    print("\nEVENT NIGHTS - the plan's trades ('+ both' row), gross bps per trade")
    print(f"  all trades: {len(plan)} | avg {plan['bps'].mean():.1f} bps | win {100 * (plan['bps'] > 0).mean():.1f}% "
          f"| portfolio CAGR {base['cagr_pct']:.1f}% DD {base['max_dd_pct']:.1f}% Sharpe {base['sharpe']:.2f}")
    hdr = (f"  {'event':11} {'trades':>6} {'avg':>7} {'win%':>6} {'worst%':>7} {'others avg':>10} "
           f"{'t':>6} {'in worst50':>10}   skip it -> CAGR / DD / Sharpe")
    print(hdr)
    for name, (desc, tradable) in EVENT_FLAGS.items():
        if name not in plan:
            continue
        f = plan[name].astype(bool)
        if f.sum() == 0:
            print(f"  {name:11} {0:>6}   (none)   {desc}")
            continue
        on, off = plan.loc[f, "bps"], plan.loc[~f, "bps"]
        se = np.sqrt(on.var() / len(on) + off.var() / len(off)) if len(on) > 1 else np.nan
        t = (on.mean() - off.mean()) / se if se and se == se else np.nan
        skip = ""
        if tradable:
            d2, _ = portfolio(plan[~f], all_dates, slots)
            c2 = curve_stats(d2)
            skip = f"{c2['cagr_pct']:5.1f}% / {c2['max_dd_pct']:6.1f}% / {c2['sharpe']:.2f}"
        else:
            skip = "(hindsight - not a usable rule)"
        print(f"  {name:11} {len(on):>6} {on.mean():>7.1f} {100 * (on > 0).mean():>6.1f} {on.min() / 100:>7.1f} "
              f"{off.mean():>10.1f} {t:>6.2f} {len(worst & set(on.index)):>10}   {skip}   [{desc}]")
    print("  t = difference vs other nights in standard errors; |t| < 2 is easily noise.")


# ----------------------------------------------------------------------------
# Signals and trades
# ----------------------------------------------------------------------------
SIGNAL_NAMES = {"lowerlows": "LL", "red": "RED", "down": "DOWN",
                "topvol": "TOPVOL", "topdvol": "TOPDVOL", "toprvol": "TOPRVOL"}
# Cross-sectional signals: each day pick the top --top stocks by this column
RANK_COLS = {"topvol": "volume", "topdvol": "dollar_vol", "toprvol": "rel_vol"}


def signal_series(df, kind, n):
    """True on day t when the last n bars all meet the condition.
    lowerlows: Low < previous Low | red: Close < Open | down: Close < previous Close"""
    o, l, c = df["Open"], df["Low"], df["Close"]
    sig = pd.Series(True, index=df.index)
    if kind in RANK_COLS:          # ranked across stocks later, in build_nights
        return sig
    for k in range(n):
        if kind == "lowerlows":
            cond = l.shift(k) < l.shift(k + 1)
        elif kind == "red":
            cond = c.shift(k) < o.shift(k)
        elif kind == "down":
            cond = c.shift(k) < c.shift(k + 1)
        else:
            raise ValueError(kind)
        sig &= cond
    return sig


def rolling_beta(close, spy_ret, window=252):
    """Beta vs SPY from daily returns over the last `window` days (known at day t's close)."""
    r = close.pct_change()
    m = spy_ret.reindex(close.index)
    return r.rolling(window, min_periods=60).cov(m) / m.rolling(window, min_periods=60).var()


def nights_for_ticker(ticker, df, n_lows, sma_len, kind="lowerlows", spy_ret=None):
    """One row per night (close t -> open t+1) with the signal flags."""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    lower_lows = signal_series(df, kind, n_lows)
    v = df["Volume"]
    lower_vol = pd.Series(True, index=df.index)
    for k in range(n_lows):                      # each signal bar on less volume than the day before
        lower_vol &= v.shift(k) < v.shift(k + 1)

    nights = pd.DataFrame({
        "ticker": ticker,
        "date": df.index,
        "exit_date": pd.Series(df.index, index=df.index).shift(-1),
        "close": c,
        "next_open": o.shift(-1),
        "lower_lows": lower_lows,
        "lower_vol": lower_vol,
        "above_sma": c > c.rolling(sma_len).mean(),
        "drop_pct": (c / c.shift(n_lows) - 1) * 100,
        "day_ret": c / c.shift(1) - 1,
        "green": c > o,                              # close above the day's open
        "beta": rolling_beta(c, spy_ret) if spy_ret is not None else np.nan,
        "volume": v,
        "dollar_vol": v * c,
        "rel_vol": v / v.rolling(20).mean().shift(1),
    })
    nights["rank_key"] = nights["drop_pct"]          # portfolio: deepest drop first
    nights["ret"] = nights["next_open"] / nights["close"] - 1
    return nights.dropna(subset=["ret", "drop_pct"]).reset_index(drop=True)


def build_nights(data, tickers, n_lows, sma_len, kind="lowerlows", top=1, rank_max_beta=None, skip=0):
    spy = data["SPY"]["Close"]
    spy_up = (spy > spy.rolling(sma_len).mean()).rename("spy_above_sma")
    spy_day_up = (spy > spy.shift(1)).rename("spy_up_day")         # S&P 500 rose on day t
    spy_ret = spy.pct_change()
    frames = [nights_for_ticker(t, data[t], n_lows, sma_len, kind, spy_ret) for t in tickers if t in data]
    nights = pd.concat(frames, ignore_index=True)
    nights = nights.merge(spy_up, left_on="date", right_index=True, how="left")
    nights["spy_above_sma"] = nights["spy_above_sma"].fillna(False).astype(bool)
    nights = nights.merge(spy_day_up, left_on="date", right_index=True, how="left")
    nights["spy_up_day"] = nights["spy_up_day"].fillna(False).astype(bool)
    if "^VIX" in data:                            # VIX close on day t
        nights = nights.merge(data["^VIX"]["Close"].rename("vix"), left_on="date",
                              right_index=True, how="left")
    else:
        nights["vix"] = np.nan
    if kind in RANK_COLS:
        col = RANK_COLS[kind]
        nights = nights.dropna(subset=[col]).reset_index(drop=True)
        elig = nights["beta"] <= rank_max_beta if rank_max_beta is not None else pd.Series(True, index=nights.index)
        co = nights["ticker"].map(company)                          # one share class per company
        order = nights[elig].sort_values(col, ascending=False)
        dup = order.assign(co=co[order.index]).duplicated(["date", "co"])
        elig &= ~dup.reindex(nights.index, fill_value=False)
        rank = nights[elig].groupby("date")[col].rank(ascending=False, method="first")
        r = rank.reindex(nights.index)
        nights["lower_lows"] = (r > skip) & (r <= skip + top)    # ranks skip+1..skip+top; ineligible: NaN -> False
        nights["rank_key"] = -nights[col]             # portfolio: highest first
    return nights


def variants(n, label="3LL", cross=False):
    ll = n["lower_lows"]
    v = {
        "CONTROL: every night": pd.Series(True, index=n.index),
        "CONTROL: SPY up day": n["spy_up_day"],
        label: ll,
        f"{label} + SPY up day": ll & n["spy_up_day"],
        f"{label} + stock>SMA200": ll & n["above_sma"],
        f"{label} + SPY>SMA200": ll & n["spy_above_sma"],
        f"{label} + both": ll & n["above_sma"] & n["spy_above_sma"],
        f"{label} + lower vol": ll & n["lower_vol"],
        f"{label} + lower vol + both": ll & n["lower_vol"] & n["above_sma"] & n["spy_above_sma"],
        f"{label} + up day": ll & (n["day_ret"] > 0),
        f"{label} + down day": ll & (n["day_ret"] < 0),
        f"{label} + SPY up day + both": ll & n["spy_up_day"] & n["above_sma"] & n["spy_above_sma"],
    }
    if n["vix"].notna().any():                     # VIX buckets, on top of both 200-day filters
        both = ll & n["above_sma"] & n["spy_above_sma"]
        for lo, hi in [(0, 15), (15, 20), (20, 25), (25, 999)]:
            name = f"VIX>={lo}" if hi == 999 else f"VIX {lo}-{hi}"
            v[f"{label} + both + {name}"] = both & (n["vix"] >= lo) & (n["vix"] < hi)
        v[f"{label} + both + VIX>=15"] = both & (n["vix"] >= 15)
    if cross:      # falling volume doesn't fit a "most traded" pick
        v = {k: m for k, m in v.items() if "lower vol" not in k}
    return v


# ----------------------------------------------------------------------------
# Stats
# ----------------------------------------------------------------------------
def trade_stats(r):
    """r: net returns per trade (fraction)."""
    if len(r) == 0:
        return dict(trades=0)
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    return dict(
        trades=len(r),
        win_pct=100 * (r > 0).mean(),
        avg_bps=1e4 * r.mean(),
        med_bps=1e4 * r.median(),
        pf=wins / losses if losses > 0 else np.inf,
        t_stat=r.mean() / (sd / math.sqrt(len(r))) if sd and sd > 0 else np.nan,
        worst_pct=100 * r.min(),
    )


def portfolio(sel, all_dates, slots):
    """Fixed slots: each slot = 1/slots of equity; empty slots sit in cash."""
    picked = (sel.sort_values(["date", "rank_key"])       # best-ranked first
                 .groupby("date").head(slots))
    daily = picked.groupby("date")["net"].sum() / slots
    daily = daily.reindex(all_dates, fill_value=0.0)
    exposure = picked.groupby("date").size().reindex(all_dates, fill_value=0) / slots
    return daily, exposure.mean()


def curve_stats(daily):
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    sharpe = daily.mean() / daily.std() * math.sqrt(252) if daily.std() > 0 else np.nan
    return dict(cagr_pct=100 * cagr, max_dd_pct=100 * dd, sharpe=sharpe, total_x=eq.iloc[-1])


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", help="comma list, e.g. SPY,QQQ (default: S&P 500)")
    ap.add_argument("--tickers-file", help="one ticker per line")
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--signal", choices=list(SIGNAL_NAMES), default="lowerlows",
                    help="lowerlows (default) | red: close<open | down: close<previous close")
    ap.add_argument("--lows", type=int, default=3, help="number of bars in a row (default 3)")
    ap.add_argument("--sma", type=int, default=200)
    ap.add_argument("--slots", type=int, help="max positions per night (default 5; = --top for top* signals)")
    ap.add_argument("--top", type=int, default=1, help="top* signals: how many stocks per day (default 1)")
    ap.add_argument("--skip", type=int, default=0,
                    help="top* signals: skip the first N ranks, e.g. --top 5 --skip 5 trades ranks 6-10")
    ap.add_argument("--max-beta", type=float,
                    help="only buy if the stock's 1-year beta vs SPY is <= this (applied after ranking; no replacement)")
    ap.add_argument("--rank-max-beta", type=float,
                    help="top* signals: rank only stocks with beta <= this (removed BEFORE ranking, so the next "
                         "stock moves up into the top N)")
    ap.add_argument("--green", action="store_true",
                    help="only buy if the stock closed above its open that day (applied after ranking; no replacement)")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="round-trip cost per trade, bps")
    ap.add_argument("--skip-earnings", action="store_true", help="drop earnings nights (first run slow; cached)")
    ap.add_argument("--event-report", action="store_true",
                    help="table: how the plan did on FOMC / jobs / CPI / rebalance / peer-earnings / oil / yield nights")
    ap.add_argument("--skip-events", default="",
                    help="comma list of event nights to skip: fomc,jobs,cpi,macro,rebal,peer,oil_day,yield_day")
    ap.add_argument("--refresh-earnings", action="store_true", help="re-download earnings dates")
    ap.add_argument("--today", action="store_true", help="list stocks qualifying on the latest bar")
    ap.add_argument("--cache", default=os.path.join(HERE, "cache_3ll_prices.pkl"))
    ap.add_argument("--refresh", action="store_true", help="ignore the price cache")
    ap.add_argument("--out", help="trades CSV (default: trades_<signal>_overnight.csv here)")
    args = ap.parse_args()
    cross = args.signal in RANK_COLS
    label = f"{SIGNAL_NAMES[args.signal]}{args.top}" if cross else f"{args.lows}{SIGNAL_NAMES[args.signal]}"
    if cross and args.skip:
        label = f"{SIGNAL_NAMES[args.signal]}{args.skip + 1}-{args.skip + args.top}"
    if args.green:
        label += "-G"
    if args.max_beta is not None:
        label += f"-B{args.max_beta:g}"
    if args.rank_max_beta is not None:
        label += f"-RB{args.rank_max_beta:g}"
    if args.slots is None:
        args.slots = args.top if cross else 5
    if not args.out:
        args.out = os.path.join(HERE, f"trades_{args.signal}_overnight.csv")

    tickers = load_universe(args)
    data = download(tickers, args.years, None if args.today else args.cache,
                    refresh=args.refresh or args.today)
    tickers = [t for t in tickers if t in data]

    if args.today:
        return show_today(data, tickers, args)

    nights = build_nights(data, tickers, args.lows, args.sma, args.signal, args.top, args.rank_max_beta, args.skip)
    if args.green:                               # green-candle rule: no replacement by lower ranks
        nights["lower_lows"] &= nights["green"]
    if args.max_beta is not None:                # beta cap (unknown beta = skip)
        nights["lower_lows"] &= nights["beta"] <= args.max_beta

    skip_events = [e.strip() for e in args.skip_events.split(",") if e.strip()]
    bad = [e for e in skip_events if e not in EVENT_FLAGS or not EVENT_FLAGS[e][1]]
    if bad:
        raise SystemExit(f"--skip-events: unknown or hindsight-only: {bad}")
    earn_ev = None
    if args.skip_earnings or args.event_report or "peer" in skip_events:
        earn_ev = earnings_events(tickers, refresh=args.refresh_earnings)
    if args.event_report or skip_events:
        nights = add_event_flags(nights, data, earn_ev, sub_industries() if earn_ev else None)
        for e in skip_events:
            nights["lower_lows"] &= ~nights[e]
            label += f"-x{e}"

    if args.skip_earnings:
        ed = {t: {pd.Timestamp(x).normalize() for x in v} for t, v in earn_ev.items()}
        flag = [(d in ed.get(t, ())) or (x in ed.get(t, ()))
                for t, d, x in zip(nights["ticker"], nights["date"], nights["exit_date"])]
        nights["earnings_night"] = flag
        n_before = len(nights)
        nights = nights[~nights["earnings_night"]].reset_index(drop=True)
        print(f"  removed {n_before - len(nights):,} earnings nights")

    nights["net"] = nights["ret"] - args.cost_bps / 1e4
    all_dates = data["SPY"].index[(data["SPY"].index >= nights["date"].min())
                                  & (data["SPY"].index <= nights["date"].max())]

    print()
    print(f"Universe: {len(tickers)} tickers | {nights['date'].min():%Y-%m-%d} -> "
          f"{nights['date'].max():%Y-%m-%d} | signal={label} ({args.signal}) | cost={args.cost_bps:g} bps round trip")
    print("Note: today's index members only (survivorship bias); fills at official close/open.\n")

    rows, yearly = [], {}
    for name, mask in variants(nights, label, cross).items():
        sel = nights[mask]
        ts = trade_stats(sel["net"])
        ts["gross_bps"] = 1e4 * sel["ret"].mean() if len(sel) else np.nan
        if name.startswith("CONTROL"):
            ts.update(cagr_pct=np.nan, max_dd_pct=np.nan, sharpe=np.nan, exposure_pct=np.nan)
        else:
            daily, expo = portfolio(sel, all_dates, args.slots)
            ts.update(curve_stats(daily), exposure_pct=100 * expo)
            yearly[name] = (daily.groupby(daily.index.year).apply(lambda x: (1 + x).prod() - 1) * 100)
        rows.append(pd.Series(ts, name=name))

    table = pd.DataFrame(rows)
    table["trades"] = table["trades"].astype(int)
    cols = ["trades", "win_pct", "gross_bps", "avg_bps", "med_bps", "pf", "t_stat", "worst_pct",
            "cagr_pct", "max_dd_pct", "sharpe", "exposure_pct"]
    pd.set_option("display.width", 200)
    print("PER TRADE (bps = 0.01%)  and  PORTFOLIO "
          f"({args.slots} slots, {'highest ' + RANK_COLS[args.signal] if cross else 'deepest 3-day drop'} first)")
    print(table[cols].to_string(float_format=lambda v: f"{v:,.2f}"))

    spy = data["SPY"]["Close"].reindex(all_dates)
    spy_daily = spy.pct_change().fillna(0)
    sb = curve_stats(spy_daily)
    print(f"\nSPY buy & hold, same period: CAGR {sb['cagr_pct']:.1f}% | max DD {sb['max_dd_pct']:.1f}% "
          f"| Sharpe {sb['sharpe']:.2f}")

    print("\nPORTFOLIO RETURN BY YEAR (%)")
    yt = pd.DataFrame(yearly)
    yt["SPY"] = spy_daily.groupby(spy_daily.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    print(yt.to_string(float_format=lambda v: f"{v:6.1f}"))

    if args.event_report:
        both = variants(nights, label, cross).get(f"{label} + both")
        if both is not None:
            event_report(nights, both, all_dates, args.slots, args.cost_bps)

    sig = nights[nights["lower_lows"]].copy()
    sig["ret_pct"] = sig["ret"] * 100
    sig["net_pct"] = sig["net"] * 100
    keep = ["date", "exit_date", "ticker", "close", "next_open", "drop_pct", "day_ret", "green", "volume",
            "dollar_vol", "rel_vol", "beta", "lower_vol", "above_sma",
            "spy_above_sma", "spy_up_day", "vix", "ret_pct", "net_pct"]
    keep += [c for c in list(EVENT_FLAGS) + ["oil_pct", "yield_bp", "peer_names"] if c in sig]
    sig[keep].sort_values(["date", "drop_pct"]).to_csv(args.out, index=False, float_format="%.4f")
    print(f"\nAll {len(sig):,} {label} trades written to {args.out}")


def show_today(data, tickers, args):
    if args.signal in RANK_COLS:
        rows = []
        for t in tickers:
            df = data[t]
            if len(df) < args.sma + 2:
                continue
            c, v = df["Close"], df["Volume"]
            rows.append(dict(ticker=t, date=df.index[-1], close=c.iloc[-1],
                             green=bool(c.iloc[-1] > df["Open"].iloc[-1]),
                             beta=rolling_beta(c, data["SPY"]["Close"].pct_change()).iloc[-1],
                             day_ret=c.iloc[-1] / c.iloc[-2] - 1, volume=v.iloc[-1],
                             dollar_vol=v.iloc[-1] * c.iloc[-1],
                             rel_vol=v.iloc[-1] / v.iloc[-21:-1].mean(),
                             above_sma=bool(c.iloc[-1] > c.rolling(args.sma).mean().iloc[-1])))
        rows = pd.DataFrame(rows)
        last = rows["date"].max()
        spy_c = data["SPY"]["Close"]
        if "^VIX" in data:
            print(f"\nVIX: {data['^VIX']['Close'].iloc[-1]:.1f}")
        print(f"\nSPY today: {100 * (spy_c.iloc[-1] / spy_c.iloc[-2] - 1):+.2f}% "
              f"({'UP - buy allowed' if spy_c.iloc[-1] > spy_c.iloc[-2] else 'DOWN - no buy with SPY-up filter'})")
        n_show = max(args.top, 10)
        today = rows[rows["date"] == last].sort_values(RANK_COLS[args.signal], ascending=False).head(n_show)
        print(f"\nLatest bar: {last:%Y-%m-%d} | top {n_show} by {RANK_COLS[args.signal]}")
        print(today[["ticker", "close", "green", "beta", "day_ret", "volume", "dollar_vol", "rel_vol", "above_sma"]]
              .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
        return
    spy = data["SPY"]["Close"]
    spy_up = bool(spy.iloc[-1] > spy.rolling(args.sma).mean().iloc[-1])
    hits = []
    for t in tickers:
        df = data[t]
        c = df["Close"]
        if len(df) < args.sma + args.lows + 1:
            continue
        if bool(signal_series(df, args.signal, args.lows).iloc[-1]):
            hits.append(dict(ticker=t, last=c.iloc[-1],
                             drop_pct=(c.iloc[-1] / c.iloc[-1 - args.lows] - 1) * 100,
                             lower_vol=all(df["Volume"].iloc[-1 - k] < df["Volume"].iloc[-2 - k]
                                           for k in range(args.lows)),
                             above_sma=bool(c.iloc[-1] > c.rolling(args.sma).mean().iloc[-1])))
    last = data["SPY"].index[-1]
    print(f"\nLatest bar: {last:%Y-%m-%d} | SPY above SMA{args.sma}: {spy_up} | "
          f"SPY today: {100 * (spy.iloc[-1] / spy.iloc[-2] - 1):+.2f}%")
    if not hits:
        print(f"No stock has the {args.lows}x {args.signal} signal on the latest bar.")
        return
    df = pd.DataFrame(hits).sort_values("drop_pct")
    print(df.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    sys.exit(main())
