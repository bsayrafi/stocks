#!/usr/bin/env python3
"""
ah_exit_test.py - would an early exit in after-hours / pre-market have cut the overnight losses?

For every trade of the plan (buy at the close of day t, normally sell at the open of day t+1) it
replays the extended-hours 1-minute bars from Alpaca (SIP):
    after-hours  16:00-20:00 New York on day t
    pre-market   04:00-09:30 New York on day t+1
(the 20:00-04:00 overnight session is not in Alpaca's SIP history, so it is not tested)

Exit rules tested
  STOP x%   : sell as soon as the stock trades x% below the entry (the official close)
  SPY  y%   : sell all positions as soon as SPY trades y% below its own close (a market-wide shock,
              e.g. a jump in bond yields, a war headline) - a stand-in for "the 10-year yield spikes"
  both      : whichever comes first
Fills: a stop fills at the stop price, or at the bar's open if the bar opened below it (a gap),
minus --slip (default 0.20%) for thin extended-hours trading. No trigger -> sell at the official open.

Prices are raw (not adjusted), from Alpaca daily bars: entry = official close of day t,
normal exit = official open of day t+1.

Input : overnight_3ll/trades_topdvol_overnight.csv from the last backtest run
        (the plan = rows with above_sma and spy_above_sma True)
Cache : overnight_3ll/ah_bars_cache.pkl (first run downloads ~1,600 nights; reruns are instant)
Keys  : APCA_API_KEY_ID / APCA_API_SECRET_KEY from the repo's .env (free plan is fine: history only)

Usage (repo root)
  .venv/bin/python overnight_3ll/ah_exit_test.py
  .venv/bin/python overnight_3ll/ah_exit_test.py --slip 0.3 --cost-bps 2
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NY = "America/New_York"
URL = "https://data.alpaca.markets/v2/stocks/bars"
CACHE = os.path.join(HERE, "ah_bars_cache.pkl")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def headers():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    k = os.environ.get("APCA_API_KEY_ID") or os.environ.get("ALPACA_API_KEY")
    s = os.environ.get("APCA_API_SECRET_KEY") or os.environ.get("ALPACA_SECRET_KEY")
    if not (k and s):
        raise SystemExit("Alpaca keys not found (APCA_API_KEY_ID / APCA_API_SECRET_KEY in .env)")
    return {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}


def get_bars(symbols, timeframe, start, end, hdr):
    """{symbol: DataFrame[t(NY), o, h, l, c, v]} for one window, all pages."""
    to_a = {s: s.replace("-", ".") for s in symbols}
    back = {v: k for k, v in to_a.items()}
    params = {"symbols": ",".join(to_a.values()), "timeframe": timeframe, "start": start.isoformat(),
              "end": end.isoformat(), "feed": "sip", "adjustment": "raw", "limit": 10000}
    out = {}
    while True:
        for attempt in range(5):
            r = requests.get(URL, headers=hdr, params=params, timeout=30)
            if r.status_code != 429:
                break
            time.sleep(3 * (attempt + 1))                # free plan: 200 requests / minute
        r.raise_for_status()
        js = r.json()
        for sym, bars in (js.get("bars") or {}).items():
            out.setdefault(back.get(sym, sym), []).extend(bars)
        tok = js.get("next_page_token")
        if not tok:
            break
        params["page_token"] = tok
    res = {}
    for sym, bars in out.items():
        df = pd.DataFrame(bars)
        df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY)
        res[sym] = df[["t", "o", "h", "l", "c", "v"]].sort_values("t").reset_index(drop=True)
    return res


def fetch_night(date, exit_date, symbols, hdr):
    """Daily bars (official close / open) + extended-hours minute bars for one night."""
    d0 = pd.Timestamp(date).tz_localize(NY)
    d1 = pd.Timestamp(exit_date).tz_localize(NY)
    syms = sorted(set(symbols) | {"SPY"})
    daily = get_bars(syms, "1Day", d0, d1 + pd.Timedelta(hours=23), hdr)
    mins = get_bars(syms, "1Min", d0 + pd.Timedelta(hours=16), d1 + pd.Timedelta(hours=9, minutes=30), hdr)
    return {"daily": daily, "mins": mins}


def load_cache():
    return pd.read_pickle(CACHE) if os.path.exists(CACHE) else {}


def fetch_all(plan, hdr, cache):
    nights = plan.groupby(["date", "exit_date"])["ticker"].apply(list)
    todo = [(d, x, s) for (d, x), s in nights.items() if (d, x) not in cache
            or not set(s) <= set(cache[(d, x)]["daily"])]
    if todo:
        print(f"Downloading extended-hours bars for {len(todo)} nights from Alpaca "
              f"(about {math.ceil(len(todo) * 2 / 180)} min on the free plan; cached afterwards) ...")
    for i, (d, x, syms) in enumerate(todo, 1):
        try:
            cache[(d, x)] = fetch_night(d, x, syms, hdr)
        except requests.RequestException as e:
            print(f"  {d:%Y-%m-%d}: failed ({e})")
        if i % 100 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}")
            pd.to_pickle(cache, CACHE)
    return cache


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def _daily(night, sym, day):
    df = night["daily"].get(sym)
    if df is None:
        return None
    row = df[df["t"].dt.date == pd.Timestamp(day).date()]
    return None if row.empty else row.iloc[0]


def prepare(plan, cache):
    """One record per trade: entry, normal exit, and the minute path of the stock and SPY."""
    recs = []
    for _, tr in plan.iterrows():
        night = cache.get((tr["date"], tr["exit_date"]))
        if not night:
            continue
        c0 = _daily(night, tr["ticker"], tr["date"])
        o1 = _daily(night, tr["ticker"], tr["exit_date"])
        s0 = _daily(night, "SPY", tr["date"])
        if c0 is None or o1 is None or s0 is None:
            continue
        m = night["mins"].get(tr["ticker"])
        spy = night["mins"].get("SPY")
        start = pd.Timestamp(tr["date"]).tz_localize(NY) + pd.Timedelta(hours=16)
        end = pd.Timestamp(tr["exit_date"]).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)
        m = m[(m["t"] >= start) & (m["t"] < end)] if m is not None else pd.DataFrame(columns=["t", "o", "l", "c"])
        spy = spy[(spy["t"] >= start) & (spy["t"] < end)] if spy is not None else pd.DataFrame(columns=["t", "l"])
        entry, o_, l_, c_ = float(c0["c"]), m["o"].values.astype(float), m["l"].values.astype(float), m["c"].values.astype(float)
        # Stock split overnight (e.g. NVDA 2021-07-19, 2024-06-07): Alpaca prices are raw, so the night
        # looked like -75% / -90%. Put day-t prices (the close and that evening's after-hours bars) on the
        # post-split scale, using the split-adjusted close -> open move from the backtest's trade row.
        if {"close", "next_open"} <= set(tr.index) and tr["close"] > 0:
            split = (tr["next_open"] / tr["close"]) / (float(o1["o"]) / entry)
            if abs(split - 1) > 0.2:
                entry /= split
                pre = m["t"].values < pd.Timestamp(tr["exit_date"]).tz_localize(NY).tz_convert("UTC").tz_localize(None).to_datetime64()
                o_, l_, c_ = (np.where(pre, x / split, x) for x in (o_, l_, c_))
        recs.append(dict(date=tr["date"], ticker=tr["ticker"], entry=entry, open1=float(o1["o"]),
                         spy_close=float(s0["c"]), t=m["t"].values, o=o_, l=l_, c=c_,
                         spy_t=spy["t"].values, spy_l=spy["l"].values.astype(float)))
    return recs


def simulate(rec, stop=None, spy_drop=None, slip=0.002):
    """Return (gross return, exit kind)."""
    trig_t, px = None, None
    if stop is not None and len(rec["t"]):
        lvl = rec["entry"] * (1 - stop)
        hit = np.nonzero(rec["l"] <= lvl)[0]
        if len(hit):
            i = hit[0]
            trig_t, px = rec["t"][i], min(rec["o"][i], lvl)
    if spy_drop is not None and len(rec["spy_t"]):
        hit = np.nonzero(rec["spy_l"] <= rec["spy_close"] * (1 - spy_drop))[0]
        if len(hit):
            ts = rec["spy_t"][hit[0]]
            if trig_t is None or ts < trig_t:
                j = np.searchsorted(rec["t"], ts, side="right") - 1      # stock's last price at that minute
                p = rec["c"][j] if j >= 0 else rec["entry"]
                trig_t, px = ts, p
    if trig_t is None:
        return rec["open1"] / rec["entry"] - 1, "open"
    return px * (1 - slip) / rec["entry"] - 1, "early"


def run_rule(recs, dates, slots, cost_bps, **kw):
    rows = [(r["date"], *simulate(r, **kw), r["open1"] / r["entry"] - 1) for r in recs]
    df = pd.DataFrame(rows, columns=["date", "ret", "kind", "base"])
    df["net"] = df["ret"] - cost_bps / 1e4
    daily = df.groupby("date")["net"].sum().div(slots).reindex(dates, fill_value=0.0)
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 252
    early = df[df["kind"] == "early"]
    return dict(
        avg_bps=1e4 * df["ret"].mean(), win=100 * (df["ret"] > 0).mean(), worst=100 * df["ret"].min(),
        triggered=len(early), saved_bps=1e4 * (early["ret"] - early["base"]).mean() if len(early) else np.nan,
        false_alarms=int((early["ret"] < early["base"]).sum()),
        cagr=100 * (eq.iloc[-1] ** (1 / yrs) - 1), dd=100 * (eq / eq.cummax() - 1).min(),
        sharpe=daily.mean() / daily.std() * math.sqrt(252))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trades", default=os.path.join(HERE, "trades_topdvol_overnight.csv"))
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--cost-bps", type=float, default=2.0)
    ap.add_argument("--slip", type=float, default=0.20, help="extra slippage on an early exit, %% (default 0.20)")
    ap.add_argument("--no-download", action="store_true", help="use only cached nights")
    args = ap.parse_args()
    slip = args.slip / 100

    t = pd.read_csv(args.trades, parse_dates=["date", "exit_date"])
    plan = t[t["above_sma"].astype(bool) & t["spy_above_sma"].astype(bool)].copy()
    print(f"Plan trades in {os.path.basename(args.trades)}: {len(plan)} on {plan['date'].nunique()} nights")

    cache = load_cache()
    if not args.no_download:
        cache = fetch_all(plan, headers(), cache)
    recs = prepare(plan, cache)
    print(f"Trades with Alpaca data: {len(recs)} (raw prices; Alpaca SIP history starts 2016)\n")
    if not recs:
        return 1
    dates = pd.bdate_range(plan["date"].min(), plan["date"].max())

    rules = [("Sell at the open (the plan)", {})]
    rules += [(f"STOP {s:g}% in AH / pre-market", dict(stop=s / 100)) for s in (2, 3, 4, 5, 6, 8)]
    rules += [(f"SPY down {m:g}% -> sell all", dict(spy_drop=m / 100)) for m in (0.5, 0.75, 1, 1.5, 2)]
    rules += [(f"STOP {s:g}% or SPY {m:g}%", dict(stop=s / 100, spy_drop=m / 100))
              for s, m in ((4, 1), (5, 1), (4, 1.5), (6, 1.5))]
    out = pd.DataFrame({name: run_rule(recs, dates, args.slots, args.cost_bps, slip=slip, **kw)
                        for name, kw in rules}).T
    pd.set_option("display.width", 220)
    print(f"Gross bps per trade; portfolio after {args.cost_bps:g} bps cost; early exits pay {args.slip:g}% slippage")
    print("triggered = trades sold early | saved = avg gain vs holding to the open on those trades (bps)\n"
          "false_alarms = early exits that sold LOWER than the open would have\n")
    print(out.to_string(float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    sys.exit(main())
