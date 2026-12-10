#!/usr/bin/env python3
"""
backtest_hhr_overnight.py - "two higher highs, then a red candle" overnight plan (S&P 500, long only)

Plan under test
  Signal : High[t-2] > High[t-3] and High[t-1] > High[t-2]       (two higher highs in a row)
           day t is red, --red:
             open  Close < Open                 (default - a red candle)
             prev  Close < previous Close       (a down day)
             both  both of the above
  Entry  : buy at the close of day t   (market-on-close)
  Exit   : sell at the open of day t+1 (market-on-open)

Risk controls (on by default)
  - beta <= 3 (1-year beta vs SPY, known at the close). Removed BEFORE ranking, so the next stock
    moves up into the 5 slots. --max-beta 0 turns it off.
  - earnings nights skipped (earnings on day t or day t+1). --keep-earnings turns it off.
  - 5 slots, each 1/5 of equity, rest in cash. More signals than slots -> rank by --rank
    (default: highest dollar volume = the most liquid fills at the close and open).
  - --max-per-sector N: at most N positions in one GICS sector on the same night.
  - 8% stop in after-hours / pre-market: --ah-stop 8 replays the plan's trades on Alpaca 1-minute
    bars (same engine as overnight_3ll/ah_exit.py, own cache in this folder). The daily tables
    always sell at the official open.

Rows (every HHR row has the risk controls above)
  CONTROL: every night         every stock, every night (overnight drift on its own)
  CONTROL: every red candle    any red candle, no higher-high condition -> does the HH part add anything?
  HHR                          base rule
  HHR + held                   red day's low stays above day t-1's low (a shallow pullback, not a reversal)
  HHR + EMA20                  close above its 20-day EMA (short-term uptrend intact)
  HHR + both                   stock > SMA200 and SPY > SMA200 (the filter your green plan uses)
  HHR + held + EMA20
  HHR + held + both
  HHR + down day / + up day    the red candle also closed below / above the previous close
  GREEN plan                   your current plan rebuilt from the same data: top 5 by dollar volume
                               among beta <= 3, green candle (TOPDVOL5-G-RB3), and + both
  --> the HHR plan is only worth trading if it beats the GREEN plan rows, not just the controls.

Caveats the numbers do NOT fix
  - Survivorship bias: today's S&P 500 members only.
  - Fills: assumes the official close and open (MOC / MOO orders). Costs = flat round trip (--cost-bps).
  - Live, you decide around 15:45 ET: a candle that is red then can close green. Daily bars can't show
    how often that happens, so expect live results to be somewhat worse.

Usage (repo root)
  python oldplans/run_overnight_hhr_backtest.py                              # 10 years, all risk controls, 2 bps cost
  python oldplans/run_overnight_hhr_backtest.py --red prev                   # red = close below the previous close
  python oldplans/run_overnight_hhr_backtest.py --rank drop                  # take the deepest red candles first
  python oldplans/run_overnight_hhr_backtest.py --max-per-sector 2
  python oldplans/run_overnight_hhr_backtest.py --plan held_ema20 --ah-stop 8    # replay the 8% AH / pre-market stop
  python oldplans/run_overnight_hhr_backtest.py --today                      # today's signals (run ~15:45 ET)
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B3_DIR = os.path.join(ROOT, "overnight_3ll")
sys.path.insert(0, B3_DIR)
import backtest_3ll_overnight as b3          # noqa: E402  (data, earnings, beta, stats)

OWN_CACHE = os.path.join(HERE, "cache_hhr_prices.pkl")
B3_CACHE = os.path.join(B3_DIR, "cache_3ll_prices.pkl")

PLANS = {   # --plan key: variant row name
    "base": "HHR",
    "held": "HHR + held",
    "ema20": "HHR + EMA20",
    "both": "HHR + both",
    "held_ema20": "HHR + held + EMA20",
    "held_both": "HHR + held + both",
    "down": "HHR + down day",
    "up": "HHR + up day",
}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_prices(tickers, years, refresh=False):
    """Prices from this folder's cache, else overnight_3ll's cache (read only), else Yahoo.
    overnight_3ll's cache is never written from here."""
    if not refresh:
        for path, label in ((OWN_CACHE, "own"), (B3_CACHE, "overnight_3ll")):
            if os.path.exists(path):
                c = pd.read_pickle(path)
                if c.get("years") == years and "SPY" in c["data"]:
                    data = c["data"]
                    print(f"Using {label} price cache ({os.path.relpath(path, ROOT)}), last bar "
                          f"{data['SPY'].index[-1]:%Y-%m-%d}; --refresh to download again")
                    return data
    data = b3.download(tickers, years, None, refresh=True)
    if "SPY" not in data or len(data) < 50:
        raise SystemExit("Download failed (no SPY / too few tickers) - nothing cached.")
    pd.to_pickle({"years": years, "data": data}, OWN_CACHE)
    return data


def sectors():
    try:
        t = b3.sp500_table()
        return dict(zip(t["symbol"], t["sector"]))
    except Exception as e:
        print(f"  (no sector data: {e})")
        return {}


# ----------------------------------------------------------------------------
# Signal columns
# ----------------------------------------------------------------------------
def nights_for_ticker(ticker, df, spy_ret, sma_len, keep_last=False):
    """One row per night (close t -> open t+1) with everything the variants need."""
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    n = pd.DataFrame({
        "ticker": ticker,
        "date": df.index,
        "exit_date": pd.Series(df.index, index=df.index).shift(-1),
        "open": o,
        "close": c,
        "next_open": o.shift(-1),
        "hh2": (h.shift(1) > h.shift(2)) & (h.shift(2) > h.shift(3)),
        "red_candle": c < o,
        "green": c > o,
        "down_day": c < c.shift(1),
        "held": l > l.shift(1),                         # red day's low above yesterday's low
        "above_ema20": c > c.ewm(span=20, adjust=False).mean(),
        "above_sma": c > c.rolling(sma_len).mean(),
        "candle_pct": (c / o - 1) * 100,                # size of the red candle (negative)
        "day_ret": c / c.shift(1) - 1,
        "beta": b3.rolling_beta(c, spy_ret),
        "volume": v,
        "dollar_vol": v * c,
    })
    n["ret"] = n["next_open"] / n["close"] - 1
    if keep_last:
        return n.reset_index(drop=True)
    return n.dropna(subset=["ret"]).reset_index(drop=True)


def build_nights(data, tickers, sma_len, keep_last=False):
    spy = data["SPY"]["Close"]
    spy_ret = spy.pct_change()
    frames = [nights_for_ticker(t, data[t], spy_ret, sma_len, keep_last) for t in tickers if t in data]
    n = pd.concat(frames, ignore_index=True)
    n = n.merge((spy > spy.rolling(sma_len).mean()).rename("spy_above_sma"),
                left_on="date", right_index=True, how="left")
    n = n.merge((spy > spy.shift(1)).rename("spy_up_day"), left_on="date", right_index=True, how="left")
    for col in ("spy_above_sma", "spy_up_day"):
        n[col] = n[col].fillna(False).astype(bool)
    return n


def red_mask(n, how):
    if how == "open":
        return n["red_candle"]
    if how == "prev":
        return n["down_day"]
    return n["red_candle"] & n["down_day"]


def green_plan_mask(n, top=5, max_beta=3.0):
    """Your current plan: top `top` by dollar volume among beta <= max_beta, then green (no replacement)."""
    elig = n["beta"] <= max_beta
    rank = n[elig].groupby("date")["dollar_vol"].rank(ascending=False, method="first")
    return (rank.reindex(n.index) <= top).fillna(False).astype(bool) & n["green"]


def variants(n, sig, risk):
    s = sig & risk
    both = n["above_sma"] & n["spy_above_sma"]
    return {
        "CONTROL: every night": pd.Series(True, index=n.index),
        "CONTROL: every red candle": n["red_candle"],
        "HHR": s,
        "HHR + held": s & n["held"],
        "HHR + EMA20": s & n["above_ema20"],
        "HHR + both": s & both,
        "HHR + held + EMA20": s & n["held"] & n["above_ema20"],
        "HHR + held + both": s & n["held"] & both,
        "HHR + down day": s & n["down_day"],
        "HHR + up day": s & ~n["down_day"],
        "GREEN plan (TOPDVOL5-G-RB3)": n["green_plan"],
        "GREEN plan + both": n["green_plan"] & both,
    }


# ----------------------------------------------------------------------------
# Portfolio
# ----------------------------------------------------------------------------
def pick(sel, slots, max_per_sector=0, sector_of=None):
    """Best-ranked first; optional cap per sector; at most `slots` per night."""
    p = sel.sort_values(["date", "rank_key"])
    if max_per_sector and sector_of:
        sec = p["ticker"].map(sector_of).fillna("?")
        p = p[p.assign(_s=sec).groupby(["date", "_s"]).cumcount() < max_per_sector]
    return p.groupby("date").head(slots)


def curve(picked, all_dates, slots):
    daily = (picked.groupby("date")["net"].sum() / slots).reindex(all_dates, fill_value=0.0)
    expo = (picked.groupby("date").size().reindex(all_dates, fill_value=0) / slots).mean()
    return daily, expo


# ----------------------------------------------------------------------------
# After-hours / pre-market stop replay (Alpaca minute bars)
# ----------------------------------------------------------------------------
def ah_replay(picked, stop_pct, slots, cost_bps, slip_pct, no_download):
    import ah_exit as ah                       # lives in overnight_3ll/
    ah.CACHE = os.path.join(HERE, "ah_bars_cache_hhr.pkl")   # own cache: never touches overnight_3ll's
    plan = picked[["date", "exit_date", "ticker"]].copy()
    print(f"\nAFTER-HOURS / PRE-MARKET STOP REPLAY - {len(plan)} trades on {plan['date'].nunique()} nights")
    cache = ah.load_cache()
    if not no_download:
        cache = ah.fetch_all(plan, ah.headers(), cache)
    recs = ah.prepare(plan, cache)
    print(f"Trades with Alpaca data: {len(recs)} (raw prices; Alpaca SIP history starts 2016)")
    if not recs:
        return
    dates = pd.bdate_range(plan["date"].min(), plan["date"].max())
    stops = sorted({stop_pct, 4.0, 6.0, 10.0})
    rules = [("Sell at the open", {})] + [(f"STOP {s:g}% in AH / pre-market", dict(stop=s / 100)) for s in stops]
    out = pd.DataFrame({name: ah.run_rule(recs, dates, slots, cost_bps, slip=slip_pct / 100, **kw)
                        for name, kw in rules}).T
    print(f"Gross bps per trade; portfolio after {cost_bps:g} bps cost; early exits pay {slip_pct:g}% slippage")
    print("triggered = trades sold early | saved = avg gain vs holding to the open on those trades (bps)")
    print(out.to_string(float_format=lambda v: f"{v:,.2f}"))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--red", choices=["open", "prev", "both"], default="open",
                    help="red = close<open (default) | prev: close<previous close | both")
    ap.add_argument("--rank", choices=["dvol", "drop", "shallow"], default="dvol",
                    help="which signals fill the slots first: dvol = highest dollar volume (default), "
                         "drop = deepest red candle, shallow = smallest red candle")
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--max-beta", type=float, default=3.0, help="beta cap before ranking (0 = off)")
    ap.add_argument("--max-per-sector", type=int, default=0, help="max positions per GICS sector per night (0 = off)")
    ap.add_argument("--keep-earnings", action="store_true", help="do NOT skip earnings nights")
    ap.add_argument("--cost-bps", type=float, default=2.0, help="round-trip cost per trade, bps (default 2)")
    ap.add_argument("--sma", type=int, default=200)
    ap.add_argument("--plan", choices=list(PLANS), default="base",
                    help="which HHR row to export to CSV / replay with --ah-stop (default base)")
    ap.add_argument("--ah-stop", type=float, help="replay this %% stop in after-hours / pre-market (e.g. 8)")
    ap.add_argument("--slip", type=float, default=0.20, help="slippage on an early AH exit, %% (default 0.20)")
    ap.add_argument("--no-download", action="store_true", help="--ah-stop: use only cached minute bars")
    ap.add_argument("--refresh", action="store_true", help="download prices again (saved in this folder)")
    ap.add_argument("--today", action="store_true", help="list today's signals (run ~15:45 ET)")
    args = ap.parse_args()

    tickers = b3.sp500_tickers()
    if args.today:
        return show_today(tickers, args)

    data = load_prices(tickers, args.years, args.refresh)
    tickers = [t for t in tickers if t in data]
    n = build_nights(data, tickers, args.sma)
    n["green_plan"] = green_plan_mask(n)            # ranked before earnings removal, as in your plan

    if not args.keep_earnings:
        ed = b3.earnings_dates(tickers)
        flag = [(d in ed.get(t, ())) or (x in ed.get(t, ()))
                for t, d, x in zip(n["ticker"], n["date"], n["exit_date"])]
        before = len(n)
        n = n[~np.array(flag)].reset_index(drop=True)
        print(f"  removed {before - len(n):,} earnings nights")

    sig = n["hh2"] & red_mask(n, args.red)
    risk = n["beta"] <= args.max_beta if args.max_beta else pd.Series(True, index=n.index)
    n["rank_key"] = {"dvol": -n["dollar_vol"], "drop": n["candle_pct"], "shallow": -n["candle_pct"]}[args.rank]
    n["net"] = n["ret"] - args.cost_bps / 1e4
    sector_of = sectors() if args.max_per_sector else None

    spy_idx = data["SPY"].index
    all_dates = spy_idx[(spy_idx >= n["date"].min()) & (spy_idx <= n["date"].max())]
    label = (f"HHR red={args.red} rank={args.rank} beta<={args.max_beta:g}"
             + ("" if args.keep_earnings else " no-earnings")
             + (f" sector<={args.max_per_sector}" if args.max_per_sector else ""))
    print(f"\nUniverse: {len(tickers)} tickers | {n['date'].min():%Y-%m-%d} -> {n['date'].max():%Y-%m-%d} "
          f"| {label} | cost={args.cost_bps:g} bps round trip | {args.slots} slots")
    print("Note: today's index members only (survivorship bias); fills at official close/open.\n")

    rows, yearly, picks = [], {}, {}
    for name, mask in variants(n, sig, risk).items():
        sel = n[mask]
        ts = b3.trade_stats(sel["net"])
        ts["gross_bps"] = 1e4 * sel["ret"].mean() if len(sel) else np.nan
        ts["per_night"] = len(sel) / len(all_dates)
        if name.startswith("CONTROL"):
            rows.append(pd.Series(ts, name=name))
            continue
        p = pick(sel, args.slots, args.max_per_sector, sector_of)
        picks[name] = p
        daily, expo = curve(p, all_dates, args.slots)
        ts.update(b3.curve_stats(daily), exposure_pct=100 * expo,
                  picked_bps=1e4 * p["net"].mean() if len(p) else np.nan)
        yearly[name] = daily.groupby(daily.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
        rows.append(pd.Series(ts, name=name))

    table = pd.DataFrame(rows)
    table["trades"] = table["trades"].astype(int)
    cols = ["trades", "per_night", "win_pct", "gross_bps", "avg_bps", "picked_bps", "pf", "t_stat",
            "worst_pct", "cagr_pct", "max_dd_pct", "sharpe", "exposure_pct"]
    pd.set_option("display.width", 220)
    print("PER TRADE (bps = 0.01%, avg/picked = net of cost) and PORTFOLIO")
    print("  per_night = signals per night | picked_bps = avg of the trades that fit in the slots")
    print(table[cols].to_string(float_format=lambda v: f"{v:,.2f}"))

    spy_daily = data["SPY"]["Close"].reindex(all_dates).pct_change().fillna(0)
    sb = b3.curve_stats(spy_daily)
    print(f"\nSPY buy & hold, same period: CAGR {sb['cagr_pct']:.1f}% | max DD {sb['max_dd_pct']:.1f}% "
          f"| Sharpe {sb['sharpe']:.2f}")

    print("\nPORTFOLIO RETURN BY YEAR (%)")
    show = ["HHR", "HHR + held", "HHR + EMA20", "HHR + both", "HHR + held + EMA20",
            "GREEN plan (TOPDVOL5-G-RB3)", "GREEN plan + both"]
    yt = pd.DataFrame({k: yearly[k] for k in show if k in yearly})
    yt.columns = ["HHR", "held", "EMA20", "both", "held+EMA20", "GREEN", "GREEN+both"][:len(yt.columns)]
    yt["SPY"] = spy_daily.groupby(spy_daily.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    print(yt.to_string(float_format=lambda v: f"{v:6.1f}"))

    plan_name = PLANS[args.plan]
    p = picks[plan_name].copy()
    p["ret_pct"], p["net_pct"] = p["ret"] * 100, p["net"] * 100
    print(f"\nWORST 10 NIGHTS - '{plan_name}' (picked trades, gross %)")
    print(p.nsmallest(10, "ret")[["date", "ticker", "close", "next_open", "candle_pct", "beta", "ret_pct"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    out = os.path.join(HERE, f"trades_hhr_{args.plan}.csv")
    keep = ["date", "exit_date", "ticker", "open", "close", "next_open", "candle_pct", "day_ret", "held",
            "above_ema20", "above_sma", "spy_above_sma", "beta", "dollar_vol", "ret_pct", "net_pct"]
    p[keep].to_csv(out, index=False, float_format="%.4f")
    print(f"\n{len(p):,} picked '{plan_name}' trades written to {os.path.relpath(out, ROOT)}")

    if args.ah_stop:
        ah_replay(p, args.ah_stop, args.slots, args.cost_bps, args.slip, args.no_download)


def show_today(tickers, args):
    data = b3.download(tickers, 2, None, refresh=True)          # fresh, not cached
    tickers = [t for t in tickers if t in data]
    n = build_nights(data, tickers, args.sma, keep_last=True)
    last = data["SPY"].index[-1]
    n = n[n["date"] == last].copy()
    n = n[n["hh2"] & red_mask(n, args.red)]
    if args.max_beta:
        n = n[n["beta"] <= args.max_beta]
    spy = data["SPY"]["Close"]
    print(f"\nLatest bar: {last:%Y-%m-%d} | SPY today {100 * (spy.iloc[-1] / spy.iloc[-2] - 1):+.2f}% "
          f"| SPY > SMA{args.sma}: {bool(spy.iloc[-1] > spy.rolling(args.sma).mean().iloc[-1])}")
    if n.empty:
        print("No stock has two higher highs and a red candle today.")
        return
    ev = b3.earnings_events(n["ticker"].tolist())
    nxt = (last + pd.offsets.BDay(1)).normalize()
    n["earnings"] = [any(pd.Timestamp(e).normalize() in (last.normalize(), nxt) for e in ev.get(t, []))
                     for t in n["ticker"]]
    n["rank_key"] = {"dvol": -n["dollar_vol"], "drop": n["candle_pct"], "shallow": -n["candle_pct"]}[args.rank]
    n = n.sort_values("rank_key")
    n["dvol_$M"] = n["dollar_vol"] / 1e6
    print(f"{len(n)} signals (beta <= {args.max_beta:g}), ranked by {args.rank}. "
          "earnings=True -> skip. The candle can still turn green before the close.")
    print(n[["ticker", "close", "candle_pct", "day_ret", "beta", "dvol_$M", "held", "above_ema20",
             "above_sma", "earnings"]].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    sys.exit(main())
