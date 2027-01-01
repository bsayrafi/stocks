#!/usr/bin/env python3
"""
live_picker.py - evening picks for the overnight plan
Run it about 15:30-15:45 New York time (22:30-22:45 Palestine time in winter).

Rules (same as the backtest in report_top3.txt; stop tested in report_ah_exit_top3.txt)
  0. Market: SPY above its 200-day SMA (using today's price). Otherwise no trades tonight.
  1. Leave out stocks whose 1-year beta vs SPY is above 3. Rank the rest of the S&P 500 by today's
     dollar volume (shares traded so far x last price); take the top 3 (--top N: 1-10).
  2. Drop - with NO replacement from the next ranks - any of the top 3 that is
       below its own 200-day SMA | reporting earnings today or on the next trading day |
       at or below today's open (red candle)
  3. Buy what is left at the close: MOC order, before 15:50 New York. Each = capital / 3 (capital / N with --top N).
  4. Sell everything at the next open: MKT order, time-in-force OPG, before 9:28 New York.
  5. Safety stop: right after each buy fills, a sell STOP at the fill price x 0.92 (8% below),
     with "trigger outside regular trading hours" on, in the same OCA group as the OPG sell
     (one fills -> the other is cancelled). Backtest (top 3): fired 4 times in 10 years, cut the worst
     trade from -14.9% to -8.4%. --stop-pct changes the 8%; 0 turns it off.

Data
  history  : Yahoo daily bars, downloaded once a day and cached -> SMA200, beta
  live     : Alpaca snapshots. Volume from SIP if your plan allows it, else 15-minute delayed SIP
             (fine for ranking), else IEX (warned: IEX is a small slice of volume).
             Price from SIP, else real-time IEX. --source yahoo uses Yahoo's live daily bar instead.
  earnings : Finnhub earnings calendar (FINNHUB_API_KEY), plus Yahoo's calendar for the top 3.
  Keys come from the repo's .env (APCA_API_KEY_ID, APCA_API_SECRET_KEY, FINNHUB_API_KEY, NTFY_TOPIC).

Usage (from the repo root)
  .venv/bin/python oldplans/run_overnight_top_green_picks.py                            # tonight's picks (DEFAULT_CAPITAL, DEFAULT_TOP)
  .venv/bin/python oldplans/run_overnight_top_green_picks.py --capital 25000            # same, with an explicit capital
  .venv/bin/python oldplans/run_overnight_top_green_picks.py --capital 25000 --notify   # ... and push the report to your phone
  .venv/bin/python oldplans/run_overnight_top_green_picks.py --capital 25000 --top 5    # pick the top 5 instead (1-10), capital / 5 each
  (an HTML report with the enrich_html_v2 cards - charts, levels, news, catalysts, analysts - is written to
   reports/overnight_picks_<date>_<time>.html, plus a _lite.html phone version; --no-html skips it)
  .venv/bin/python oldplans/run_overnight_top_green_picks.py --review                   # paper-trading results so far

Every run is logged to overnight_gap/live_picks.csv. --review uses the last run of each day,
and compares the logged buys with the official close -> next official open (the real trade),
so you can check live results against the backtest (~24 bps per trade before costs, top 3).
"""
import argparse
import datetime as dt
import math
import os
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from backtest_3ll_overnight import company, rolling_beta, sp500_tickers  # same definitions as the backtest

# Defaults used when you leave out --capital / --top. --capital on the command line wins, then
# OVERNIGHT_CAPITAL in .env, then DEFAULT_CAPITAL. Edit these two lines to change your defaults.
DEFAULT_CAPITAL = 25000
DEFAULT_TOP = 3

NY = ZoneInfo("America/New_York")
ALPACA_DATA = "https://data.alpaca.markets/v2"
LOG_PATH = os.path.join(HERE, "live_picks.csv")
HIST_CACHE = os.path.join(HERE, "live_daily_cache.pkl")


# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass


def next_trading_day(d):
    """Next weekday (US holidays not handled; earnings on a market holiday are rare)."""
    n = d + dt.timedelta(days=1)
    while n.weekday() >= 5:
        n += dt.timedelta(days=1)
    return n


# ----------------------------------------------------------------------------
# History (Yahoo, cached once a day)
# ----------------------------------------------------------------------------
def daily_history(tickers, today):
    """Daily closes (split-adjusted, not dividend-adjusted, so they compare with today's live
    price) for ~15 months, up to YESTERDAY. Cached per day; also caches the universe."""
    if os.path.exists(HIST_CACHE):
        c = pd.read_pickle(HIST_CACHE)
        if c.get("asof") == today and set(tickers) <= set(c["close"].columns):
            return c["close"]
    import yfinance as yf
    print(f"Downloading daily history for {len(tickers)} tickers from Yahoo (once a day, about a minute) ...")
    raw = yf.download(tickers, period="15mo", interval="1d", auto_adjust=False,
                      group_by="column", threads=True, progress=False)
    close = raw["Close"]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close[close.index.date < today]            # drop today's partial bar
    pd.to_pickle({"asof": today, "close": close}, HIST_CACHE)
    return close


# ----------------------------------------------------------------------------
# Live data
# ----------------------------------------------------------------------------
def alpaca_headers():
    key = os.environ.get("APCA_API_KEY_ID") or os.environ.get("ALPACA_API_KEY")
    sec = os.environ.get("APCA_API_SECRET_KEY") or os.environ.get("ALPACA_SECRET_KEY")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec} if key and sec else None


def alpaca_snapshots(symbols, feed, headers, chunk=200):
    """{ticker: snapshot} from Alpaca's multi-symbol snapshot endpoint.
    Raises PermissionError when the plan doesn't allow this feed."""
    out = {}
    for i in range(0, len(symbols), chunk):
        syms = [s.replace("-", ".") for s in symbols[i:i + chunk]]   # BRK-B -> BRK.B
        for attempt in range(3):
            r = requests.get(f"{ALPACA_DATA}/stocks/snapshots", headers=headers,
                             params={"symbols": ",".join(syms), "feed": feed}, timeout=30)
            if r.status_code != 429:
                break
            time.sleep(2 * (attempt + 1))
        if r.status_code in (400, 401, 403, 422):
            raise PermissionError(f"HTTP {r.status_code}: {r.text[:160]}")
        r.raise_for_status()
        js = r.json()
        js = js.get("snapshots", js)
        for sym, snap in js.items():
            if snap:
                out[sym.replace(".", "-")] = snap
    return out


def _snap_rows(vol_snap, price_snap, symbols, today):
    rows = {}
    for t in symbols:
        v, p = vol_snap.get(t) or {}, price_snap.get(t) or {}
        db = v.get("dailyBar") or {}
        if not db or pd.Timestamp(db["t"]).tz_convert(NY).date() != today:
            continue                                  # no bar for today (yet)
        last = (p.get("latestTrade") or {}).get("p") or db.get("c")
        rows[t] = dict(open=float(db["o"]), last=float(last), volume=float(db["v"]))
        pb = p.get("dailyBar") or {}                  # real-time feed's bar: today's high/low without the 15-min delay
        if not pb or pd.Timestamp(pb["t"]).tz_convert(NY).date() != today:
            pb = db
        rows[t]["high"] = max(float(x) for x in (db.get("h"), pb.get("h"), last, db["o"]) if x)
        rows[t]["low"] = min(float(x) for x in (db.get("l"), pb.get("l"), last, db["o"]) if x)
    return pd.DataFrame.from_dict(rows, orient="index")


def live_alpaca(symbols, today):
    headers = alpaca_headers()
    if not headers:
        print("  Alpaca keys not set (APCA_API_KEY_ID / APCA_API_SECRET_KEY)")
        return None
    vol_snap = vol_feed = None
    for feed in ("sip", "delayed_sip", "iex"):
        try:
            vol_snap, vol_feed = alpaca_snapshots(symbols, feed, headers), feed
            break
        except PermissionError as e:
            print(f"  Alpaca feed '{feed}' not available on your plan ({e}) - trying the next one")
        except requests.RequestException as e:
            print(f"  Alpaca request failed: {e}")
            return None
    if vol_snap is None:
        return None
    if vol_feed == "sip":
        price_snap, price_feed = vol_snap, "sip"
    else:
        try:
            price_snap, price_feed = alpaca_snapshots(symbols, "iex", headers), "iex (real time)"
        except Exception:
            price_snap, price_feed = vol_snap, vol_feed
    df = _snap_rows(vol_snap, price_snap, symbols, today)
    note = {"sip": "SIP", "delayed_sip": "SIP, 15 min delayed", "iex": "IEX ONLY"}[vol_feed]
    df.attrs["source"] = f"Alpaca (volume: {note}; price: {price_feed})"
    if vol_feed == "iex":
        print("  WARNING: volume is IEX-only (a small slice of the market) - the ranking may be off. "
              "Consider --source yahoo.")
    return df


def live_yahoo(symbols, today):
    import yfinance as yf
    raw = yf.download(symbols, period="5d", interval="1d", auto_adjust=False,
                      group_by="column", threads=True, progress=False)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    if raw.empty or raw.index[-1].date() != today:
        print("  Yahoo has no bar for today yet")
        return None
    df = pd.DataFrame({"open": raw["Open"].iloc[-1], "last": raw["Close"].iloc[-1],
                       "volume": raw["Volume"].iloc[-1]}).dropna()
    df = df[df["volume"] > 0]
    df["high"], df["low"] = raw["High"].iloc[-1].reindex(df.index), raw["Low"].iloc[-1].reindex(df.index)
    df.attrs["source"] = "Yahoo (live daily bar)"
    return df


# ----------------------------------------------------------------------------
# Earnings
# ----------------------------------------------------------------------------
def earnings_finnhub(today, nxt):
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        return None
    try:
        r = requests.get("https://finnhub.io/api/v1/calendar/earnings",
                         params={"from": today.isoformat(), "to": nxt.isoformat(), "token": key}, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"  Finnhub earnings calendar failed: {e}")
        return None
    hours = {"bmo": "before open", "amc": "after close", "dmh": "during market"}
    out = {}
    for e in r.json().get("earningsCalendar", []):
        d = e.get("date") or ""
        if today.isoformat() <= d <= nxt.isoformat():
            out[e["symbol"].replace(".", "-")] = f"{d} {hours.get(e.get('hour'), '')}".strip()
    return out


def earnings_yahoo(tickers, today, nxt):
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            cal = yf.Ticker(t).calendar
            dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
            for d in dates:
                d = pd.Timestamp(d).date()
                if today <= d <= nxt:
                    out[t] = f"{d} (Yahoo)"
        except Exception:
            pass
    return out


# ----------------------------------------------------------------------------
# Picks
# ----------------------------------------------------------------------------
def all_betas(hist, live, spy_ret, today, window=252, min_periods=60):
    """1-year beta vs SPY for every stock, including today's move (same definition as the backtest)."""
    names = [t for t in live.index if t != "SPY" and t in hist.columns]
    closes = pd.concat([hist[names], live.loc[names, "last"].to_frame().T.set_axis([pd.Timestamp(today)])])
    r = closes.pct_change().iloc[-window:]
    m = spy_ret.reindex(closes.index).iloc[-window:]
    out = {}
    for t in names:
        ok = r[t].notna() & m.notna()
        out[t] = r[t][ok].cov(m[ok]) / m.var() if ok.sum() >= min_periods else np.nan
    return pd.Series(out)


def intraday_betas(symbols, today, max_days=60, min_days=10, timeframe="15Min"):
    """Estimated beta vs SPY for stocks too new for the 1-year daily beta (fewer than 60 daily returns,
    e.g. a recent IPO): from 15-minute returns during regular hours over the stock's trading days so far
    (at most `max_days`, at least `min_days`). Returns within each day only - the overnight gap is left out.
    Alpaca bars, ending 16 minutes ago (the free plan's SIP limit). Returns {symbol: (beta, n_days)};
    a symbol with too little data is missing. Off unless asked for (make_picks(intraday_beta=True))."""
    headers = alpaca_headers()
    if not headers or not symbols:
        return {}
    end = dt.datetime.now(NY) - dt.timedelta(minutes=16)
    start = end - dt.timedelta(days=int(max_days * 1.6) + 7)
    syms = sorted(set(symbols) | {"SPY"})
    to_a = {s: s.replace("-", ".") for s in syms}
    back = {v: k for k, v in to_a.items()}
    bars = {}
    for feed in ("sip", "iex"):
        params = {"symbols": ",".join(to_a.values()), "timeframe": timeframe, "start": start.isoformat(),
                  "end": end.isoformat(), "feed": feed, "adjustment": "split", "limit": 10000}
        try:
            bars = {}
            while True:
                r = requests.get(f"{ALPACA_DATA}/stocks/bars", headers=headers, params=params, timeout=30)
                if r.status_code in (402, 403):
                    raise PermissionError(r.text[:200])
                r.raise_for_status()
                js = r.json()
                for s, b in (js.get("bars") or {}).items():
                    bars.setdefault(back.get(s, s), []).extend(b)
                if not js.get("next_page_token"):
                    break
                params["page_token"] = js["next_page_token"]
            break
        except PermissionError:
            continue
        except requests.RequestException as e:
            print(f"  intraday beta: Alpaca request failed ({e})")
            return {}
    if "SPY" not in bars:
        return {}

    def rets(b):
        df = pd.DataFrame(b)
        t = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY)
        s = pd.Series(df["c"].astype(float).values, index=t)
        s = s[(s.index.time >= dt.time(9, 30)) & (s.index.time < dt.time(16, 0))]
        day = s.index.date
        r = s.groupby(day).pct_change()                      # first bar of each day -> NaN: no overnight gap
        return r.dropna(), pd.Index(sorted(set(day)))

    m, _ = rets(bars["SPY"])
    out = {}
    for s in symbols:
        if s not in bars:
            continue
        r, days = rets(bars[s])
        keep = set(days[-max_days:])
        r = r[[d in keep for d in r.index.date]]
        j = pd.concat([r, m], axis=1, join="inner").dropna()
        n_days = len(set(j.index.date))
        if n_days >= min_days and j.iloc[:, 1].var() > 0:
            out[s] = (float(j.iloc[:, 0].cov(j.iloc[:, 1]) / j.iloc[:, 1].var()), n_days)
    return out


def make_picks(hist, live, earnings, today, top=3, max_beta=None, sma_len=200, rank_max_beta=3.0,
               intraday_beta=False, young_min_days=None):
    """Returns (market_ok, spy_info, table of the top `top` with checks and decision).
    Stocks with beta > rank_max_beta are removed BEFORE ranking (the next stock moves up);
    max_beta (optional, off by default) would instead drop them after ranking with no replacement.
    intraday_beta=True: a stock with no daily beta (under 60 days of history) whose dollar volume would put it
    in the top gets an estimate from 15-minute returns (intraday_betas); column beta_src says which. Only stocks
    old enough for the moving-average check are estimated (so a stock can't take a rank it is bound to fail).
    young_min_days=N: a stock with N..199 days of history is compared with the average of ALL its closes so far
    (today's price included) instead of failing the 200-day check; column sma_src says which."""
    spy_last = float(live.at["SPY", "last"])
    spy_closes = pd.concat([hist["SPY"].dropna(), pd.Series([spy_last], index=[pd.Timestamp(today)])])
    spy_sma = spy_closes.iloc[-sma_len:].mean()
    market_ok = spy_last > spy_sma
    spy_ret = spy_closes.pct_change()

    uni = live.drop(index="SPY", errors="ignore").copy()
    uni = uni[uni.index.isin(hist.columns)]
    uni["dollar_vol"] = uni["volume"] * uni["last"]
    uni["beta"] = all_betas(hist, live, spy_ret, today)
    uni = uni.sort_values("dollar_vol", ascending=False)
    uni = uni[~uni.index.map(company).duplicated()]           # one share class per company (GOOGL/GOOG ...)
    beta_notes = []
    if intraday_beta:
        uni["beta_src"] = np.where(uni["beta"].notna(), "daily", "")
        known = uni[uni["beta"] <= rank_max_beta] if rank_max_beta is not None else uni[uni["beta"].notna()]
        cut = known["dollar_vol"].head(top).min() if len(known) >= top else -np.inf
        need_days = young_min_days or sma_len                  # history needed to pass the average check
        new = [t for t in uni.index[uni["beta"].isna() & (uni["dollar_vol"] >= cut)]
               if hist[t].notna().sum() + 1 >= need_days]
        if new:
            est = intraday_betas(new, today)
            for t in new:
                if t in est:
                    b, n = est[t]
                    uni.at[t, "beta"] = b
                    uni.at[t, "beta_src"] = f"intraday {n}d"
                    beta_notes.append(f"{t}: beta {b:.2f}* estimated from 15-minute returns over {n} trading days "
                                      f"(too new for the 1-year daily beta)")
                else:
                    beta_notes.append(f"{t}: no beta (under 60 days of history and under 10 days of intraday data) "
                                      f"- left out")
    excluded = pd.DataFrame()
    if rank_max_beta is not None:
        elig = uni["beta"] <= rank_max_beta                       # unknown beta -> not eligible
        cutoff = uni[elig]["dollar_vol"].head(top).min() if elig.any() else np.inf
        excluded = uni[~elig & (uni["dollar_vol"] >= cutoff)]     # would have been in the top without the rule
        uni = uni[elig]
    tbl = uni.head(top).copy()
    tbl.insert(0, "rank", range(1, len(tbl) + 1))
    tbl.attrs["top"] = top
    tbl.attrs["excluded"] = [(t, r["beta"], r["dollar_vol"]) for t, r in excluded.iterrows()]
    tbl.attrs["beta_notes"] = beta_notes

    for t in tbl.index:
        closes = pd.concat([hist[t].dropna(), pd.Series([tbl.at[t, "last"]], index=[pd.Timestamp(today)])])
        tbl.at[t, "day_pct"] = 100 * (closes.iloc[-1] / closes.iloc[-2] - 1) if len(closes) > 1 else np.nan
        tbl.at[t, "sma200"] = closes.iloc[-sma_len:].mean() if len(closes) >= sma_len else np.nan
        if young_min_days:
            tbl.at[t, "sma_src"] = f"{sma_len}-day"
            if len(closes) < sma_len and len(closes) >= young_min_days:
                tbl.at[t, "sma200"] = closes.mean()
                tbl.at[t, "sma_src"] = f"avg {len(closes)}d"
                beta_notes.append(f"{t}: only {len(closes)} days of history - 'SMA200' is the average of all "
                                  f"{len(closes)} closes so far ({closes.mean():.2f})")

    tbl["above_sma"] = tbl["last"] > tbl["sma200"]
    tbl["green"] = tbl["last"] > tbl["open"]
    tbl["earnings"] = [earnings.get(t, "") for t in tbl.index]
    tbl["beta_ok"] = (tbl["beta"] <= max_beta) if max_beta is not None else True

    decisions = []
    for t, r in tbl.iterrows():
        why = []
        if not market_ok:
            why.append("SPY below SMA200")
        if not r["above_sma"]:
            why.append("below own SMA200")
        if r["earnings"]:
            why.append(f"earnings {r['earnings']}")
        if not r["green"]:
            why.append("red candle")
        if not r["beta_ok"]:
            why.append("beta unknown" if pd.isna(r["beta"]) else f"beta {r['beta']:.2f} > {max_beta:g}")
        decisions.append("BUY" if not why else "skip: " + ", ".join(why))
    tbl["decision"] = decisions
    return market_ok, dict(spy_last=spy_last, spy_sma=spy_sma), tbl


def add_shares(tbl, capital, slots, stop_pct=8.0):
    buy = tbl["decision"] == "BUY"
    if capital:
        tbl["shares"] = np.where(buy, np.floor(capital / slots / tbl["last"]), 0).astype(int)
    else:
        tbl["shares"] = 0
    # the real stop is fill price x (1 - stop%); the MOC fill is the close, so this is an estimate
    tbl["stop_price"] = np.where(buy & (stop_pct > 0), (tbl["last"] * (1 - stop_pct / 100)).round(2), np.nan)
    tbl.attrs["stop_pct"] = stop_pct
    return tbl


def _est(r):
    """'*' after a beta estimated from intraday data (make_picks(intraday_beta=True))."""
    return "*" if str(r.get("beta_src", "daily")).startswith("intraday") else ""


def _atr(r):
    """The stock's normal daily move (ATR %), e.g. '8.6%'; '-' when it could not be worked out."""
    v = r.get("atr_pct", np.nan)
    return f"{v:.1f}%" if v == v else "-"


def _dec_text(r, capital):
    if r["decision"] != "BUY":
        return r["decision"]
    txt = f"BUY {int(r['shares'])} sh (~${r['shares'] * r['last']:,.0f})" if capital else "BUY"
    if r["stop_price"] == r["stop_price"]:
        txt += f", stop ~{r['stop_price']:.2f}"
    return txt


def _stop_line(tbl):
    pct = tbl.attrs.get("stop_pct", 0)
    if not pct:
        return ""
    return (f"STOP: after each MOC fill, a sell STOP at fill price x {1 - pct / 100:.2f} ({pct:g}% below; "
            "the 'stop ~' prices are estimates from the current price), "
            "'allow outside regular trading hours' ON, same OCA group as the OPG sell (one fills -> other cancelled)")


def format_report(tbl, market_ok, spy, now_ny, source, earn_src, capital, slots, label="Overnight picks"):
    lines = []
    local = now_ny.astimezone()
    lines.append(f"{label} - {now_ny:%Y-%m-%d %H:%M} New York ({local:%H:%M} your time)")
    lines.append(f"Data: {source} | earnings: {earn_src}")
    lines.append(f"Market filter: SPY {spy['spy_last']:.2f} vs SMA200 {spy['spy_sma']:.2f} -> "
                 f"{'OK' if market_ok else 'NO TRADES TONIGHT'}")
    if spy.get("filter_text"):                         # 4-value SPY filter (live_picker_g2refill --spy-band/--bounce-pct)
        lines.append(spy["filter_text"])
    lines.append("")
    has_atr = "atr_pct" in tbl.columns                   # only pickers that work out the normal daily move
    hdr = (f"{'#':>2} {'Ticker':6} {'Last':>9} {'Open':>9} {'Day%':>6} {'$Vol':>7} {'SMA200':>9} {'Beta':>5} "
           + (f"{'ATR%':>6} " if has_atr else "") + " Decision")
    lines.append(hdr)
    for t, r in tbl.iterrows():
        dec = _dec_text(r, capital)
        lines.append(f"{int(r['rank']):>2} {t:6} {r['last']:>9.2f} {r['open']:>9.2f} {r['day_pct']:>6.2f} "
                     f"{r['dollar_vol'] / 1e9:>6.1f}B {r['sma200']:>9.2f} {r['beta']:>5.2f}{_est(r)} "
                     + (f"{_atr(r):>6}  " if has_atr else "") + dec)
    exc = tbl.attrs.get("excluded") or []
    if exc:
        lines.append("Left out before ranking (beta > 3): " +
                     ", ".join(f"{t} (beta {b:.1f}, ${dv / 1e9:.1f}B)" for t, b, dv in exc))
    for note in tbl.attrs.get("beta_notes", []):
        lines.append("Estimate: " + note)
    for note in tbl.attrs.get("warnings", []):           # candle rules: skipped buys, warnings, missing data
        lines.append("NOTE: " + note)
    if tbl.attrs.get("market_note"):                     # information / advice only
        lines.append(tbl.attrs["market_note"])
    if tbl.attrs.get("health_note"):
        lines.append(tbl.attrs["health_note"])
    paper = "PAPER ONLY, PLAN STOPPED - do not place: " if tbl.attrs.get("health_level") == "stop" else ""
    buys = tbl[tbl["decision"] == "BUY"]
    lines.append("")
    if buys.empty:
        lines.append("TONIGHT: nothing to buy.")
    else:
        what = ", ".join(f"{t} {int(r['shares'])}" if capital else t for t, r in buys.iterrows())
        lines.append(f"TONIGHT: {paper}BUY {what}  -> MOC orders before 15:50 New York "
                     f"({now_ny.replace(hour=15, minute=50).astimezone():%H:%M} your time)")
        lines.append("TOMORROW: SELL all at the open -> MKT, time-in-force OPG, entered tonight or before 9:28 New York")
        if _stop_line(tbl):
            lines.append(_stop_line(tbl))
        if capital:
            lines.append(f"Sizing: capital {capital:,.0f} / {slots} slots = {capital / slots:,.0f} per stock; "
                         f"empty slots stay in cash")
    return "\n".join(lines)


def log_run(tbl, now_ny, source, market_ok, log_path=None, extra=None):
    """extra: optional {column: value} added to every row (e.g. the SPY filter value); only logs that pass
    it get those columns, so existing logs keep their layout."""
    log_path = log_path or LOG_PATH
    out = tbl.reset_index().rename(columns={"index": "ticker"})
    out.insert(0, "date", now_ny.date().isoformat())
    out.insert(1, "run_ts_ny", now_ny.strftime("%Y-%m-%d %H:%M:%S"))
    out["market_ok"] = market_ok
    out["source"] = source
    cols = ["date", "run_ts_ny", "rank", "ticker", "last", "open", "volume", "dollar_vol", "day_pct", "sma200",
            "beta", "above_sma", "green", "earnings", "market_ok", "decision", "shares", "stop_price", "source"]
    for k, v in (extra or {}).items():
        out[k] = v
        cols.append(k)
    if "beta_src" in out.columns:                        # only when intraday beta estimates are switched on
        cols.append("beta_src")
    out = out.reindex(columns=cols)
    if os.path.exists(log_path):
        old = pd.read_csv(log_path)
        if list(old.columns) != cols:                # older log without the stop column: rewrite with it
            pd.concat([old.reindex(columns=cols), out]).to_csv(log_path, index=False, float_format="%.4f")
            return
    out.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False, float_format="%.4f")


def notify(text, title):
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("ntfy: NTFY_TOPIC not set - skipped")
        return
    server = (os.environ.get("NTFY_SERVER") or "https://ntfy.sh").rstrip("/")
    headers = {"Title": title, "Tags": "moneybag"}
    if os.environ.get("NTFY_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['NTFY_TOKEN']}"
    try:
        requests.post(f"{server}/{topic}", data=text.encode("utf-8"), headers=headers, timeout=20).raise_for_status()
        print("ntfy: sent")
    except requests.RequestException as e:
        print(f"ntfy: failed ({e})")


# ----------------------------------------------------------------------------
# HTML report (same cards as enrich_html_v2: charts, levels, news, catalysts, analysts, fundamentals)
# ----------------------------------------------------------------------------
def _market_html(tbl):
    """The market type and plan health lines (live_picker_g2refill): red and bold when they say not to trade."""
    import html as _h
    red, orange, grey = "color:#e74c3c;font-weight:700", "color:#f39c12;font-weight:600", "color:#9aa4b2"
    out = ""
    if tbl.attrs.get("market_note"):
        out += (f'<p class="runinfo" style="{red if tbl.attrs.get("market_low") else grey}">'
                f'{_h.escape(tbl.attrs["market_note"])}</p>')
    if tbl.attrs.get("health_note"):                     # plan health (live_picker_g2refill --health-stop)
        style = {"stop": red, "warn": orange}.get(tbl.attrs.get("health_level"), grey)
        out += f'<p class="runinfo" style="{style}">{_h.escape(tbl.attrs["health_note"])}</p>'
    return out


def _summary_card_html(tbl, market_ok, spy, now_ny, source, earn_src, capital, slots, card_id,
                       label="Overnight picks", rules_html=None, tips=None, tip_script=""):
    """tips: {ticker: hover box (html)} for the ticker column; tip_script shows them."""
    import html as _h
    rows = ""
    tips = tips or {}
    has_atr = "atr_pct" in tbl.columns
    for t, r in tbl.iterrows():
        buy = r["decision"] == "BUY"
        dec = _dec_text(r, capital)
        col = "#2ecc71" if buy else "#9aa4b2"
        rows += (f'<tr class="{"buy-row" if buy else "wait-row"}">'
                 f'<td class="num">{int(r["rank"])}</td>'
                 f'<td><a class="tk" href="#{card_id(t)}"'
                 + (f' data-tip="{_h.escape(tips[t], quote=True)}"' if tips.get(t) else "") + f'>{_h.escape(t)}</a></td>'
                 f'<td class="num">{r["last"]:.2f}</td><td class="num">{r["open"]:.2f}</td>'
                 f'<td class="num">{r["day_pct"]:+.2f}%</td><td class="num">{r["dollar_vol"] / 1e9:.1f}B</td>'
                 f'<td class="num">{r["sma200"]:.2f}</td><td class="num">{r["beta"]:.2f}{_est(r)}</td>'
                 + (f'<td class="num">{_atr(r)}</td>' if has_atr else "") +
                 f'<td>{_h.escape(str(r["earnings"]) or "-")}</td>'
                 f'<td style="color:{col};font-weight:600">{_h.escape(dec)}</td></tr>')
    buys = tbl[tbl["decision"] == "BUY"]
    if buys.empty:
        orders = "<b>Tonight: nothing to buy.</b>"
    else:
        what = ", ".join(f"{t} {int(r['shares'])}" if capital else t for t, r in buys.iterrows())
        paper = ('<span style="color:#e74c3c;font-weight:700">PAPER ONLY, PLAN STOPPED - do not place.</span> '
                 if tbl.attrs.get("health_level") == "stop" else "")
        orders = (f"{paper}<b>Tonight:</b> BUY {_h.escape(what)} &rarr; MOC orders before 15:50 New York "
                  f"({now_ny.replace(hour=15, minute=50).astimezone():%H:%M} your time)<br>"
                  "<b>Tomorrow:</b> SELL all at the open &rarr; MKT, time-in-force OPG, before 9:28 New York"
                  + (f"<br><b>Stop:</b> {_h.escape(_stop_line(tbl)[6:])}" if _stop_line(tbl) else ""))
    mkt = (f"SPY {spy['spy_last']:.2f} vs SMA200 {spy['spy_sma']:.2f} &rarr; "
           + ("<span style='color:#2ecc71'>OK</span>" if market_ok
              else "<span style='color:#e74c3c'>NO TRADES TONIGHT</span>"))
    if spy.get("filter_text"):
        mkt += "<br>" + _h.escape(spy["filter_text"])
    return (f'<section class="card"><div class="card-head"><h2>{label} - {now_ny:%a %d %b %Y %H:%M} New York</h2></div>'
            f'<div class="runinfo">Market filter: {mkt}<br>Data: {_h.escape(source)} | earnings: {_h.escape(earn_src)}'
            + (f" | capital {capital:,.0f} / {slots} slots" if capital else "") + "</div>"
            '<div class="table-wrap"><table class="summary-table"><thead><tr>'
            "<th>#</th><th>Ticker</th><th>Last</th><th>Open</th><th>Day</th><th>$ Vol</th><th>SMA200</th>"
            "<th>Beta</th>" + ('<th title="Normal daily move: average true range of the previous 20 days">ATR %</th>' if has_atr else "")
            + "<th>Earnings</th><th>Decision</th></tr></thead><tbody>" + rows + "</tbody></table></div>"
            + (f'<p class="runinfo">Left out before ranking (beta &gt; 3): '
               + ", ".join(f"{_h.escape(t)} (beta {b:.1f}, ${dv / 1e9:.1f}B)" for t, b, dv in tbl.attrs.get("excluded", []))
               + "</p>" if tbl.attrs.get("excluded") else "")
            + "".join(f'<p class="runinfo">Estimate: {_h.escape(n)}</p>' for n in tbl.attrs.get("beta_notes", []))
            + "".join(f'<p class="runinfo" style="color:#f39c12;font-weight:600">NOTE: {_h.escape(n)}</p>'
                      for n in tbl.attrs.get("warnings", []))
            + _market_html(tbl)
            + f'<p class="runinfo">{orders}</p>'
            + (f'<p class="note">{rules_html} The BUY / WATCH / WAIT badges on the cards below are the v2 swing-setup '
               "signals, not the overnight decision.</p></section>" if rules_html else
               f'<p class="note">Rules: leave out stocks with beta &gt; 3, then take the top {tbl.attrs.get("top", 3)} S&amp;P 500 stocks by dollar volume; '
               "buy only if SPY &gt; SMA200, stock &gt; SMA200, no earnings today or next trading day, "
               "green candle (price above today's open); no replacement for dropped stocks. The BUY / WATCH / WAIT badges on the cards below are the v2 swing-setup signals, "
               "not the overnight decision.</p></section>") + (tip_script if tips else ""))


def _summary_lite_html(tbl, market_ok, spy, now_ny, capital, card_id, label="Overnight picks"):
    """Phone summary: one short line per stock instead of a wide table."""
    import html as _h
    lines = ""
    for t, r in tbl.iterrows():
        buy = r["decision"] == "BUY"
        dec = _dec_text(r, capital)
        lines += (f'<div style="padding:8px 0;border-bottom:1px solid #2a2f3a">'
                  f'<b>{int(r["rank"])}. <a href="#{card_id(t)}" style="color:#9cdcfe">{_h.escape(t)}</a></b> '
                  f'{r["last"]:.2f} <span style="color:#9aa4b2">({r["day_pct"]:+.1f}%, beta {r["beta"]:.1f}{_est(r)}'
                  + (f', ATR {_atr(r)}' if "atr_pct" in tbl.columns else "") + ')</span><br>'
                  f'<span style="color:{"#2ecc71" if buy else "#9aa4b2"};font-weight:600">{_h.escape(dec)}</span></div>')
    buys = tbl[tbl["decision"] == "BUY"]
    orders = ("Nothing to buy tonight." if buys.empty else
              f"MOC buy before 15:50 NY ({now_ny.replace(hour=15, minute=50).astimezone():%H:%M} your time); "
              "sell all at the next open (MKT, OPG)."
              + (f" Stop {tbl.attrs.get('stop_pct', 0):g}% below each fill, outside RTH, OCA with the OPG sell."
                 if _stop_line(tbl) else ""))
    lines += "".join(f'<p style="color:#f39c12;font-weight:600">NOTE: {_h.escape(n)}</p>'
                     for n in tbl.attrs.get("warnings", []))
    lines += _market_html(tbl)
    if tbl.attrs.get("health_level") == "stop" and not buys.empty:
        orders = "PAPER ONLY, PLAN STOPPED - do not place. " + orders
    mkt = "OK" if market_ok else "NO TRADES TONIGHT"
    if spy.get("filter_short"):
        mkt += " | " + _h.escape(spy["filter_short"])
    return (f'<section class="card"><h2>{label} {now_ny:%d %b %H:%M} NY</h2>'
            f'<div style="color:#9aa4b2">SPY {spy["spy_last"]:.2f} vs SMA200 {spy["spy_sma"]:.2f}: {mkt}</div>'
            f'{lines}<p><b>{orders}</b></p>'
            '<p style="color:#9aa4b2;font-size:12px">Card badges (BUY/WATCH/WAIT) below are the v2 swing signals, '
            'not the overnight decision.</p></section>')


def short_title(name, now_ny):
    """'SPY Picks 2026-12-31 17:51 Jerusalem (10:51am NYC)'. Asia/Hebron = the clock in Palestine, also when summer time
    starts or ends on other days than in Israel."""
    here = now_ny.astimezone(ZoneInfo("Asia/Hebron"))
    return f"{name} {here:%Y-%m-%d %H:%M} Jerusalem ({now_ny.strftime('%I:%M%p').lstrip('0').lower()} NYC)"


def build_html(tbl, market_ok, spy, now_ny, source, earn_src, capital, slots, notify_phone=False,
               label="Overnight picks", file_prefix="overnight_picks", rules_html=None, title=None):
    """Writes reports/overnight_picks_<date>_<time>.html (+ _lite.html for the phone) using
    enrich_html_v2's own data and cards for each of the top stocks. Returns the desktop path."""
    from concurrent.futures import ThreadPoolExecutor
    cwd = os.getcwd()
    os.chdir(ROOT)                                    # the v2 code uses repo-relative cache / report paths
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    try:
        from setups_v2 import enrich_html_v2 as v2
        from setups_v2.report_html import _TIP_SCRIPT
        cfg = v2.CONFIGH
        cfg["_refresh_mode"] = False
        cfg["_filter_active"] = False
        tickers = list(tbl.index)
        print(f"\nBuilding the HTML report ({len(tickers)} cards with news, charts, analysts) ...")
        try:
            v2.prune_cache()
        except Exception:
            pass
        sp500_members = v2.daily_cached("sp500", "all", lambda: v2._get_sp500_membership(verbose=False))
        try:
            social = v2.fetch_apewisdom_table()
        except Exception:
            social = None
        try:
            hourly = v2.prefetch_hourly_data(tickers, cfg["PERIOD"], cfg["INTERVAL"])
        except Exception as e:
            print(f"  hourly batch download failed ({e}) - one download per ticker")
            hourly = {}
        try:
            ext = v2.prefetch_extended_hours(tickers, cfg, hourly) or {}
        except Exception:
            ext = {}

        tips = {}

        def one(t):
            try:
                rep = v2.run_screen(t, cfg, sp500_members=sp500_members, hourly=hourly.get(t),
                                    social_table=social, ext_batch=ext)
                desk = v2.render_ticker_html(rep)
                try:
                    tips[t] = v2._ticker_tip(v2.report_to_row(rep, "up"))      # the pullbacks report's hover box
                except Exception as e:
                    print(f"  {t}: no hover box ({type(e).__name__}: {e})")
                try:
                    mob = v2.render_mobile_card(rep, v2.report_to_row(rep, "up"))
                except Exception:
                    mob = desk
                return desk, mob
            except Exception as e:
                msg = f'<section class="card" id="{v2._card_id(t)}"><h2>{t}</h2><p class="note">card failed: {type(e).__name__}: {e}</p></section>'
                return msg, msg

        with ThreadPoolExecutor(max_workers=min(5, max(1, len(tickers)))) as ex:
            cards = list(ex.map(one, tickers))

        summary = _summary_card_html(tbl, market_ok, spy, now_ny, source, earn_src, capital, slots, v2._card_id,
                                     label=label, rules_html=rules_html, tips=tips, tip_script=_TIP_SCRIPT)
        stamp = now_ny.strftime("%Y%m%d_%H%M")
        os.makedirs("reports", exist_ok=True)
        path = os.path.join(ROOT, "reports", f"{file_prefix}_{stamp}.html")
        lite = path.replace(".html", "_lite.html")
        title = title or f"{label} {now_ny:%Y-%m-%d %H:%M} NY"
        with open(path, "w", encoding="utf-8") as f:
            f.write(v2.build_html_report(title, summary + "\n".join(c[0] for c in cards)))
        try:
            with open(lite, "w", encoding="utf-8") as f:
                f.write(v2.build_mobile_report(title, _summary_lite_html(tbl, market_ok, spy, now_ny, capital, v2._card_id,
                                                                         label=label)
                                               + "\n".join(c[1] for c in cards)))
        except Exception as e:
            print(f"  phone version failed ({type(e).__name__}: {e})")
            lite = None
        print(f"HTML report: {path}" + (f"\nPhone version: {lite}" if lite else ""))

        if notify_phone:
            buys = tbl[tbl["decision"] == "BUY"]
            msg = (f"BUY {', '.join((f'{t} {int(r.shares)}' if capital else t) + (f' stop~{r.stop_price:.2f}' if r.stop_price == r.stop_price else '') for t, r in buys.iterrows())} at the close; "
                   "sell at the next open; stops outside RTH, OCA with OPG" if len(buys) else "No buys tonight")
            if tbl.attrs.get("market_low"):
                msg = tbl.attrs["market_low"] + " | " + msg
            if tbl.attrs.get("health_short"):
                msg = tbl.attrs["health_short"] + " | " + msg
            if tbl.attrs.get("warn_short"):
                msg += " | " + tbl.attrs["warn_short"]
            v2.send_ntfy_file(lite or path, title=f"{label} {now_ny:%d %b %H:%M} NY", message=msg,
                              tags="moneybag", priority="high" if len(buys) else "default")
        return path
    finally:
        os.chdir(cwd)


# ----------------------------------------------------------------------------
# Review (paper trading)
# ----------------------------------------------------------------------------
def review(cost_bps, log_path=None, backtest_note="~22 bps before costs (top 3, full test 2016-2026)"):
    log_path = log_path or LOG_PATH
    if not os.path.exists(log_path):
        print(f"No log yet ({log_path}). Run the picker on a few evenings first.")
        return
    log = pd.read_csv(log_path)
    log = log[log["run_ts_ny"] == log.groupby("date")["run_ts_ny"].transform("max")]   # last run per day
    buys = log[log["decision"] == "BUY"].copy()
    if "decision_no_skips" in log.columns:               # also follow what the candle rules skipped
        buys = log[(log["decision"] == "BUY") | (log["decision_no_skips"] == "BUY")].copy()
        buys["group"] = np.where(buys["decision"] != "BUY", "skipped",
                                 np.where(buys["decision_no_skips"] == "BUY", "bought", "replacement"))
    if buys.empty:
        print("No BUY picks logged yet.")
        return
    import yfinance as yf
    buys["date"] = pd.to_datetime(buys["date"])
    px = yf.download(sorted(buys["ticker"].unique()), start=buys["date"].min() - pd.Timedelta(days=3),
                     interval="1d", auto_adjust=False, group_by="column", progress=False)
    px.index = pd.to_datetime(px.index).tz_localize(None)
    close, opn = px["Close"], px["Open"]
    if isinstance(close, pd.Series):                     # single ticker
        close, opn = close.to_frame(buys["ticker"].iloc[0]), opn.to_frame(buys["ticker"].iloc[0])
    rows = []
    for _, r in buys.iterrows():
        t, d = r["ticker"], r["date"]
        after = close.index[close.index > d]
        if d not in close.index or len(after) == 0:
            continue                                     # exit not happened yet
        c, o = close.at[d, t], opn.at[after[0], t]
        rows.append(dict(date=d.date(), ticker=t, picked_at=r["last"], close=c, next_open=o,
                         drift_pct=100 * (c / r["last"] - 1), overnight_pct=100 * (o / c - 1)))
        if "hanging_man" in buys.columns:
            rows[-1]["hanging_man"] = r["hanging_man"]
        if "group" in buys.columns:
            rows[-1]["group"] = r["group"]
    if not rows:
        print("No completed trades yet (the exit is at the next open).")
        return
    res = pd.DataFrame(rows)
    res["net_bps"] = 100 * res["overnight_pct"] - cost_bps
    print(res.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    if "group" in res.columns:
        print("\nCandle rules (hanging man, big gap):")
        for g, name in (("skipped", "skipped (NOT bought)"), ("replacement", "bought instead (refill)")):
            x = res[res["group"] == g]["overnight_pct"]
            print(f"  {name}: {len(x)} trades" + (f" | lost {100 * (x < 0).mean():.0f}% | avg {100 * x.mean():.1f} bps "
                                                  f"before costs" if len(x) else ""))
        res = res[res["group"] != "skipped"]
        if res.empty:
            print("No completed buys yet.")
            return
    n = len(res)
    print(f"\n{n} trades | win {100 * (res.overnight_pct > 0).mean():.0f}% | "
          f"avg {100 * res.overnight_pct.mean():.1f} bps before costs, {res.net_bps.mean():.1f} after "
          f"{cost_bps:g} bps | backtest: {backtest_note}")
    print(f"Price drift from your pick time to the official close: avg {res.drift_pct.mean():+.2f}% "
          "(the MOC fill is the close, so this is not a cost - just how much prices move after the scan)")
    if "group" not in res.columns and "hanging_man" in res.columns and res["hanging_man"].notna().any():
        for v, name in ((1, "hanging man (warned)"), (0, "no hanging man")):
            g = res[res["hanging_man"] == v]["overnight_pct"]
            if len(g):
                print(f"  {name}: {len(g)} trades | lost {100 * (g < 0).mean():.0f}% | avg {100 * g.mean():.1f} bps before costs")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=None,
                    help=f"trading capital for share counts (default: OVERNIGHT_CAPITAL in .env, else {DEFAULT_CAPITAL:,})")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP, choices=range(1, 11), metavar="N",
                    help=f"how many of the top stocks by dollar volume to pick, 1-10 (default {DEFAULT_TOP})")
    ap.add_argument("--slots", type=int, default=None,
                    help="position size = capital / slots (default: same as --top)")
    ap.add_argument("--rank-max-beta", type=float, default=3.0,
                    help="leave out stocks with beta above this BEFORE ranking (default 3; the plan's rule)")
    ap.add_argument("--stop-pct", type=float, default=8.0,
                    help="safety stop below the fill, %% (default 8; 0 = off). Shown with each BUY.")
    ap.add_argument("--max-beta", type=float, default=None,
                    help="old rule, off by default: drop high-beta stocks AFTER ranking, no replacement")
    ap.add_argument("--source", choices=["auto", "alpaca", "yahoo"], default="auto",
                    help="live data: auto = Alpaca, falling back to Yahoo")
    ap.add_argument("--notify", action="store_true", help="push the picks to your phone via ntfy")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-html", action="store_true", help="skip the HTML report (cards with news, charts, analysts)")
    ap.add_argument("--review", action="store_true", help="paper-trading results of logged picks")
    ap.add_argument("--cost-bps", type=float, default=2.0, help="round-trip cost used by --review")
    load_env()
    args = ap.parse_args()
    if args.slots is None:
        args.slots = args.top
    if args.capital is None:
        args.capital = float(os.environ.get("OVERNIGHT_CAPITAL", 0) or DEFAULT_CAPITAL)

    if args.review:
        return review(args.cost_bps)

    now_ny = dt.datetime.now(NY)
    today = now_ny.date()
    if now_ny.weekday() >= 5:
        print("Weekend - the market is closed.")
        return
    t = now_ny.time()
    if t < dt.time(9, 30) or t > dt.time(16, 0):
        print(f"Note: it is {now_ny:%H:%M} in New York - the market is closed; numbers may be stale.")
    elif t < dt.time(15, 0):
        print(f"Note: it is only {now_ny:%H:%M} in New York. The plan is tested on the close; "
              "run again around 15:30-15:45 for the real picks.")
    elif t > dt.time(15, 50):
        print("Note: it is after 15:50 New York - the MOC order deadline has passed.")

    tickers = sp500_tickers()
    hist = daily_history(sorted(set(tickers) | {"SPY"}), today)
    symbols = [s for s in sorted(set(tickers) | {"SPY"}) if s in hist.columns]

    live = None
    if args.source in ("auto", "alpaca"):
        print("Fetching live data from Alpaca ...")
        live = live_alpaca(symbols, today)
    if (live is None or "SPY" not in live.index) and args.source in ("auto", "yahoo"):
        print("Fetching live data from Yahoo ...")
        live = live_yahoo(symbols, today)
    if live is None or "SPY" not in live.index:
        print("No live data for today - is the market open?")
        return 1

    nxt = next_trading_day(today)
    earnings = earnings_finnhub(today, nxt)
    earn_src = "Finnhub" if earnings is not None else "Yahoo only (no FINNHUB_API_KEY)"
    earnings = earnings or {}

    market_ok, spy, tbl = make_picks(hist, live, earnings, today, args.top, args.max_beta, rank_max_beta=args.rank_max_beta)
    yahoo_earn = earnings_yahoo(list(tbl.index), today, nxt)          # second opinion for the top 3
    if yahoo_earn:
        for t2, v in yahoo_earn.items():
            earnings.setdefault(t2, v)
        market_ok, spy, tbl = make_picks(hist, live, earnings, today, args.top, args.max_beta, rank_max_beta=args.rank_max_beta)
    earn_src += f" + Yahoo (top {args.top})"

    tbl = add_shares(tbl, args.capital, args.slots, args.stop_pct)
    text = format_report(tbl, market_ok, spy, now_ny, live.attrs.get("source", ""), earn_src,
                         args.capital, args.slots)
    print("\n" + text)
    if not args.no_log:
        log_run(tbl, now_ny, live.attrs.get("source", ""), market_ok)
        print(f"\nLogged to {LOG_PATH}")
    html_ok = False
    if not args.no_html:
        try:
            build_html(tbl, market_ok, spy, now_ny, live.attrs.get("source", ""), earn_src,
                       args.capital, args.slots, notify_phone=args.notify)
            html_ok = True
        except Exception as e:
            print(f"HTML report failed ({type(e).__name__}: {e}) - the picks above are still valid")
    if args.notify and not html_ok:
        buys = tbl[tbl["decision"] == "BUY"]
        title = (f"Overnight: BUY {', '.join(buys.index)}" if len(buys) else "Overnight: no buys tonight")
        notify(text, title)


if __name__ == "__main__":
    sys.exit(main())
