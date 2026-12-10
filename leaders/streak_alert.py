"""
leaders/streak_alert.py -- one phone push a day listing stocks on day 3 or day 4 of a
run where they closed UP *and* beat the market every day, plus a GREEN-3 section: stocks
with exactly 3 green candles in a row (close > open) and Stochastic RSI %K above %D.

  * market = equal-weight average of the universe. The S&P 500 is tech-heavy, so in a
    tech sell-off almost every non-tech stock "beats SPY"; equal weight filters that out.
  * universe = the tickers in data/{l,m,s}market_data.pkl (whatever your screener cached).
  * tags on each stock:
      RS-TURN   1-month relative-strength rank jumped >= 30 points in the last 3 weeks
                (how TKO looked on Nov 4, 2026, four weeks before its 9-day run)
      >50d/<50d price vs its 50-day average
      vol 1.3x  average volume during the streak vs the 50-day average before it
      pb -8%    how far below its 21-day high the stock was when the streak started
      beta 1.3  beta vs SPY from the last 252 daily returns (same as the overnight plan);
                with --cached (no SPY in the cache) it is vs the equal-weight market

Backtest (1 year, 408 stocks, Dec 2026): a 3-day streak on its own had NO edge -- over the
next 20 days it averaged -0.26% vs the market (48% beat it). With RS-TURN it was about
flat (+0.18%). Use this as a "go look at the chart" alert, not a buy signal; entries still
come from the v2 pullback setup.
GREEN-3 (same data, Dec 2026): also no edge -- +/-0.3% vs the market over 5-20 days, 47-51% beat
it, with or without RS-TURN.

Usage:
  ./shellscripts/run_local.sh run_streak_alert.py                 # fresh 1y download, send ntfy digest
  ./shellscripts/run_local.sh run_streak_alert.py --no-push       # print only
  ./shellscripts/run_local.sh run_streak_alert.py --cached        # use the cached pkl files, no download
  ./shellscripts/run_local.sh run_streak_alert.py --cached --asof 2026-11-25 --no-push   # replay a past day
"""
import argparse
import datetime as dt
import os
import pickle
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

try:  # same .env loading as screener_v1/enrich_html.py (NTFY_TOPIC lives there)
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
    load_dotenv()
except ImportError:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKLS = [os.path.join(ROOT, "data", f"{s}market_data.pkl") for s in "lms"]

CONFIG = {
    "STREAK_DAYS": (3, 4),        # alert on these streak lengths (day 3 = new, day 4 = continuing)
    "MIN_DOLLAR_VOL": 20e6,       # skip thin stocks: 50-day average $ volume
    "RS_TURN_JUMP": 30,           # RS-TURN: 1-month RS rank up by this many points ...
    "RS_TURN_LOOKBACK": 15,       # ... versus this many trading days ago
    "GREEN_DAYS": 3,              # GREEN-3: exactly this many green candles (close > open) in a row ...
    "GREEN_KD_ALL_DAYS": False,   # ... with Stoch RSI %K > %D today (True: on every one of those days)
    "BETA_WINDOW": 252,           # daily returns used for beta (as overnight_3ll rolling_beta)
    "MAX_BETA": 2,                # keep only stocks with beta below this (None = no beta filter)
    "PUSH_MAX_LINES": 12,         # per section in the phone notification (CSV has all)
}


# ---------------------------------------------------------------- data
def load_cached() -> pd.DataFrame:
    frames = []
    for p in PKLS:
        if os.path.exists(p):
            with open(p, "rb") as f:
                frames.append(pickle.load(f)["data"])
    if not frames:
        raise SystemExit("no data/{l,m,s}market_data.pkl found - run the screener first")
    data = pd.concat(frames, axis=1)
    return data.loc[:, ~data.columns.duplicated()]


def download(tickers: list[str]) -> pd.DataFrame:
    import yfinance as yf
    return yf.download(tickers + ["SPY"], period="1y", auto_adjust=False, progress=False, threads=True)


# ---------------------------------------------------------------- signal
def streak(mask: pd.DataFrame) -> pd.DataFrame:
    """Consecutive-True count per column (resets to 0 on False)."""
    a = mask.to_numpy(bool)
    out = np.zeros(a.shape, int)
    for i in range(len(a)):
        out[i] = np.where(a[i], (out[i - 1] if i else 0) + 1, 0)
    return pd.DataFrame(out, index=mask.index, columns=mask.columns)


def scan(data: pd.DataFrame, asof: str | None = None) -> tuple[pd.DataFrame, dict]:
    if asof:
        data = data.loc[:pd.Timestamp(asof)]
    px = data["Adj Close"].astype(float)
    cl = data["Close"].astype(float)
    vol = data["Volume"].astype(float)
    spy = px["SPY"] if "SPY" in px else None
    px = px.drop(columns="SPY", errors="ignore").dropna(axis=1, thresh=200).ffill()
    cl, vol = cl[px.columns], vol[px.columns]
    op = data["Open"].astype(float)[px.columns]

    r = px.pct_change(fill_method=None)
    mr = r.clip(-0.5, 0.5).mean(axis=1)                 # equal-weight market
    beat = streak((r > 0) & r.sub(mr, axis=0).gt(0))
    r21 = (px / px.shift(21) - 1).rank(axis=1, pct=True) * 100
    ma50 = px.rolling(50).mean()
    vavg = vol.rolling(50).mean()
    dollar = (cl * vol).rolling(50).mean()
    if ROOT not in sys.path:                             # also when started as python leaders/streak_alert.py
        sys.path.insert(0, ROOT)
    from common.indicators import calculate_stoch_rsi    # same Stoch RSI (14, 14, 3, 3) as the v1 screener
    stoch_k, stoch_d = calculate_stoch_rsi(cl)
    green = streak(cl > op)
    bench = spy.pct_change(fill_method=None) if spy is not None else mr   # SPY, else equal-weight market
    w = CONFIG["BETA_WINDOW"]
    rw, bw = r.iloc[-w:], bench.reindex(r.index).iloc[-w:]
    beta = rw.apply(lambda col: col.cov(bw)) / bw.var()
    kd_run = streak(stoch_k > stoch_d)

    def row(t, k, kind):
        if dollar[t].iloc[-1] < CONFIG["MIN_DOLLAR_VOL"]:
            return None
        if CONFIG["MAX_BETA"] is not None and pd.notna(beta[t]) and beta[t] >= CONFIG["MAX_BETA"]:
            return None
        p, start = px[t].iloc[-1], px[t].iloc[-1 - k]
        jump = r21[t].iloc[-1] - r21[t].iloc[-1 - CONFIG["RS_TURN_LOOKBACK"]]
        return {
            "kind": kind, "ticker": t, "days": k, "price": round(p, 2),
            "streak_pct": (p / start - 1) * 100,
            "vs_mkt_pct": ((1 + r[t].iloc[-k:]).prod() - (1 + mr.iloc[-k:]).prod()) * 100,
            "rs_turn": bool(jump >= CONFIG["RS_TURN_JUMP"]),
            "rs21_rank": r21[t].iloc[-1], "rs21_jump": jump,
            "vs50_pct": (p / ma50[t].iloc[-1] - 1) * 100,
            "vol_x": vol[t].iloc[-k:].mean() / vavg[t].iloc[-1 - k],
            "pullback_pct": (start / px[t].iloc[-1 - k - 21:-k].max() - 1) * 100,
            "stoch_k": stoch_k[t].iloc[-1], "stoch_d": stoch_d[t].iloc[-1],
            "beta": beta[t],
            "dollar_vol_M": dollar[t].iloc[-1] / 1e6,
        }

    rows = []
    n = beat.iloc[-1]
    for t in n[n.isin(CONFIG["STREAK_DAYS"])].index:
        rows.append(row(t, int(n[t]), "streak"))
    g = CONFIG["GREEN_DAYS"]
    kd_need = g if CONFIG["GREEN_KD_ALL_DAYS"] else 1
    gl = green.iloc[-1]
    for t in gl[(gl == g) & (kd_run.iloc[-1] >= kd_need)].index:
        rows.append(row(t, g, "green3"))
    df = pd.DataFrame([x for x in rows if x])
    if not df.empty:
        df = df.sort_values(["kind", "rs_turn", "vs_mkt_pct"], ascending=[False, False, False]).round(2)
    ctx = {
        "date": px.index[-1].date(),
        "universe": px.shape[1],
        "mkt_1d": mr.iloc[-1] * 100,
        "spy_1d": (spy.iloc[-1] / spy.iloc[-2] - 1) * 100 if spy is not None and spy.notna().iloc[-2:].all() else None,
    }
    return df, ctx


# ---------------------------------------------------------------- output
def _line(row) -> str:
    tags = ["RS-TURN"] if row.rs_turn else []
    tags.append(">50d" if row.vs50_pct > 0 else "<50d")
    tags.append(f"vol {row.vol_x:.1f}x")
    if row.pullback_pct <= -5:
        tags.append(f"pb {row.pullback_pct:.0f}%")
    if pd.notna(row.beta):
        tags.append(f"beta {row.beta:.1f}")
    if row.kind == "green3":
        tags.append(f"K {row.stoch_k:.0f}>D {row.stoch_d:.0f}")
    return f"{row.ticker} ${row.price:g} {row.streak_pct:+.1f}% (vs mkt {row.vs_mkt_pct:+.1f}) | " + " ".join(tags)


def digest(df: pd.DataFrame, ctx: dict, provisional: bool) -> tuple[str, str]:
    st = df[df.kind == "streak"] if not df.empty else df
    new = st[st.days == 3] if not st.empty else st
    cont = st[st.days == 4] if not st.empty else st
    grn = df[df.kind == "green3"] if not df.empty else df
    n_rs = int(df.drop_duplicates("ticker").rs_turn.sum()) if not df.empty else 0
    title = (f"{'[intraday] ' if provisional else ''}Streaks {ctx['date']}: {len(new)} new, {len(cont)} day-4, "
             f"{len(grn)} green-3, {n_rs} RS-turn")
    m = CONFIG["PUSH_MAX_LINES"]
    parts = []
    for name, part in (("NEW - day 3", new), ("DAY 4", cont), ("GREEN-3 (K>D)", grn)):
        if part.empty:
            continue
        lines = [_line(r) for r in part.head(m).itertuples()]
        if len(part) > m:
            lines.append(f"... +{len(part) - m} more in the CSV")
        parts.append(f"{name}\n" + "\n".join(lines))
    mkt = f"Market (equal-weight) {ctx['mkt_1d']:+.1f}% today"
    if ctx["spy_1d"] is not None:
        mkt += f", SPY {ctx['spy_1d']:+.1f}%"
    parts.append(mkt + ". Watchlist alert, not a buy signal.")
    return title, "\n\n".join(parts) if parts else "No 3-4 day streaks today."


def send_ntfy(title: str, message: str) -> bool:
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("ntfy: NTFY_TOPIC not set - printed only")
        return False
    server = (os.environ.get("NTFY_SERVER") or "https://ntfy.sh").rstrip("/")
    headers = {"Title": title.encode("ascii", "replace").decode(), "Tags": "chart_with_upwards_trend"}
    if os.environ.get("NTFY_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['NTFY_TOKEN']}"
    try:
        requests.post(f"{server}/{topic}", data=message.encode("utf-8"), headers=headers, timeout=20).raise_for_status()
        print("ntfy: sent")
        return True
    except requests.RequestException as e:
        print(f"ntfy: failed ({e})")
        return False


def market_still_open(last_bar: dt.date) -> bool:
    now = dt.datetime.now(ZoneInfo("America/New_York"))
    return last_bar == now.date() and now.weekday() < 5 and now.time() < dt.time(16, 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cached", action="store_true", help="use data/*market_data.pkl, no download")
    ap.add_argument("--asof", help="replay as of this date (YYYY-MM-DD)")
    ap.add_argument("--no-push", action="store_true", help="print, don't send to ntfy")
    a = ap.parse_args(argv)

    cached = load_cached()
    data = cached
    if not a.cached:
        tickers = sorted(set(cached.columns.get_level_values(1)))
        try:
            data = download(tickers)
            print(f"downloaded {len(tickers)} tickers + SPY")
        except Exception as e:
            print(f"download failed ({e}) - using cached data")

    df, ctx = scan(data, a.asof)
    provisional = not a.asof and market_still_open(ctx["date"])
    title, msg = digest(df, ctx, provisional)
    print(title)
    print(msg)

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    out = os.path.join(ROOT, "reports", f"streaks_{ctx['date']}.csv")
    df.to_csv(out, index=False)
    print(f"saved {out}")
    if not a.no_push:
        send_ntfy(title, msg)


if __name__ == "__main__":
    main()
