"""
Data layer for the gap + ORB backtest.

- Daily bars (Alpaca SIP, split-adjusted) for the universe + SPY
- 1-minute bars 04:00-11:35 ET, fetched ONLY for candidate days (loose daily-open-gap
  prefilter), always including SPY
- Earnings dates from yfinance
Everything is cached as pickle files under the cache dir, so re-runs are fast.

Credentials: APCA_API_KEY_ID / APCA_API_SECRET_KEY (or ALPACA_API_KEY / ALPACA_SECRET_KEY).
Historical SIP data works on Alpaca's free plan as long as the request ends more
than 15 minutes ago.
"""
from __future__ import annotations

import io
import logging
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

NY = "America/New_York"
log = logging.getLogger("orb_gap")


# --------------------------------------------------------------------------- client

def get_client():
    from alpaca.data.historical import StockHistoricalDataClient

    key = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
    sec = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
    if not key or not sec:
        raise SystemExit("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY (or ALPACA_API_KEY / ALPACA_SECRET_KEY).")
    return StockHistoricalDataClient(key, sec)


def _fetch_bars(client, symbols, timeframe, start: datetime, end: datetime) -> pd.DataFrame:
    """One Alpaca bars request (alpaca-py paginates internally), with retries."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest

    req = StockBarsRequest(
        symbol_or_symbols=list(symbols),
        timeframe=timeframe,
        start=start,
        end=end,
        adjustment=Adjustment.SPLIT,
        feed=DataFeed.SIP,
    )
    for attempt in range(6):
        try:
            df = client.get_stock_bars(req).df
            break
        except Exception as e:  # rate limit / transient network
            wait = 2 ** attempt
            log.warning("Alpaca request failed (%s); retry in %ss", e, wait)
            time.sleep(wait)
    else:
        raise RuntimeError("Alpaca request kept failing")
    if df is None or df.empty:
        return pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    df = df.reset_index()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY)
    return df[["symbol", "timestamp", "open", "high", "low", "close", "volume"]]


# --------------------------------------------------------------------------- universe

def load_tickers(path: str | None) -> list[str]:
    """Tickers from a txt/csv file (first column), or current S&P 500 from Wikipedia.

    Note: current constituents => survivorship bias for past years (stocks that were
    added because they went up are in the sample; removed losers are not).
    """
    if path:
        p = Path(path)
        if p.suffix.lower() == ".csv":
            syms = pd.read_csv(p).iloc[:, 0].astype(str).tolist()
        else:
            syms = [s.strip() for s in p.read_text().replace(",", "\n").splitlines()]
    else:
        import requests

        html = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        ).text
        syms = pd.read_html(io.StringIO(html))[0]["Symbol"].astype(str).tolist()
    syms = sorted({s.strip().upper().replace("-", ".") for s in syms if s and s.strip()})
    return [s for s in syms if s != "SPY"]


def load_pit_membership(start: date, end: date):
    """Point-in-time S&P 500 membership snapshots from the repo's
    common/survivorship_free_universe (fja05680/sp500 history).

    Returns a sorted list of (snapshot_date, set_of_symbols) covering [start, end].
    """
    from common.survivorship_free_universe import _download_membership_history

    hist = _download_membership_history().sort_values("date")
    hist = hist[hist["date"] <= pd.Timestamp(end)]
    first = hist[hist["date"] <= pd.Timestamp(start)].tail(1)
    rows = pd.concat([first, hist[hist["date"] > pd.Timestamp(start)]])
    norm = lambda t: t.strip().upper().replace("-", ".")
    return [(pd.Timestamp(r.date).date(), {norm(t) for t in str(r.tickers).split(",") if t.strip()})
            for r in rows.itertuples()]


def members_on(snaps, d: date) -> set:
    """Symbols that were S&P 500 members on date d (latest snapshot on or before d)."""
    import bisect

    i = bisect.bisect_right([s[0] for s in snaps], d) - 1
    return snaps[max(i, 0)][1]


# --------------------------------------------------------------------------- daily

def load_daily(client, symbols: list[str], start: date, end: date, cache_dir: Path) -> pd.DataFrame:
    """Daily bars from start-420 days (for beta/ATR history) to end, incl. SPY."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"daily_{start}_{end}_{len(symbols)}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    from alpaca.data.timeframe import TimeFrame

    t0 = datetime.combine(start - timedelta(days=420), datetime.min.time())
    t1 = datetime.combine(end + timedelta(days=1), datetime.min.time())
    allsyms = ["SPY"] + symbols
    parts = []
    for i in range(0, len(allsyms), 100):
        chunk = allsyms[i : i + 100]
        log.info("daily bars %d-%d / %d", i, i + len(chunk), len(allsyms))
        parts.append(_fetch_bars(client, chunk, TimeFrame.Day, t0, t1))
    df = pd.concat(parts, ignore_index=True)
    df["date"] = df["timestamp"].dt.date
    df = df.drop(columns="timestamp").sort_values(["symbol", "date"]).reset_index(drop=True)
    df.to_pickle(f)
    return df


# --------------------------------------------------------------------------- intraday

def load_intraday(client, cands_by_date: dict[date, list[str]], cache_dir: Path) -> dict[date, pd.DataFrame]:
    """1-minute bars 04:00-11:35 ET per candidate date (candidate symbols + SPY)."""
    from alpaca.data.timeframe import TimeFrame
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(NY)
    d_dir = cache_dir / "intraday"
    d_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    n = len(cands_by_date)
    for k, (d, syms) in enumerate(sorted(cands_by_date.items())):
        want = sorted(set(syms) | {"SPY"})
        f = d_dir / f"{d}.pkl"
        have = None
        if f.exists():
            have = pd.read_pickle(f)
            missing = sorted(set(want) - set(have["symbol"].unique()) - set(have.attrs.get("empty", [])))
        else:
            missing = want
        if missing:
            if k % 25 == 0:
                log.info("intraday %s (%d/%d), %d symbols", d, k + 1, n, len(missing))
            t0 = datetime(d.year, d.month, d.day, 4, 0, tzinfo=tz)
            t1 = datetime(d.year, d.month, d.day, 11, 35, tzinfo=tz)
            new = _fetch_bars(client, missing, TimeFrame.Minute, t0, t1)
            empty = sorted(set(missing) - set(new["symbol"].unique()))
            have = new if have is None else pd.concat([have, new], ignore_index=True)
            have.attrs["empty"] = sorted(set(have.attrs.get("empty", [])) | set(empty))
            have.to_pickle(f)
        out[d] = have[have["symbol"].isin(want)]
    return out


# --------------------------------------------------------------------------- earnings

def load_earnings(symbols: list[str], cache_dir: Path) -> dict[str, list[date]]:
    """Past/future earnings dates per symbol from yfinance (cached).

    Symbols yfinance can't answer for get an empty list; the backtest treats them as
    'unknown' and excludes them by default (conservative).
    """
    import yfinance as yf

    f = cache_dir / "earnings.csv"
    known: dict[str, list[date]] = {}
    if f.exists():
        e = pd.read_csv(f, parse_dates=["date"])
        for s, g in e.groupby("symbol"):
            known[s] = sorted(d.date() for d in g["date"].dropna())
    todo = [s for s in symbols if s not in known]
    rows = []
    for i, s in enumerate(todo):
        if i % 50 == 0:
            log.info("earnings %d/%d", i, len(todo))
        dates: list[date] = []
        try:
            ed = yf.Ticker(s.replace(".", "-")).get_earnings_dates(limit=28)
            if ed is not None and len(ed):
                idx = pd.DatetimeIndex(ed.index)
                if idx.tz is not None:
                    idx = idx.tz_convert(NY)
                dates = sorted(set(idx.date))
        except Exception as ex:
            log.debug("earnings %s failed: %s", s, ex)
        known[s] = dates
        rows += [{"symbol": s, "date": d} for d in dates] or [{"symbol": s, "date": None}]
        time.sleep(0.2)
    if rows:
        new = pd.DataFrame(rows)
        old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["symbol", "date"])
        pd.concat([old, new], ignore_index=True).to_csv(f, index=False)
    return known
