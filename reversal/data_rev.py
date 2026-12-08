"""
Data for the reversal backtests (daily bars only):
- daily bars, Alpaca SIP, adjustment=ALL (splits + dividends + spin-offs), for every
  stock that was in the S&P 500 at any point since the start date (point-in-time
  membership from common/survivorship_free_universe), plus SPY
- earnings dates from yfinance with a long history (cached, earnings_long.csv)
- VIX daily closes from yfinance (^VIX)
All cached under the cache dir.
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from orb_gap.data_orb_gap import NY, get_client, load_pit_membership, members_on  # noqa: F401

log = logging.getLogger("reversal")


def _bars(client, syms, start: datetime, end: datetime) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    req = StockBarsRequest(symbol_or_symbols=list(syms), timeframe=TimeFrame.Day, start=start, end=end,
                           adjustment=Adjustment.ALL, feed=DataFeed.SIP)
    for attempt in range(6):
        try:
            df = client.get_stock_bars(req).df
            break
        except Exception as e:
            log.warning("Alpaca request failed (%s); retry in %ss", e, 2 ** attempt)
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError("Alpaca request kept failing")
    if df is None or df.empty:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY).dt.date
    return df[["symbol", "date", "open", "high", "low", "close", "volume"]]


def load_daily_all(client, syms: list[str], start: date, end: date, cache: Path) -> pd.DataFrame:
    """Daily bars from start-420 days (indicator warm-up) to end, incl. SPY."""
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"daily_all_{start}_{end}_{len(syms)}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    t0 = datetime.combine(start - timedelta(days=420), datetime.min.time())
    t1 = datetime.combine(end + timedelta(days=1), datetime.min.time())
    allsyms = ["SPY"] + sorted(s for s in syms if s != "SPY")
    parts = []
    for i in range(0, len(allsyms), 50):
        log.info("daily bars %d-%d / %d", i, min(i + 50, len(allsyms)), len(allsyms))
        parts.append(_bars(client, allsyms[i : i + 50], t0, t1))
    df = pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    missing = sorted(set(allsyms) - set(df["symbol"].unique()))
    log.info("got %d symbols; %d without data (often renamed/delisted tickers)", df["symbol"].nunique(), len(missing))
    df.attrs["missing"] = missing
    df.to_pickle(f)
    return df


def load_earnings_long(symbols: list[str], cache: Path, limit: int = 60) -> dict[str, list[date]]:
    """Earnings dates per symbol (yfinance, ~limit quarters back). Failures -> empty list."""
    import yfinance as yf

    f = cache / "earnings_long.csv"
    known: dict[str, list[date]] = {}
    if f.exists():
        e = pd.read_csv(f)
        for s, g in e.groupby("symbol"):
            known[s] = sorted(pd.to_datetime(g["date"].dropna()).dt.date)
    todo = [s for s in symbols if s not in known]
    rows = []
    for i, s in enumerate(todo):
        if i % 50 == 0:
            log.info("earnings %d/%d", i, len(todo))
        dates: list[date] = []
        try:
            ed = yf.Ticker(s.replace(".", "-")).get_earnings_dates(limit=limit)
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
        if len(rows) > 2000:  # flush periodically so an interrupted run keeps progress
            _append(f, rows)
            rows = []
    if rows:
        _append(f, rows)
    return known


def _append(f: Path, rows: list[dict]) -> None:
    new = pd.DataFrame(rows)
    new.to_csv(f, mode="a", header=not f.exists(), index=False)


def load_vix(start: date, end: date, cache: Path) -> pd.Series:
    import yfinance as yf

    f = cache / f"vix_{start}_{end}.csv"
    if f.exists():
        s = pd.read_csv(f, parse_dates=["date"]).set_index("date")["vix"]
    else:
        h = yf.Ticker("^VIX").history(start=str(start - timedelta(days=420)), end=str(end + timedelta(days=1)), auto_adjust=False)
        s = pd.Series(h["Close"].to_numpy(), index=pd.DatetimeIndex(h.index).tz_localize(None).normalize(), name="vix")
        s.rename_axis("date").to_frame().to_csv(f)
    s.index = pd.DatetimeIndex(s.index).date
    return s
