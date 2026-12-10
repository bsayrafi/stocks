#!/usr/bin/env python3
"""
candidate_plans/run_alt_below50_backtest.py -- multi-year check of the "alternating candles
below the 50-day average" idea before it becomes a plan.

Signal (entry at the close of the 4th candle):
    4 candles that alternate green/red (G R G R or R G R G; green = close > open)
    and the price (adjusted close) is below its 50-day average.

Found on Dec 10, 2026 on one year of the screener's cached data (473 stocks):
    over 20 days +0.65% vs the equal-weight market (52% beat it), vs +0.37% for ANY stock
    below its 50-day average. Best variants (> 5% below the 50-day, or >= 10% off the
    21-day high) about +1%. Inside a long-term uptrend (above the 200-day) it failed.
This script reruns that test over several years and shows each year on its own, to see
whether it survives outside the 2026 laggard rebound.

Universe (default): every stock that was in the S&P 500 at any time in the window
(point-in-time membership, common/survivorship_free_universe.py), so names that dropped
out are tested too. Yahoo has no prices for many delisted names; those are listed as
missing in the output -- a residual survivorship bias worth knowing about.

Returns are excess returns vs the equal-weight average of the universe. "net" columns
subtract --cost-bps (round trip). Stocks need a 50-day average dollar volume >= $20M.

Usage (from the project root, needs internet for Yahoo):
  python candidate_plans/run_alt_below50_backtest.py                  # 5 years, S&P 500 point-in-time
  python candidate_plans/run_alt_below50_backtest.py --years 8
  python candidate_plans/run_alt_below50_backtest.py --universe screener   # tickers in data/*market_data.pkl
  python candidate_plans/run_alt_below50_backtest.py --cached         # 1 year from data/*market_data.pkl, no download
  python candidate_plans/run_alt_below50_backtest.py --refresh        # re-download prices
Prices are cached in cache/candidate_plans/; the report is also saved to results/candidate_plans/.
"""
import argparse
import datetime as dt
import io
import os
import pickle
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CACHE_DIR = os.path.join(ROOT, "cache", "candidate_plans")
OUT_DIR = os.path.join(ROOT, "results", "candidate_plans")
SCREENER_PKLS = [os.path.join(ROOT, "data", f"{s}market_data.pkl") for s in "lms"]

CONFIG = {
    "MIN_DOLLAR_VOL": 20e6,     # 50-day average dollar volume
    "HORIZONS": (5, 10, 20),    # trading days held after the signal
    "MIN_HISTORY": 200,         # days of prices a stock needs to be tested
}


# ---------------------------------------------------------------- universe and prices
def sp500_point_in_time(years: int) -> list[str]:
    from common.survivorship_free_universe import _point_in_time_union
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * years)
    return sorted(t.replace(".", "-") for t in _point_in_time_union(start, end))


def screener_tickers() -> list[str]:
    cols = set()
    for p in SCREENER_PKLS:
        if os.path.exists(p):
            with open(p, "rb") as f:
                cols |= set(pickle.load(f)["data"].columns.get_level_values(1))
    if not cols:
        raise SystemExit("no data/{l,m,s}market_data.pkl found - run run_v1_intraday_vwap.py first")
    return sorted(cols - {"SPY"})


def load_screener_cache() -> pd.DataFrame:
    frames = []
    for p in SCREENER_PKLS:
        if os.path.exists(p):
            with open(p, "rb") as f:
                frames.append(pickle.load(f)["data"])
    if not frames:
        raise SystemExit("no data/{l,m,s}market_data.pkl found")
    data = pd.concat(frames, axis=1)
    return data.loc[:, ~data.columns.duplicated()]


def download(tickers: list[str], years: int, name: str, refresh: bool) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"prices_{name}_{years}y.pkl")
    if os.path.exists(path) and not refresh:
        cached = pd.read_pickle(path)
        if set(cached["requested"]) >= set(tickers):
            print(f"Using cached prices: {os.path.relpath(path, ROOT)} (saved {cached['saved']}; --refresh to update)")
            return cached["data"]
    import yfinance as yf
    parts = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        print(f"  downloading {i + 1}-{i + len(chunk)} of {len(tickers)} ...")
        parts.append(yf.download(chunk, period=f"{years}y", auto_adjust=False, progress=False,
                                 threads=True, group_by="column"))
    data = pd.concat(parts, axis=1)
    data = data.loc[:, ~data.columns.duplicated()]
    pd.to_pickle({"data": data, "requested": tickers, "saved": str(dt.date.today())}, path)
    return data


# ---------------------------------------------------------------- signal
def streak(mask: pd.DataFrame) -> pd.DataFrame:
    a = mask.to_numpy(bool)
    out = np.zeros(a.shape, int)
    for i in range(len(a)):
        out[i] = np.where(a[i], (out[i - 1] if i else 0) + 1, 0)
    return pd.DataFrame(out, index=mask.index, columns=mask.columns)


def build(data: pd.DataFrame):
    px = data["Adj Close"].astype(float).drop(columns="SPY", errors="ignore")
    px = px.dropna(axis=1, thresh=CONFIG["MIN_HISTORY"])
    c = px.columns
    op, cl, vol = (data[f][c].astype(float) for f in ("Open", "Close", "Volume"))
    listed = px.notna()                       # only test a stock while it has prices
    px = px.ffill().where(listed.cummax())

    r = px.pct_change(fill_method=None).where(listed)          # no flat "returns" after a delisting
    mr = r.clip(-0.5, 0.5).mean(axis=1)                       # equal-weight market
    liquid = (cl * vol).rolling(50).mean() >= CONFIG["MIN_DOLLAR_VOL"]
    green, red = cl > op, cl < op
    G = lambda k: green.shift(k, fill_value=False)
    R = lambda k: red.shift(k, fill_value=False)
    alt4 = (G(3) & R(2) & G(1) & R(0)) | (R(3) & G(2) & R(1) & G(0))
    ma50, ma200 = px.rolling(50).mean(), px.rolling(200, min_periods=150).mean()
    below = px < ma50
    dist = px / ma50 - 1
    net_up = cl > op.shift(3)
    off_high = px / px.rolling(21).max() - 1

    signals = {
        "all stock-days (baseline)":            listed,
        "below 50d avg, any day (reference)":   below,
        "alt 4 + above 50d avg":                alt4 & ~below,
        "alt 4 + below 50d avg  <-- the idea":  alt4 & below,
        "  ... net up over the 4 days":         alt4 & below & net_up,
        "  ... > 5% below 50d avg":             alt4 & (dist < -0.05),
        "  ... >= 10% off 21d high":            alt4 & below & (off_high <= -0.10),
        "  ... but above 200d avg":             alt4 & below & (px > ma200),
    }
    return px, mr, liquid & listed, signals


def report(px, mr, ok_base, signals, cost_bps):
    mlev = (1 + mr).cumprod()
    cost = cost_bps / 100
    print(f"universe tested: {px.shape[1]} stocks, {px.index[0].date()} .. {px.index[-1].date()}; "
          f"entry at the close; cost {cost_bps:g} bps round trip")
    by_year = {}
    for H in CONFIG["HORIZONS"]:
        ex = (px.shift(-H) / px - 1).sub(mlev.shift(-H) / mlev - 1, axis=0) * 100
        ok = ex.notna() & ok_base
        print(f"\n--- next {H} trading days: excess return vs equal-weight market (%) ---")
        print(f"{'signal':38s} {'n':>7s} {'mean':>6s} {'net':>6s} {'median':>7s} {'beat%':>6s} {'per-day':>8s}")
        for name, m in signals.items():
            e = ex.where(m & ok)
            s = e.stack().dropna()                 # newer pandas keeps NaN in stack()
            if s.empty:
                continue
            per_day = e.mean(axis=1).dropna().mean()
            net = s.mean() - (cost if "baseline" not in name and "reference" not in name else 0)
            print(f"{name:38s} {len(s):7d} {s.mean():6.2f} {net:6.2f} {s.median():7.2f} "
                  f"{(s > 0).mean() * 100:6.1f} {per_day:8.2f}")
            if H == max(CONFIG["HORIZONS"]):
                by_year[name] = s.groupby(s.index.get_level_values(0).year).agg(["mean", "count"])
    H = max(CONFIG["HORIZONS"])
    years = sorted({y for v in by_year.values() for y in v.index if v.loc[y, "count"] > 0})
    print(f"\n--- by year, next {H} days: mean excess % (signals) ---")
    print(f"{'signal':38s} " + " ".join(f"{y:>13d}" for y in years))
    for name, t in by_year.items():
        cells = [f"{t.loc[y, 'mean']:6.2f} ({int(t.loc[y, 'count']):>5d})" if y in t.index and t.loc[y, "count"] > 0 else " " * 13 for y in years]
        print(f"{name:38s} " + " ".join(cells))
    print("\nRead it as: does 'the idea' beat the reference (any stock below its 50-day) in most years, "
          "after costs? If only in one year, it was that year's market, not a plan.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--universe", choices=("sp500", "screener"), default="sp500")
    ap.add_argument("--cached", action="store_true", help="use data/*market_data.pkl (1 year), no download")
    ap.add_argument("--refresh", action="store_true", help="download prices again")
    ap.add_argument("--cost-bps", type=float, default=10)
    a = ap.parse_args(argv)

    if a.cached:
        data, label = load_screener_cache(), "screener cache, 1y"
    else:
        tickers = sp500_point_in_time(a.years) if a.universe == "sp500" else screener_tickers()
        print(f"{a.universe}: {len(tickers)} tickers requested, {a.years} years")
        data = download(tickers, a.years, a.universe, a.refresh)
        have = set(data["Adj Close"].dropna(axis=1, how="all").columns)
        missing = sorted(set(tickers) - have)
        if missing:
            print(f"no Yahoo prices for {len(missing)} tickers (mostly delisted/renamed): "
                  f"{', '.join(missing[:25])}{' ...' if len(missing) > 25 else ''}")
        label = f"{a.universe}, {a.years}y"

    buf = io.StringIO()
    with redirect_stdout(buf):
        report(*build(data), a.cost_bps)
    text = buf.getvalue()
    print(text)
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "cached" if a.cached else f"{a.universe}_{a.years}y"
    out = os.path.join(OUT_DIR, f"alt_below50_{tag}_{dt.date.today()}.txt")
    with open(out, "w") as f:
        f.write(f"alt-below-50 backtest ({label}), run {dt.datetime.now():%Y-%m-%d %H:%M}\n\n{text}")
    print(f"saved {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
