#!/usr/bin/env python3
"""
live_picker_g2refill.py - evening picks for the overnight G2 + refill plan (ranks 4-5, up 0.3%+ from the open),
optionally with the 4-value SPY filter (1% hysteresis + bounce rule).
Run it about 15:30-15:45 New York time (22:30-22:45 Palestine time in winter), from the repo root:
    python oldplans/run_overnight_5stocks_percentAbove.py     # 0.3% + refill, SPY above its 200-day average (old filter)
    python run_overnight_spy.py        # 0.3% + refill with the 4-value SPY filter

Rules (candidate plan: candidate_plans/run_overnight_tweak_g2_combos.py, full test in
candidate_plans/run_overnight_g2_refill_full_test.py; SPY filter tests in candidate_plans/run_overnight_spy_*.py;
full description in the Bassem_finance project doc overnight-plan-0.3-refill-spy-hysteresis.md)
  0. Market (SPY filter). Default (--spy-band 0, --bounce-pct 0): SPY above its 200-day SMA (using today's
     price), otherwise no trades tonight.
     With --spy-band 1 --bounce-pct 2 (the 4-value filter):
       switch (remembered, worked out from SPY's daily closes): ON when SPY is above its SMA200, OFF when SPY is
       1% or more below, unchanged in between. Tonight's value:
         1 = switch ON, SPY above its SMA200          -> trade, beta <= 3 (normal)
         2 = switch ON, SPY 0-1% below                -> trade, beta <= 2
         3 = switch OFF, SPY 0-1.5% below AND at least 2% above its lowest close of the previous 10 days
             (bounce night; does not change the switch) -> trade, beta <= 2
         0 = anything else                            -> no trades
  1. Leave out stocks whose 1-year beta vs SPY is above 3. Rank the rest of the S&P 500 by today's
     dollar volume (shares traded so far x last price).
  2. Go down ranks 1, 2, 3, 4, 5 and BUY the first 3 that pass every check:
       above its own 200-day SMA | no earnings today or on the next trading day |
       price at least 0.3% above today's open | on value-2/3 nights: beta <= 2 (the ranking does not change;
       a skipped stock keeps its rank and the next rank fills the slot)
     Ranks 4 and 5 are used only to fill slots left empty by ranks 1-3. Ranks 6+ are never used.
     With --intraday-beta (on in the 4-value plan): a stock with under 60 days of history (e.g. a recent IPO) whose
     dollar volume would put it in the top gets a beta estimated from 15-minute returns over its trading days
     so far (at least 10; Alpaca), marked '*' in the report. Under 10 days: no beta, left out (as before).
     With --young-sma-days 60 (on in the 4-value plan): a stock with 60-199 days of history is compared with the
     average of all its closes so far instead of failing "above its own 200-day average". The intraday beta is
     only estimated for stocks old enough for that check.
  3. Buy at the close: MOC order, before 15:50 New York. Each = capital / 3; empty slots stay in cash.
  4. Sell everything at the next open: MKT order, time-in-force OPG, before 9:28 New York.
  5. Safety stop: right after each buy fills, a sell STOP at the fill price x 0.92 (8% below), with
     "trigger outside regular trading hours" on, in the same OCA group as the OPG sell.
  Candle rules (both on in the 4-value plan since 30 Dec 2026): a stock is skipped like any failed check, and the next
  rank up to 5 fills the slot, when
     --skip-hanging-man : lower wick at least 40% of today's range AND price above the highest high of the previous
                          20 trading days
     --skip-gap 2       : today's open is 2 or more normal daily ranges above yesterday's close (normal = average true
                          range % of the previous 20 days)
     Logged: lower_wick_pct, high20, hanging_man, gap_x, decision_no_skips (the decision without these two rules, so
     --review can compare). --warn-hanging-man only warns. Backtest: sections 3.16 and 3.19 of the project doc.
  Market type line (--low-move 2.5; on in the 4-value plan): the normal daily move (average true range % of the previous
     20 days) of ranks 1-5, averaged. Below the limit the report advises not to trade: such nights earned about +0.08% per
     trade after fees in 2005-2026, against +0.22% above it. Advice only - it never changes a pick (section 3.24).
  Plan health line (--health-stop 8 --health-back 4; on in the 4-value plan): how far the plan is below its own highest
     value, worked out from this log's BUY picks (official close -> next open, a third of the account each, minus
     --cost-bps). Decided on the last trading day of each month: 8% or more below the peak -> STOP and hold the index
     fund; back within 4% -> trade again. The picks are still made and logged while stopped (paper trades), because
     that is how the recovery is measured (section 3.27).

Same data, earnings checks, HTML report and phone alert as the current plan (live_picker.py); only the
picking rule differs. Each setting has its own log (overnight_gap/live_picks_g2refill<tag>.csv) and HTML
report (reports/overnight_g2refill_picks<tag>_<date>_<time>.html), so the plans can be paper-traded side by side.
--report-name and --log-name change those names (run_overnight_spy.py: reports/overnight_spy_<date>_<time>.html
and overnight_gap/live_picks_spy.csv; its log still gets a tag when a setting differs from the agreed plan).

Usage (from the repo root)
  python oldplans/run_overnight_5stocks_percentAbove.py                          # tonight's picks
  python oldplans/run_overnight_5stocks_percentAbove.py --capital 25000 --notify # ... with share counts, pushed to your phone
  python oldplans/run_overnight_5stocks_percentAbove.py --review                 # paper-trading results so far
  python oldplans/run_overnight_5stocks_percentAbove.py --min-up 0.25            # the 0.25% version (own log and report)
  python run_overnight_spy.py --spy-status                # SPY filter state only (any time, weekends too)
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import live_picker as lp  # noqa: E402

LOG_PATH = os.path.join(HERE, "live_picks_g2refill.csv")
LABEL = "Overnight G2 + refill picks"
FILE_PREFIX = "overnight_g2refill_picks"
SPY_PLAN_TAG = "_spyfilter_skips_ndx"                 # tag of the agreed SPY plan (run_overnight_spy.py)
SLOTS = 3
MAX_RANK = 5
MIN_UP = 0.3          # % above today's open
# SPY filter defaults = the old rule (SPY above its SMA200). The 4-value filter is SPYFILTER_PLAN below.
SPY_BAND = 0.0        # % below SMA200 the switch tolerates once ON (0 = old rule)
BELOW_BETA = 2.0      # beta limit on value-2/3 nights
BOUNCE_PCT = 0.0      # bounce rule: % above the N-day low (0 = off)
BOUNCE_DAYS = 10
BOUNCE_MAX_BELOW = 1.5
INTRADAY_BETA = False  # estimate beta from 15-minute returns for stocks too new for the daily beta (plan: on)
YOUNG_SMA_DAYS = 0     # stocks with this many..199 days: compare with the average of all closes so far (0 = off)
SPYFILTER_PLAN = dict(spy_band=1.0, below_beta=2.0, bounce_pct=2.0, bounce_days=10, bounce_max_below=1.5,
                      intraday_beta=True, young_sma_days=60)
BACKTEST_NOTE = "~23 bps before costs (0.3% + refill, full test 2016-2026)"
SPYFILTER_NOTE = "~23 bps before costs (0.3% + refill + 4-value SPY filter, backtest 2016-2026)"
NDX_NOTE = ("~27 bps before costs (S&P 500 + Nasdaq-100, backtest 2016-2026; most of the extra from TSLA in 2020 - "
            "expect about the S&P-only ~23 bps)")
NOTES = {(5, 0.25): "~22 bps before costs (0.25% + refill, full test 2016-2026)",
         (5, 0.5): "~23 bps before costs (0.5% + refill, full test 2016-2026)"}
FILTER_NAMES = {0: "off", 1: "on", 2: "on, SPY slightly below its average", 3: "bounce night"}
HM_WICK = 40.0         # hanging man: lower wick at least this % of today's range ...
HM_DAYS = 20           # ... and price above the highest high of this many previous trading days
GAP_DAYS = 20          # opening gap is measured in average true ranges of this many previous trading days
SKIP_GAP_PLAN = 2.0    # the plan's gap limit (--skip-gap)
TOP_MOVE = 5           # market type line: average normal daily move of ranks 1..TOP_MOVE
SKIPS_NOTE = ("~24 bps before costs (0.3% + refill + SPY filter + candle rules, S&P 500, backtest 2016-2026; "
              "the candle rules were chosen on that same history)")
UNIVERSES = {"sp500": "S&P 500", "sp500+ndx": "S&P 500 + Nasdaq-100"}
NDX_TABLE = os.path.join(HERE, "nasdaq100_table.csv")
NDX_FALLBACK_URL = "https://raw.githubusercontent.com/unliftedq/index-constitution/main/latest/nasdaq100.csv"


def nasdaq100_tickers(max_age_days=7):
    """Current Nasdaq-100 members: Wikipedia (like the S&P 500 list), else the GitHub list used by the backtest
    (unliftedq/index-constitution, latest/nasdaq100.csv), else the last cached list. Cached for a week."""
    import time as _t
    from io import StringIO
    fresh = os.path.exists(NDX_TABLE) and _t.time() - os.path.getmtime(NDX_TABLE) < max_age_days * 86400
    if not fresh:
        syms = []
        try:
            import requests
            html = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers={"User-Agent": "Mozilla/5.0"},
                                timeout=30).text
            for t in pd.read_html(StringIO(html)):
                col = next((c for c in t.columns if str(c).strip() in ("Ticker", "Symbol")), None)
                if col is not None and 90 <= len(t) <= 110:
                    syms = t[col].astype(str).str.strip().tolist()
                    break
        except Exception as e:
            print(f"  Nasdaq-100 list from Wikipedia failed ({type(e).__name__}) - trying GitHub")
        if not syms:
            try:
                syms = pd.read_csv(NDX_FALLBACK_URL)["symbol"].astype(str).str.strip().tolist()
            except Exception as e:
                print(f"  Nasdaq-100 list from GitHub failed ({type(e).__name__})")
        if syms:
            pd.DataFrame({"symbol": sorted({x.replace(".", "-") for x in syms})}).to_csv(NDX_TABLE, index=False)
    if not os.path.exists(NDX_TABLE):
        raise SystemExit("No Nasdaq-100 list (no internet and no cached nasdaq100_table.csv)")
    return sorted(pd.read_csv(NDX_TABLE)["symbol"].astype(str).tolist())


def spy_settings(a):
    return dict(spy_band=a.spy_band, below_beta=a.below_beta, bounce_pct=a.bounce_pct, bounce_days=a.bounce_days,
                bounce_max_below=a.bounce_max_below, intraday_beta=a.intraday_beta, young_sma_days=a.young_sma_days)


def filter_on(sf):
    """True when the 4-value SPY filter is in use (otherwise the old SPY > SMA200 rule)."""
    return sf["spy_band"] > 0 or sf["bounce_pct"] > 0


def variant_tag(max_rank, min_up, sf=None):
    """'' for the tested 0.3% + refill settings with the old SPY rule, '_spyfilter' for the agreed 4-value
    filter, else e.g. '_r5_up0.25' / '_band1_bb2_bounce2-10-1.5' - keeps logs and reports of each setting apart."""
    tag = "" if (max_rank, min_up) == (MAX_RANK, MIN_UP) else f"_r{max_rank}_up{min_up:g}"
    if sf and filter_on(sf):
        if sf == SPYFILTER_PLAN:
            tag += "_spyfilter"
        else:
            tag += (f"_band{sf['spy_band']:g}_bb{sf['below_beta']:g}"
                    + (f"_bounce{sf['bounce_pct']:g}-{sf['bounce_days']}-{sf['bounce_max_below']:g}"
                       if sf["bounce_pct"] > 0 else "")
                    + ("_ib" if sf.get("intraday_beta") else "")
                    + (f"_ys{sf['young_sma_days']}" if sf.get("young_sma_days") else ""))
    elif sf:
        tag += ("_ib" if sf.get("intraday_beta") else "") + (f"_ys{sf['young_sma_days']}" if sf.get("young_sma_days") else "")
    return tag


# ----------------------------------------------------------------------------
# SPY filter
# ----------------------------------------------------------------------------
def spy_filter(spy_closes, spy_last, spy_band=SPY_BAND, bounce_pct=BOUNCE_PCT, bounce_days=BOUNCE_DAYS,
               bounce_max_below=BOUNCE_MAX_BELOW, sma_len=200):
    """The SPY filter for tonight.
    spy_closes: SPY daily closes BEFORE today (oldest first); spy_last: SPY's price now.
    Returns dict(value 0-3, switch_prev, switch_now, dist, sma, low, bounce, known)."""
    c = pd.Series(spy_closes).dropna().astype(float)
    if len(c) < sma_len - 1:
        raise ValueError(f"need at least {sma_len - 1} daily SPY closes, got {len(c)}")
    lo = -spy_band / 100
    # switch on each past day, from its own close (SMA200 includes that day's close)
    ratio = (c / c.rolling(sma_len).mean() - 1).dropna()
    on, known = False, False
    for r in ratio.values:
        if r > 0:
            on, known = True, True
        elif r <= lo:
            on, known = False, True
        # in between: unchanged (before the first ON/OFF day it counts as OFF)
    switch_prev = on
    sma = (c.iloc[-(sma_len - 1):].sum() + spy_last) / sma_len
    dist = spy_last / sma - 1
    if dist > 0:
        switch_now = True
    elif dist <= lo:
        switch_now = False
    else:
        switch_now = switch_prev
    low = float(c.iloc[-bounce_days:].min())
    bounce = spy_last / low - 1
    if switch_now and dist > 0:
        value = 1
    elif switch_now:
        value = 2
    elif bounce_pct > 0 and -bounce_max_below / 100 < dist <= 0 and bounce >= bounce_pct / 100 - 1e-12:
        value = 3
    else:
        value = 0
    return dict(value=value, switch_prev=switch_prev, switch_now=switch_now, dist=dist, sma=sma, low=low,
                bounce=bounce, known=known or dist > 0 or dist <= lo)


def spy_adjusted_closes(today=None):
    """SPY daily closes adjusted for dividends (Yahoo 'Adj Close'), oldest first, before `today` if given.
    The backtest's SPY filter used dividend-adjusted prices; on that scale the latest close equals the real
    price, so tonight's live price compares directly. Returns None if the download fails."""
    try:
        import yfinance as yf
        raw = yf.download("SPY", period="15mo", interval="1d", auto_adjust=False, progress=False)
        s = raw["Adj Close"].squeeze().dropna().astype(float)
        s.index = pd.to_datetime(s.index).tz_localize(None)
        if today is not None:
            s = s[s.index.date < today]
        return s if len(s) >= 260 else None
    except Exception as e:
        print(f"  SPY adjusted closes failed ({type(e).__name__}: {e}) - using unadjusted closes")
        return None


def filter_texts(f, sf):
    """(long line for the report, short line for the phone)."""
    v = f["value"]
    beta = f"beta <= {sf['below_beta']:g}" if v in (2, 3) else ("beta <= 3 (normal)" if v == 1 else "-")
    sw = lambda x: "ON" if x else "OFF"
    long = (f"SPY filter: {v} ({FILTER_NAMES[v]}) -> " + ("NO TRADES" if v == 0 else f"trade, {beta}")
            + f" | SPY {100 * f['dist']:+.2f}% vs SMA200 | switch {sw(f['switch_prev'])} -> {sw(f['switch_now'])}"
            + (f" | {100 * f['bounce']:+.2f}% vs {sf['bounce_days']}-day low {f['low']:.2f} "
               f"(bounce night needs >= +{sf['bounce_pct']:g}% and SPY within {sf['bounce_max_below']:g}% below SMA200)"
               if sf["bounce_pct"] > 0 else "")
            + ("" if f["known"] else " | (switch not settled within the price history: counted as OFF)")
            + ("" if f.get("adjusted", True) else " | WARNING: unadjusted SPY closes used (Yahoo download failed)"))
    short = f"filter {v} ({FILTER_NAMES[v]})" + (f", {beta}" if v else "")
    return long, short


def spy_status(sf, today):
    """Print the SPY filter for 'now' from Yahoo daily data (any time, weekends too)."""
    close = spy_adjusted_closes()
    if close is None:
        print("Could not download SPY prices from Yahoo.")
        return 1
    last_day = close.index[-1]
    f = spy_filter(close.iloc[:-1], float(close.iloc[-1]), sf["spy_band"], sf["bounce_pct"], sf["bounce_days"],
                   sf["bounce_max_below"])
    long, _ = filter_texts(f, sf)
    print(f"SPY filter using the close of {last_day:%a %Y-%m-%d} as 'tonight's price' (SPY {close.iloc[-1]:.2f}, "
          f"SMA200 {f['sma']:.2f}):")
    print("  " + long)
    nxt = spy_filter(close, float(close.iloc[-1]), sf["spy_band"], sf["bounce_pct"], sf["bounce_days"],
                     sf["bounce_max_below"])                       # the next session: today's close becomes history
    low = nxt["low"]
    s199 = close.iloc[-199:].sum()
    above = s199 / 199                         # price p with p > (s199 + p) / 200, i.e. above its own SMA200
    k = 1 - sf["bounce_max_below"] / 100
    within = k * s199 / (200 - k)              # price p with p > k x (s199 + p) / 200
    print(f"Next session: switch starts {'ON' if nxt['switch_prev'] else 'OFF'}. "
          f"SPY needs to be above {above:.2f} for value 1"
          + (f", or (switch OFF) above {within:.2f} and at least "
             f"{low * (1 + sf['bounce_pct'] / 100):.2f} (+{sf['bounce_pct']:g}% above the {sf['bounce_days']}-day low "
             f"{low:.2f}) for a bounce night" if sf["bounce_pct"] > 0 and not nxt["switch_prev"] else "")
          + (f", or above {(1 - sf['spy_band'] / 100) * s199 / (200 - (1 - sf['spy_band'] / 100)):.2f} for value 2"
             if nxt["switch_prev"] and sf["spy_band"] > 0 else "")
          + ". Run the picker at 15:30-15:45 New York for the real check.")


# ----------------------------------------------------------------------------
# Picks
# ----------------------------------------------------------------------------
def make_picks_g2(hist, live, earnings, today, slots=SLOTS, max_rank=MAX_RANK, min_up=MIN_UP, rank_max_beta=3.0,
                  sf=None, spy_adj=None, bars=None, skip_gap=0.0, skip_hm=False):
    """The live picker's checks for the top `max_rank`, then: first `slots` names that pass every check,
    with 'green' replaced by 'at least min_up % above today's open'. sf = SPY filter settings (None = old rule);
    spy_adj = dividend-adjusted SPY closes before today for the filter (None = hist['SPY'], unadjusted);
    bars = recent_bars() for the candle rules (None = not used), skip_gap / skip_hm switch each rule on."""
    sf = sf or dict(spy_band=SPY_BAND, below_beta=BELOW_BETA, bounce_pct=BOUNCE_PCT, bounce_days=BOUNCE_DAYS,
                    bounce_max_below=BOUNCE_MAX_BELOW, intraday_beta=INTRADAY_BETA, young_sma_days=YOUNG_SMA_DAYS)
    market_ok, spy, tbl = lp.make_picks(hist, live, earnings, today, top=max_rank, max_beta=None,
                                        rank_max_beta=rank_max_beta, intraday_beta=sf.get("intraday_beta", False),
                                        young_min_days=sf.get("young_sma_days") or None)
    beta_cap = None
    if filter_on(sf):
        spy_hist = spy_adj if spy_adj is not None else hist["SPY"].dropna()
        spy_hist = spy_hist[spy_hist.index.date < today]
        f = spy_filter(spy_hist, spy["spy_last"], sf["spy_band"], sf["bounce_pct"], sf["bounce_days"],
                       sf["bounce_max_below"])
        f["adjusted"] = spy_adj is not None
        market_ok = f["value"] > 0
        spy["spy_sma"] = f["sma"]                       # the report shows the filter's own SMA200
        beta_cap = sf["below_beta"] if f["value"] in (2, 3) else None
        spy["filter"] = f
        spy["filter_text"], spy["filter_short"] = filter_texts(f, sf)
        tbl.attrs["spy_filter"] = f
    tbl["up_pct"] = 100 * (tbl["last"] / tbl["open"] - 1)
    tbl["strong"] = tbl["up_pct"] >= min_up
    if bars is not None:
        tbl = add_candle_checks(tbl, bars)

    def decide(why, n):
        if why:
            return "skip: " + ", ".join(why), n
        return ("BUY", n + 1) if n < slots else (f"pass, not needed ({slots} slots full)", n)
    decisions, base, n_buy, n_base = [], [], 0, 0
    for t, r in tbl.iterrows():
        why = []
        if not market_ok:
            why.append(f"SPY filter 0 (off)" if filter_on(sf) else "SPY below SMA200")
        if not r["above_sma"]:
            why.append("below own SMA200")
        if r["earnings"]:
            why.append(f"earnings {r['earnings']}")
        if not r["strong"]:
            why.append("red candle" if r["up_pct"] <= 0 else f"only {r['up_pct']:+.2f}% from open (< {min_up:g}%)")
        if market_ok and beta_cap is not None and not (r["beta"] <= beta_cap):
            why.append("beta unknown" if pd.isna(r["beta"]) else
                       f"beta {r['beta']:.2f} > {beta_cap:g} (SPY filter {spy['filter']['value']})")
        d0, n_base = decide(why, n_base)                    # without the candle rules (logged for comparison)
        base.append(d0)
        if bars is not None and skip_hm and r["hanging_man"] == 1:
            why.append(f"hanging man (lower wick {r['lower_wick_pct']:.0f}% of range, above {HM_DAYS}-day high)")
        if bars is not None and skip_gap > 0 and r["gap_x"] >= skip_gap - 1e-9:
            why.append(f"big gap up ({r['gap_x']:.1f}x normal range, limit {skip_gap:g}x)")
        d, n_buy = decide(why, n_buy)
        decisions.append(d)
    tbl["decision"] = decisions
    if bars is not None and (skip_hm or skip_gap > 0):
        tbl["decision_no_skips"] = base
    tbl.attrs["top"] = max_rank
    return market_ok, spy, tbl


def recent_bars(tickers, today):
    """{ticker: daily Open/High/Low/Close of the last ~3 months, today not included} (Yahoo, split-adjusted)."""
    import yfinance as yf
    raw = yf.download(list(tickers), period="3mo", interval="1d", auto_adjust=False, group_by="column",
                      threads=True, progress=False)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw[raw.index.date < today]
    out = {}
    for t in tickers:
        try:
            out[t] = pd.DataFrame({c: raw[c][t] if isinstance(raw[c], pd.DataFrame) else raw[c]
                                   for c in ("Open", "High", "Low", "Close")}).dropna()
        except KeyError:
            pass
    return out


def add_candle_checks(tbl, bars):
    """Columns for the two candle rules, for every row (decisions are made in make_picks_g2):
      lower_wick_pct, high20, hanging_man : lower wick >= HM_WICK % of today's range AND price above the highest
                                            high of the previous HM_DAYS trading days
      atr_pct : normal daily move = average true range % of the previous GAP_DAYS trading days
      gap_x : (today's open / previous close - 1) / that average true range
    Empty = could not be checked (missing data); such a stock is NOT skipped, the report says so."""
    hi = pd.to_numeric(tbl["high"], errors="coerce") if "high" in tbl else pd.Series(np.nan, index=tbl.index)
    lo = pd.to_numeric(tbl["low"], errors="coerce") if "low" in tbl else pd.Series(np.nan, index=tbl.index)
    rng = (hi - lo).where(hi > lo)
    tbl["lower_wick_pct"] = 100 * (tbl[["open", "last"]].min(axis=1) - lo) / rng
    high20, gap_x, atr_pct = [], [], []
    for t, r in tbl.iterrows():
        b = bars.get(t)
        high20.append(float(b["High"].iloc[-HM_DAYS:].max()) if b is not None and len(b) >= HM_DAYS else np.nan)
        if b is None or len(b) < GAP_DAYS + 1:
            gap_x.append(np.nan)
            atr_pct.append(np.nan)
            continue
        pc = b["Close"].shift(1)
        tr = pd.concat([b["High"] - b["Low"], (b["High"] - pc).abs(), (b["Low"] - pc).abs()], axis=1).max(axis=1)
        atr = (tr / pc).iloc[-GAP_DAYS:].mean()
        gap_x.append((r["open"] / b["Close"].iloc[-1] - 1) / atr if atr > 0 else np.nan)
        atr_pct.append(100 * atr if atr > 0 else np.nan)
    tbl["high20"], tbl["gap_x"], tbl["atr_pct"] = high20, gap_x, atr_pct
    known = tbl["lower_wick_pct"].notna() & tbl["high20"].notna()
    hit = (tbl["lower_wick_pct"] >= HM_WICK - 1e-9) & (tbl["last"] > tbl["high20"])
    tbl["hanging_man"] = np.where(known, hit.astype(float), np.nan)
    return tbl


def market_type(tbl, low_move):
    """Market type line (information and advice only; decisions are not touched). Returns the average or nan."""
    x = tbl.loc[tbl["rank"] <= TOP_MOVE, "atr_pct"].dropna()
    if len(x) < 3:                                           # too little data for a fair average
        tbl.attrs["market_note"] = "Market type: could not be worked out tonight (missing price data)"
        tbl.attrs["market_low"] = ""
        return np.nan
    avg = float(x.mean())
    each = ", ".join(f"{t} {v:.1f}%" for t, v in x.items())
    head = f"Market type: the top {TOP_MOVE} stocks normally move {avg:.1f}% a day on average ({each})"
    if avg < low_move:
        tbl.attrs["market_note"] = (
            f"{head} -> LOW (below {low_move:g}%). ADVICE: consider not trading tonight - wins have been small in markets "
            f"like this (about +0.08% per trade after fees, against +0.22% normally), so small extra costs can wipe them "
            f"out. The picks are unchanged; the decision is yours.")
        tbl.attrs["market_low"] = f"LOW market ({avg:.1f}% a day): consider not trading tonight"
    else:
        tbl.attrs["market_note"] = (f"{head} -> OK ({low_move:g}% or more; past trades averaged about +0.22% after fees). "
                                    "The higher it is, the bigger both the wins and the losses.")
        tbl.attrs["market_low"] = ""
    return avg


def health_from_trades(nights, calendar, today, stop, back):
    """Pure calculation behind the plan health line.
    nights  : Series, index = exit date (the open when the night's result is known), value = account return that night
    calendar: trading days (DatetimeIndex) up to today; today: date
    Returns dict(value, peak, below_pct, stopped, last_day): value starts at 1.0; stopped = decided at past month ends;
    last_day = today is (by weekday) the last trading day of the month."""
    nights = nights.sort_index()
    value = (1 + nights).cumprod()

    def at(d):                                               # value and peak known on day d
        v = value[value.index <= pd.Timestamp(d)]
        return (float(v.iloc[-1]), max(1.0, float(v.max()))) if len(v) else (1.0, 1.0)

    stopped = False
    days = pd.Series(calendar, index=calendar)
    ends = days.groupby([calendar.year, calendar.month]).max()
    for d in sorted(ends):
        if (d.year, d.month) >= (today.year, today.month) or d < nights.index[0]:
            continue
        v, p = at(d)
        below = 100 * (v / p - 1)
        if below <= -stop + 1e-9:
            stopped = True
        elif below >= -back - 1e-9:
            stopped = False
    v, p = at(today)
    return dict(value=v, peak=p, below_pct=100 * (1 - v / p), stopped=stopped,
                last_day=lp.next_trading_day(today).month != today.month)


def health_texts(h, stop, back, capital):
    """(level ok / warn / stop, report line, short line for the phone)."""
    b, v, p = h["below_pct"], h["value"], h["peak"]
    head = (f"Plan health: {b:.1f}% below its peak (per {capital:,.0f} at the start: now {capital * v:,.0f}, "
            f"highest {capital * p:,.0f}, stop level {capital * p * (1 - stop / 100):,.0f})")
    if h["stopped"]:
        if h["last_day"] and b <= back + 1e-9:
            return "ok", (f"{head} -> RECOVERED: back within {back:g}% on the last trading day of the month. "
                          f"You can trade the plan again, starting tonight."), "Plan recovered: trade again, starting tonight"
        return "stop", (f"{head} -> STOPPED: do not buy, hold the index fund. The picks above are paper trades only. Keep "
                        f"running the picker; the plan restarts when it is within {back:g}% of its peak "
                        f"(at or above {capital * p * (1 - back / 100):,.0f}) on the last trading day of a month."), "PLAN STOPPED - paper only, do not buy"
    if b >= stop - 1e-9:
        if h["last_day"]:
            return "stop", (f"{head} -> STOP: {stop:g}% or more below the peak on the last trading day of the month. Do not buy "
                            f"tonight; move to the index fund and keep running the picker."), "PLAN STOP - do not buy, move to the index fund"
        return "warn", (f"{head} -> WARNING: at or past the {stop:g}% limit. Decide on the last trading day of the month: if it "
                        f"is still {stop:g}% or more, stop and hold the index fund."), f"plan {b:.1f}% below its peak (limit {stop:g}%)"
    return "ok", f"{head} -> OK, keep trading (stop at {stop:g}%, checked on the last trading day of the month)", ""


def plan_health(log_path, today, cost_bps, stop, back, capital, slots=SLOTS):
    """Plan health from the log's BUY picks. Returns (level, long line, short line, below_pct, stopped)."""
    none = ("ok", f"Plan health: no finished trades yet - the count starts with the first one (stop at {stop:g}% below the peak)",
            "", np.nan, 0)
    if not os.path.exists(log_path):
        return none
    log = pd.read_csv(log_path)
    log = log[log["run_ts_ny"] == log.groupby("date")["run_ts_ny"].transform("max")]           # last run per day
    buys = log[log["decision"] == "BUY"]
    if buys.empty:
        return none
    import yfinance as yf
    names = sorted(set(buys["ticker"]) | {"SPY"})
    px = yf.download(names, start=pd.Timestamp(buys["date"].min()) - pd.Timedelta(days=5), interval="1d",
                     auto_adjust=True, group_by="column", threads=True, progress=False)        # adjusted: dividends count
    px.index = pd.to_datetime(px.index).tz_localize(None)
    cal = px["Close"]["SPY"].dropna().index
    cal = cal[cal.date <= today]
    got, missing = {}, 0
    for _, r in buys.iterrows():
        d, t = pd.Timestamp(r["date"]), r["ticker"]
        after = cal[cal > d]
        if len(after) == 0:
            continue                                                                            # not sold yet
        c, o = (px["Close"][t].get(d, np.nan), px["Open"][t].get(after[0], np.nan)) if t in px["Close"] else (np.nan, np.nan)
        if not (c > 0 and o > 0):
            missing += 1
            continue
        got[after[0]] = got.get(after[0], 0.0) + (o / c - 1 - cost_bps / 1e4) / slots
    if not got:
        return none if not missing else ("ok", "Plan health: could not be worked out tonight (missing prices)", "", np.nan, 0)
    h = health_from_trades(pd.Series(got), cal, today, stop, back)
    level, long, short = health_texts(h, stop, back, capital)
    if missing:
        long += f" ({missing} trade(s) left out: no prices)"
    return level, long, short, h["below_pct"], int(h["stopped"])


def candle_notes(tbl, skip_gap=0.0, skip_hm=False):
    """Report / phone lines: what the candle rules skipped, warnings only (rule off), and missing data."""
    notes, short = [], []
    if "decision_no_skips" in tbl:
        for t, r in tbl[(tbl["decision_no_skips"] == "BUY") & (tbl["decision"] != "BUY")].iterrows():
            why = r["decision"].replace("skip: ", "")
            notes.append(f"{t} would have been a BUY without the candle rules - skipped: {why}")
            short.append(f"{t} ({why})")
    passed = tbl[~tbl["decision"].str.startswith("skip")]
    if not skip_hm:
        for t, r in passed[passed["hanging_man"] == 1].iterrows():
            notes.append(f"{t} hanging man ({'BUY' if r['decision'] == 'BUY' else 'not bought'}): lower wick "
                         f"{r['lower_wick_pct']:.0f}% of today's range, price {r['last']:.2f} above the {HM_DAYS}-day high "
                         f"{r['high20']:.2f}. For information only, the pick is unchanged.")
    unknown = passed.index[passed["hanging_man"].isna() | (passed["gap_x"].isna() if skip_gap > 0 else False)]
    if len(unknown):
        notes.append(f"candle rules could NOT be checked for {', '.join(unknown)} (missing data) - not skipped, "
                     "check the chart yourself")
        short.append(f"candle check missing: {', '.join(unknown)}")
    tbl.attrs["warnings"] = notes
    tbl.attrs["warn_short"] = "Candle rules: " + "; ".join(short) if short else ""
    return tbl


def refill_note(tbl, slots):
    """Which buys came from the refill ranks."""
    buys = tbl[tbl["decision"] == "BUY"]
    refill = [t for t, r in buys.iterrows() if r["rank"] > slots]
    return f"Refill from ranks {slots + 1}-{int(tbl['rank'].max())}: {', '.join(refill)}" if refill else ""


def rules_html(slots, max_rank, min_up, sf=None, skip_gap=0.0, skip_hm=False):
    if sf and filter_on(sf):
        mkt = (f"SPY filter: switch ON above SMA200, OFF at {sf['spy_band']:g}%+ below, unchanged in between; "
               f"value 1 = ON and above (beta &le; 3), 2 = ON and up to {sf['spy_band']:g}% below "
               f"(beta &le; {sf['below_beta']:g})"
               + (f", 3 = OFF but SPY within {sf['bounce_max_below']:g}% below SMA200 and at least "
                  f"{sf['bounce_pct']:g}% above its {sf['bounce_days']}-day low (beta &le; {sf['below_beta']:g})"
                  if sf["bounce_pct"] > 0 else "")
               + ", 0 = no trades. ")
        chk = "stock &gt; SMA200"
    else:
        mkt, chk = "", "SPY &gt; SMA200, stock &gt; SMA200"
    return (f"Rules (G2 + refill): {mkt}Leave out stocks with beta &gt; 3, rank the S&amp;P 500 by dollar volume, "
            f"go down ranks 1-{max_rank} and buy the first {slots} that pass: {chk}, "
            f"no earnings today or next trading day, price at least {min_up:g}% above today's open"
            + (", within tonight's beta limit" if sf and filter_on(sf) else "")
            + (f", not a hanging man (lower wick {HM_WICK:g}%+ of the range at a new {HM_DAYS}-day high)" if skip_hm else "")
            + (f", opening gap under {skip_gap:g}x the normal daily range" if skip_gap > 0 else "") + ". "
            f"Ranks {slots + 1}-{max_rank} only fill slots left empty by ranks 1-{slots}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=None,
                    help=f"trading capital for share counts (default: OVERNIGHT_CAPITAL in .env, else {lp.DEFAULT_CAPITAL:,})")
    ap.add_argument("--max-rank", type=int, default=MAX_RANK, choices=range(3, 11), metavar="N",
                    help=f"deepest rank used to refill (default {MAX_RANK})")
    ap.add_argument("--min-up", type=float, default=MIN_UP,
                    help=f"minimum %% above today's open (default {MIN_UP:g})")
    ap.add_argument("--spy-band", type=float, default=SPY_BAND,
                    help="SPY filter: %% below SMA200 the switch tolerates once ON (default 0 = old rule; plan: 1)")
    ap.add_argument("--below-beta", type=float, default=BELOW_BETA,
                    help=f"beta limit on SPY-filter value 2/3 nights (default {BELOW_BETA:g})")
    ap.add_argument("--bounce-pct", type=float, default=BOUNCE_PCT,
                    help="bounce rule: SPY at least this %% above its N-day low (default 0 = off; plan: 2)")
    ap.add_argument("--bounce-days", type=int, default=BOUNCE_DAYS, help=f"bounce rule: N (default {BOUNCE_DAYS})")
    ap.add_argument("--bounce-max-below", type=float, default=BOUNCE_MAX_BELOW,
                    help=f"bounce rule: SPY at most this %% below SMA200 (default {BOUNCE_MAX_BELOW:g})")
    ap.add_argument("--intraday-beta", action="store_true",
                    help="estimate beta from 15-minute returns for stocks with under 60 days of history (plan: on)")
    ap.add_argument("--young-sma-days", type=int, default=YOUNG_SMA_DAYS,
                    help="stocks with this many..199 days of history: compare with the average of all closes so far "
                         "instead of failing the 200-day check (default 0 = off; plan: 60)")
    ap.add_argument("--universe", choices=list(UNIVERSES), default="sp500",
                    help="stocks to rank: sp500 (default) or sp500+ndx (S&P 500 plus Nasdaq-100 members)")
    ap.add_argument("--warn-hanging-man", action="store_true",
                    help="show and log a hanging-man warning (never changes the picks; plan: on)")
    ap.add_argument("--skip-hanging-man", action="store_true",
                    help="skip hanging-man stocks; the next rank fills the slot (plan: on)")
    ap.add_argument("--skip-gap", type=float, default=0.0,
                    help=f"skip stocks that opened this many normal daily ranges above yesterday's close "
                         f"(default 0 = off; plan: {SKIP_GAP_PLAN:g})")
    ap.add_argument("--low-move", type=float, default=0.0,
                    help="show the market type line and advise not to trade when the top 5's normal daily move averages "
                         "below this %% (default 0 = no line; plan: 2.5). Never changes the picks")
    ap.add_argument("--health-stop", type=float, default=0.0,
                    help="plan health line: stop when the plan is this %% below its peak at a month end (default 0 = no line; plan: 8)")
    ap.add_argument("--health-back", type=float, default=4.0, help="... and trade again when it is back within this %% (default 4)")
    ap.add_argument("--spy-status", action="store_true", help="only print the SPY filter state (works any time)")
    ap.add_argument("--rank-max-beta", type=float, default=3.0)
    ap.add_argument("--stop-pct", type=float, default=8.0, help="safety stop below the fill, %% (0 = off)")
    ap.add_argument("--source", choices=["auto", "alpaca", "yahoo"], default="auto")
    ap.add_argument("--notify", action="store_true", help="push the picks to your phone via ntfy")
    ap.add_argument("--report-name", default=None,
                    help="start of the HTML report file name (default: overnight_g2refill_picks + the settings tag)")
    ap.add_argument("--report-title", default=None,
                    help="short name for the HTML report's title and the phone alert (default: the long name with all rules)")
    ap.add_argument("--log-name", default=None,
                    help="log file name without .csv (default: live_picks_g2refill + the settings tag)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--review", action="store_true", help="paper-trading results of logged picks")
    ap.add_argument("--cost-bps", type=float, default=2.0, help="round-trip cost used by --review")
    lp.load_env()
    a = ap.parse_args()
    if a.capital is None:
        a.capital = float(os.environ.get("OVERNIGHT_CAPITAL", 0) or lp.DEFAULT_CAPITAL)
    sf = spy_settings(a)
    skips_plan = a.skip_hanging_man and a.skip_gap == SKIP_GAP_PLAN
    skip_tag = "_skips" if skips_plan else (("_hm" if a.skip_hanging_man else "")
                                            + (f"_gap{a.skip_gap:g}" if a.skip_gap > 0 else ""))
    tag = variant_tag(a.max_rank, a.min_up, sf) + skip_tag + ("_ndx" if a.universe == "sp500+ndx" else "")
    log_path = LOG_PATH.replace(".csv", f"{tag}.csv")
    if a.log_name:                                    # the agreed SPY plan gets the short name, other settings keep a tag
        old_path, log_path = log_path, os.path.join(HERE, a.log_name + ("" if tag == SPY_PLAN_TAG else tag) + ".csv")
        if tag == SPY_PLAN_TAG and os.path.exists(old_path) and not os.path.exists(log_path):
            os.rename(old_path, log_path)             # log from before 31 Dec 2026: keep its history
            print(f"Log renamed: {os.path.basename(old_path)} -> {os.path.basename(log_path)}")
    if a.spy_status:
        return spy_status(sf, dt.datetime.now(lp.NY).date())
    if a.review:
        print(f"Paper-trading review: ranks 1-{a.max_rank}, +{a.min_up:g}% from the open"
              + (" + SPY filter" if filter_on(sf) else "") + (" + Nasdaq-100" if a.universe == "sp500+ndx" else "")
              + f" ({os.path.basename(log_path)})")
        note = (BACKTEST_NOTE if not tag else SPYFILTER_NOTE if tag == "_spyfilter" else NDX_NOTE if tag == "_spyfilter_ndx"
                else SKIPS_NOTE if tag in ("_spyfilter_skips", "_spyfilter_skips_ndx")
                else NOTES.get((a.max_rank, a.min_up), "not in the full test"))
        out = lp.review(a.cost_bps, log_path=log_path, backtest_note=note)
        if a.health_stop > 0:
            print("\n" + plan_health(log_path, dt.datetime.now(lp.NY).date(), a.cost_bps, a.health_stop, a.health_back,
                                     a.capital)[1])
        return out
    tested = tag in ("", "_spyfilter", "_spyfilter_ndx", "_spyfilter_skips", "_spyfilter_skips_ndx")

    now_ny = dt.datetime.now(lp.NY)
    today = now_ny.date()
    if now_ny.weekday() >= 5:
        print("Weekend - the market is closed." + (" (--spy-status shows the SPY filter state)" if filter_on(sf) else ""))
        return
    t = now_ny.time()
    if t < dt.time(9, 30) or t > dt.time(16, 0):
        print(f"Note: it is {now_ny:%H:%M} in New York - the market is closed; numbers may be stale.")
    elif t < dt.time(15, 0):
        print(f"Note: it is only {now_ny:%H:%M} in New York. Run again around 15:30-15:45 for the real picks.")
    elif t > dt.time(15, 50):
        print("Note: it is after 15:50 New York - the MOC order deadline has passed.")

    tickers = lp.sp500_tickers()
    if a.universe == "sp500+ndx":
        ndx = nasdaq100_tickers()
        print(f"Universe: S&P 500 ({len(tickers)}) + Nasdaq-100 ({len(ndx)}, of which "
              f"{len(set(ndx) - set(tickers))} not in the S&P 500)")
        tickers = sorted(set(tickers) | set(ndx))
    hist = lp.daily_history(sorted(set(tickers) | {"SPY"}), today)
    symbols = [s for s in sorted(set(tickers) | {"SPY"}) if s in hist.columns]
    live = None
    if a.source in ("auto", "alpaca"):
        print("Fetching live data from Alpaca ...")
        live = lp.live_alpaca(symbols, today)
    if (live is None or "SPY" not in live.index) and a.source in ("auto", "yahoo"):
        print("Fetching live data from Yahoo ...")
        live = lp.live_yahoo(symbols, today)
    if live is None or "SPY" not in live.index:
        print("No live data for today - is the market open?")
        return 1

    nxt = lp.next_trading_day(today)
    earnings = lp.earnings_finnhub(today, nxt)
    earn_src = "Finnhub" if earnings is not None else "Yahoo only (no FINNHUB_API_KEY)"
    earnings = earnings or {}
    spy_adj = spy_adjusted_closes(today) if filter_on(sf) else None
    args = (hist, live, earnings, today, SLOTS, a.max_rank, a.min_up, a.rank_max_beta, sf, spy_adj)
    market_ok, spy, tbl = make_picks_g2(*args)
    yahoo_earn = lp.earnings_yahoo(list(tbl.index), today, nxt)          # second opinion for the top N
    if yahoo_earn:
        for t2, v in yahoo_earn.items():
            earnings.setdefault(t2, v)
        market_ok, spy, tbl = make_picks_g2(*args)
    earn_src += f" + Yahoo (top {a.max_rank})"
    candles = a.skip_hanging_man or a.skip_gap > 0 or a.warn_hanging_man or a.low_move > 0
    if candles:
        try:
            bars = recent_bars(list(tbl.index), today)
        except Exception as e:                                       # missing data must never stop the picks
            print(f"  Daily bars for the candle rules failed ({type(e).__name__}: {e})")
            bars = {}
        market_ok, spy, tbl = make_picks_g2(*args, bars=bars, skip_gap=a.skip_gap, skip_hm=a.skip_hanging_man)

    tbl = lp.add_shares(tbl, a.capital, SLOTS, a.stop_pct)
    if candles:
        tbl = candle_notes(tbl, a.skip_gap, a.skip_hanging_man)
    top_move = market_type(tbl, a.low_move) if a.low_move > 0 else None
    health = None
    if a.health_stop > 0:
        try:
            health = plan_health(log_path, today, a.cost_bps, a.health_stop, a.health_back, a.capital)
        except Exception as e:                                       # must never stop the picks
            health = ("ok", f"Plan health: could not be worked out tonight ({type(e).__name__}: {e})", "", np.nan, 0)
        tbl.attrs["health_level"], tbl.attrs["health_note"], tbl.attrs["health_short"] = health[:3]
    source = live.attrs.get("source", "")
    base = (f"{LABEL} + SPY filter" if filter_on(sf) else LABEL) + (" + candle rules" if a.skip_hanging_man or a.skip_gap > 0 else "") + (
        " + Nasdaq-100" if a.universe == "sp500+ndx" else "")
    label = base if tested else f"{base} (ranks 1-{a.max_rank}, +{a.min_up:g}% from open)"
    if filter_on(sf):
        label += f" [filter {spy['filter']['value']}]"
    text = lp.format_report(tbl, market_ok, spy, now_ny, source, earn_src, a.capital, SLOTS, label=label)
    extra = [x for x in (refill_note(tbl, SLOTS),
                         f"Up from open: " + ", ".join(f"{t} {r['up_pct']:+.2f}%" for t, r in tbl.iterrows()))
             if x]
    text += "\n" + "\n".join(extra)
    print("\n" + text)
    if not a.no_log:
        log_extra = None
        if filter_on(sf):
            f = spy["filter"]
            log_extra = dict(spy_filter=f["value"], spy_switch=int(f["switch_now"]), spy_vs_sma200_pct=100 * f["dist"],
                             spy_vs_low_pct=100 * f["bounce"],
                             beta_limit=sf["below_beta"] if f["value"] in (2, 3) else a.rank_max_beta)
        if candles:
            log_extra = {**(log_extra or {}), **{c: tbl[c].tolist() for c in (
                "lower_wick_pct", "high20", "hanging_man", "gap_x", "atr_pct", "decision_no_skips") if c in tbl}}
        if top_move is not None:
            log_extra = {**(log_extra or {}), "top5_move_pct": top_move}
        if health is not None:
            log_extra = {**(log_extra or {}), "plan_below_peak_pct": health[3], "plan_stopped": int(health[0] == "stop")}
        lp.log_run(tbl, now_ny, source, market_ok, log_path=log_path, extra=log_extra)
        print(f"\nLogged to {log_path}")
    html_ok = False
    if not a.no_html:
        try:
            lp.build_html(tbl, market_ok, spy, now_ny, source, earn_src, a.capital, SLOTS, notify_phone=a.notify,
                          label=a.report_title or label, file_prefix=a.report_name or FILE_PREFIX + tag,
                          title=lp.short_title(a.report_title, now_ny) if a.report_title else None,
                          rules_html=rules_html(SLOTS, a.max_rank, a.min_up, sf, a.skip_gap, a.skip_hanging_man))
            html_ok = True
        except Exception as e:
            print(f"HTML report failed ({type(e).__name__}: {e}) - the picks above are still valid")
    if a.notify and not html_ok:
        buys = tbl[tbl["decision"] == "BUY"]
        name = "G2+refill+SPY" if filter_on(sf) else "G2+refill"
        name = "LOW market - " + name if tbl.attrs.get("market_low") else name
        name = tbl.attrs["health_short"] + " - " + name if tbl.attrs.get("health_short") else name
        lp.notify(text, f"{name}: BUY {', '.join(buys.index)}" if len(buys) else f"{name}: no buys tonight")


if __name__ == "__main__":
    sys.exit(main())
