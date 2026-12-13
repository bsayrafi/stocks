#!/usr/bin/env python3
"""
live_picker_g2refill.py - evening picks for the overnight G2 + refill plan (ranks 4-5, up 0.3%+ from the open)
Run it about 15:30-15:45 New York time (22:30-22:45 Palestine time in winter), from the repo root:
    python run_overnight_5stocks_percentAbove.py

Rules (candidate plan: candidate_plans/run_overnight_tweak_g2_combos.py, full test in
candidate_plans/run_overnight_g2_refill_full_test.py)
  0. Market: SPY above its 200-day SMA (using today's price). Otherwise no trades tonight.
  1. Leave out stocks whose 1-year beta vs SPY is above 3. Rank the rest of the S&P 500 by today's
     dollar volume (shares traded so far x last price).
  2. Go down ranks 1, 2, 3, 4, 5 and BUY the first 3 that pass every check:
       above its own 200-day SMA | no earnings today or on the next trading day |
       price at least 0.3% above today's open (stronger than just green; full-test sweep: anything from
       0% to 0.4% gave about the same result, 0.3% chosen for the smallest drawdowns)
     Ranks 4 and 5 are used only to fill slots left empty by ranks 1-3. Ranks 6+ are never used.
  3. Buy at the close: MOC order, before 15:50 New York. Each = capital / 3; empty slots stay in cash.
  4. Sell everything at the next open: MKT order, time-in-force OPG, before 9:28 New York.
  5. Safety stop: right after each buy fills, a sell STOP at the fill price x 0.92 (8% below), with
     "trigger outside regular trading hours" on, in the same OCA group as the OPG sell.

Same data, earnings checks, HTML report and phone alert as the current plan (live_picker.py); only the
picking rule differs. Logged separately to overnight_3ll/live_picks_g2refill.csv, and the HTML report
is reports/overnight_g2refill_picks_<date>_<time>.html, so both plans can be paper-traded side by side.

Usage (from the repo root)
  python run_overnight_5stocks_percentAbove.py                          # tonight's picks
  python run_overnight_5stocks_percentAbove.py --capital 25000 --notify # ... with share counts, pushed to your phone
  python run_overnight_5stocks_percentAbove.py --review                 # paper-trading results so far
  python run_overnight_5stocks_percentAbove.py --min-up 0.25            # the 0.25% version (own log and report)
  python run_overnight_5stocks_percentAbove.py --min-up 0.25 --review   # ... its paper-trading results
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
SLOTS = 3
MAX_RANK = 5
MIN_UP = 0.3          # % above today's open
BACKTEST_NOTE = "~23 bps before costs (0.3% + refill, full test 2016-2026)"
NOTES = {(5, 0.25): "~22 bps before costs (0.25% + refill, full test 2016-2026)",
         (5, 0.5): "~23 bps before costs (0.5% + refill, full test 2016-2026)"}


def variant_tag(max_rank, min_up):
    """'' for the tested settings, else e.g. '_r5_up0.25' - keeps logs and reports of each setting apart."""
    return "" if (max_rank, min_up) == (MAX_RANK, MIN_UP) else f"_r{max_rank}_up{min_up:g}"


def make_picks_g2(hist, live, earnings, today, slots=SLOTS, max_rank=MAX_RANK, min_up=MIN_UP, rank_max_beta=3.0):
    """The live picker's checks for the top `max_rank`, then: first `slots` names that pass every check,
    with 'green' replaced by 'at least min_up % above today's open'."""
    market_ok, spy, tbl = lp.make_picks(hist, live, earnings, today, top=max_rank, max_beta=None,
                                        rank_max_beta=rank_max_beta)
    tbl["up_pct"] = 100 * (tbl["last"] / tbl["open"] - 1)
    tbl["strong"] = tbl["up_pct"] >= min_up
    decisions, n_buy = [], 0
    for t, r in tbl.iterrows():
        why = []
        if not market_ok:
            why.append("SPY below SMA200")
        if not r["above_sma"]:
            why.append("below own SMA200")
        if r["earnings"]:
            why.append(f"earnings {r['earnings']}")
        if not r["strong"]:
            why.append("red candle" if r["up_pct"] <= 0 else f"only {r['up_pct']:+.2f}% from open (< {min_up:g}%)")
        if why:
            decisions.append("skip: " + ", ".join(why))
        elif n_buy < slots:
            n_buy += 1
            decisions.append("BUY")
        else:
            decisions.append(f"pass, not needed ({slots} slots full)")
    tbl["decision"] = decisions
    tbl.attrs["top"] = max_rank
    return market_ok, spy, tbl


def refill_note(tbl, slots):
    """Which buys came from the refill ranks."""
    buys = tbl[tbl["decision"] == "BUY"]
    refill = [t for t, r in buys.iterrows() if r["rank"] > slots]
    return f"Refill from ranks {slots + 1}-{int(tbl['rank'].max())}: {', '.join(refill)}" if refill else ""


def rules_html(slots, max_rank, min_up):
    return (f"Rules (G2 + refill): leave out stocks with beta &gt; 3, rank the S&amp;P 500 by dollar volume, "
            f"go down ranks 1-{max_rank} and buy the first {slots} that pass: SPY &gt; SMA200, stock &gt; SMA200, "
            f"no earnings today or next trading day, price at least {min_up:g}% above today's open. "
            f"Ranks {slots + 1}-{max_rank} only fill slots left empty by ranks 1-{slots}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=None,
                    help=f"trading capital for share counts (default: OVERNIGHT_CAPITAL in .env, else {lp.DEFAULT_CAPITAL:,})")
    ap.add_argument("--max-rank", type=int, default=MAX_RANK, choices=range(3, 11), metavar="N",
                    help=f"deepest rank used to refill (default {MAX_RANK})")
    ap.add_argument("--min-up", type=float, default=MIN_UP,
                    help=f"minimum %% above today's open (default {MIN_UP:g})")
    ap.add_argument("--rank-max-beta", type=float, default=3.0)
    ap.add_argument("--stop-pct", type=float, default=8.0, help="safety stop below the fill, %% (0 = off)")
    ap.add_argument("--source", choices=["auto", "alpaca", "yahoo"], default="auto")
    ap.add_argument("--notify", action="store_true", help="push the picks to your phone via ntfy")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--review", action="store_true", help="paper-trading results of logged picks")
    ap.add_argument("--cost-bps", type=float, default=2.0, help="round-trip cost used by --review")
    lp.load_env()
    a = ap.parse_args()
    if a.capital is None:
        a.capital = float(os.environ.get("OVERNIGHT_CAPITAL", 0) or lp.DEFAULT_CAPITAL)
    tag = variant_tag(a.max_rank, a.min_up)
    log_path = LOG_PATH.replace(".csv", f"{tag}.csv")
    if a.review:
        print(f"Paper-trading review: ranks 1-{a.max_rank}, +{a.min_up:g}% from the open ({os.path.basename(log_path)})")
        note = BACKTEST_NOTE if not tag else NOTES.get((a.max_rank, a.min_up), "not in the full test")
        return lp.review(a.cost_bps, log_path=log_path, backtest_note=note)
    tested = not tag

    now_ny = dt.datetime.now(lp.NY)
    today = now_ny.date()
    if now_ny.weekday() >= 5:
        print("Weekend - the market is closed.")
        return
    t = now_ny.time()
    if t < dt.time(9, 30) or t > dt.time(16, 0):
        print(f"Note: it is {now_ny:%H:%M} in New York - the market is closed; numbers may be stale.")
    elif t < dt.time(15, 0):
        print(f"Note: it is only {now_ny:%H:%M} in New York. Run again around 15:30-15:45 for the real picks.")
    elif t > dt.time(15, 50):
        print("Note: it is after 15:50 New York - the MOC order deadline has passed.")

    tickers = lp.sp500_tickers()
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
    args = (hist, live, earnings, today, SLOTS, a.max_rank, a.min_up, a.rank_max_beta)
    market_ok, spy, tbl = make_picks_g2(*args)
    yahoo_earn = lp.earnings_yahoo(list(tbl.index), today, nxt)          # second opinion for the top N
    if yahoo_earn:
        for t2, v in yahoo_earn.items():
            earnings.setdefault(t2, v)
        market_ok, spy, tbl = make_picks_g2(*args)
    earn_src += f" + Yahoo (top {a.max_rank})"

    tbl = lp.add_shares(tbl, a.capital, SLOTS, a.stop_pct)
    source = live.attrs.get("source", "")
    label = LABEL if tested else f"{LABEL} (ranks 1-{a.max_rank}, +{a.min_up:g}% from open)"
    text = lp.format_report(tbl, market_ok, spy, now_ny, source, earn_src, a.capital, SLOTS, label=label)
    extra = [x for x in (refill_note(tbl, SLOTS),
                         f"Up from open: " + ", ".join(f"{t} {r['up_pct']:+.2f}%" for t, r in tbl.iterrows()))
             if x]
    text += "\n" + "\n".join(extra)
    print("\n" + text)
    if not a.no_log:
        lp.log_run(tbl, now_ny, source, market_ok, log_path=log_path)
        print(f"\nLogged to {log_path}")
    html_ok = False
    if not a.no_html:
        try:
            lp.build_html(tbl, market_ok, spy, now_ny, source, earn_src, a.capital, SLOTS, notify_phone=a.notify,
                          label=label, file_prefix=FILE_PREFIX + tag, rules_html=rules_html(SLOTS, a.max_rank, a.min_up))
            html_ok = True
        except Exception as e:
            print(f"HTML report failed ({type(e).__name__}: {e}) - the picks above are still valid")
    if a.notify and not html_ok:
        buys = tbl[tbl["decision"] == "BUY"]
        lp.notify(text, f"G2+refill: BUY {', '.join(buys.index)}" if len(buys) else "G2+refill: no buys tonight")


if __name__ == "__main__":
    sys.exit(main())
