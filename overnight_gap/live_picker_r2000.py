#!/usr/bin/env python3
"""
live_picker_r2000.py - evening picks for the overnight RUSSELL 2000 side plan (paper trading).
Run it at about 15:30-15:45 New York time from the repo root:  python run_overnight_russell2000.py

Rules (version E of candidate_plans/run_overnight_russell2000_test.py + the "needs money" rule)
  0. Market: the 4-value SPY filter of the S&P plan (live_picker_g2refill.py): 0 = no trades, 1 = trade,
     2 / 3 = trade with beta <= 2.
  1. Russell 2000 members (IWM holdings) with 1-year beta <= 3, ranked by today's dollar volume.
  2. Go down ranks 1-5, buy the first 3 that are above their own 200-day average, have no earnings today or on the
     next trading day, are at least 0.3% above today's open, and NEED MONEY (needs_money.py): a share offering in the
     last 365 days, or operating cash flow below zero over the last 12 reported months. A stock that fails is replaced
     by the next rank. If SEC.gov cannot be reached the stock is kept and marked NOT CHECKED. --needs-money 0 = rule off.
     Stocks under $3 are skipped: IBKR charges per share, so fees would eat the usual profit. --min-price 0 = rule off.
     Stocks with a LONG LOWER WICK are skipped (30 Dec 2026): (lower of open and price - today's low) is at least 40% of
     today's range so far. --max-wick 0 = rule off. Column decision_no_skips = the decision without this one rule.
     Stocks with more than 30% of their shares SOLD SHORT are skipped (short_interest.py; FINRA + SEC). If that cannot be
     looked up the stock is kept and marked NOT CHECKED. --max-short 0 = rule off.
     At most 2 stocks of the SAME THEME a night: a stock whose daily moves of the last 60 trading days correlate 0.5 or
     more with two stocks already picked is replaced by the next rank. --max-theme 0 = rule off.
     What the plan would have bought without these five rules is logged too (columns decision_base, size_base).
  3. Size: 1/3 of this plan's capital each. HALF SIZE if the stock is "stretched": up more than 30% since yesterday's
     close, or in the top 20% of today's range.
  4. Buy MOC before 15:50 New York, sell OPG at the next open, 20% safety stop (outside regular hours, OCA).

The report starts with a news check of tonight's buys (pick_news.py): calendar of the next days,
headlines, SEC filings and a CHECK FIRST box. It is
information only and never changes the picks.

The S&P 500 pickers are not touched: this file only borrows their functions. It has its own log
(overnight_gap/live_picks_r2000.csv), its own price cache and its own reports
(reports/overnight_r2000_picks_<date>_<time>.html).

Member list: the iShares Russell 2000 ETF holdings file, else github.com/jamesdlow/index-constituents (the same file,
republished), else the last saved list. Cached for a week.
"""
import argparse
import datetime as dt
import io
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import live_picker as lp  # noqa: E402
import live_picker_g2refill as g2  # noqa: E402
import needs_money as nm  # noqa: E402
import pick_calendar  # noqa: E402
import pick_news  # noqa: E402
import short_interest  # noqa: E402

LABEL = "Overnight Russell 2000 picks"
FILE_PREFIX = "overnight_r2000_picks"
LOG_PATH = os.path.join(HERE, "live_picks_r2000.csv")
MEMBERS = os.path.join(HERE, "russell2000_table.csv")
IWM_URL = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/latest-holdings.csv"
GITHUB_URL = "https://raw.githubusercontent.com/jamesdlow/index-constituents/main/docs/constituents-russell2000.csv"
SLOTS, MAX_RANK, MIN_UP, MAX_BETA = 3, 5, 0.3, 3.0
THEME_CORR, THEME_DAYS = 0.5, 60   # same theme = daily moves of the last 60 trading days correlate at least 0.5
HALF_UP, HALF_RANGE = 30.0, 0.80
PRESELECT = 80                   # history is only needed for the most-traded members
# the S&P plan's SPY filter; no estimates for very young stocks (the Russell backtest had none)
SF = dict(spy_band=1.0, below_beta=2.0, bounce_pct=2.0, bounce_days=10, bounce_max_below=1.5,
          intraday_beta=False, young_sma_days=0)
NOTE = "~69 bps before costs per equal-sized trade (backtest 2017-2026 with all rules, chosen after ~230 tests: expect less)"


# ---------------------------------------------------------------------------- members
def parse_ishares(text):
    lines = text.lstrip("\ufeff").splitlines()
    k = next(i for i, x in enumerate(lines) if x.replace('"', "").startswith("Ticker,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[k:])), dtype=str, on_bad_lines="skip")
    return df.loc[df["Asset Class"] == "Equity", "Ticker"]


def clean(symbols):
    s = {str(x).strip().replace(" ", "-").replace(".", "-") for x in symbols}
    return sorted(x for x in s if re.fullmatch(r"[A-Z]{1,5}(-[A-Z])?", x))


def members(max_age_days=7):
    fresh = os.path.exists(MEMBERS) and time.time() - os.path.getmtime(MEMBERS) < max_age_days * 86400
    if not fresh:
        for name, url, parse in (("iShares", IWM_URL, parse_ishares),
                                 ("GitHub", GITHUB_URL, lambda t: pd.read_csv(io.StringIO(t), dtype=str,
                                                                              keep_default_na=False)["Symbol"])):
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
                r.raise_for_status()
                syms = clean(parse(r.content.decode("utf-8-sig")))
                if not 1500 <= len(syms) <= 2300:
                    raise ValueError(f"{len(syms)} symbols - not a Russell 2000 list")
                pd.DataFrame({"symbol": syms}).to_csv(MEMBERS, index=False)
                print(f"Russell 2000 list: {len(syms)} members from {name}")
                break
            except Exception as e:
                print(f"  Russell 2000 list from {name} failed ({type(e).__name__}: {str(e)[:100]})")
    if not os.path.exists(MEMBERS):
        raise SystemExit("No Russell 2000 list (no internet and no saved list)")
    age = (time.time() - os.path.getmtime(MEMBERS)) / 86400
    if age > 30:
        print(f"WARNING: the Russell 2000 list is {age:.0f} days old")
    return pd.read_csv(MEMBERS, dtype=str, keep_default_na=False)["symbol"].tolist()


# ---------------------------------------------------------------------------- live data (adds today's high and low)
def snapshots(symbols, feed, headers, chunk=200):
    """Like lp.alpaca_snapshots, but one symbol Alpaca does not know cannot spoil the whole request."""
    out = {}
    for i in range(0, len(symbols), chunk):
        syms = [s.replace("-", ".") for s in symbols[i:i + chunk]]
        for _ in range(12):
            r = requests.get(f"{lp.ALPACA_DATA}/stocks/snapshots", headers=headers,
                             params={"symbols": ",".join(syms), "feed": feed}, timeout=30)
            if r.status_code == 429:
                time.sleep(3)
                continue
            bad = [s for s in syms if re.search(rf"(?<![\w.]){re.escape(s)}(?![\w.])", r.text)] if r.status_code == 400 else []
            if bad and len(bad) < len(syms):
                syms = [s for s in syms if s not in bad]
                continue
            break
        if r.status_code in (400, 401, 402, 403, 422):
            raise PermissionError(f"HTTP {r.status_code}: {r.text[:160]}")
        r.raise_for_status()
        js = r.json()
        for s, snap in js.get("snapshots", js).items():
            if snap:
                out[s.replace(".", "-")] = snap
    return out


def snap_rows(vol_snap, price_snap, symbols, today):
    """Today's bar from the volume feed; the price is the newest trade of the two feeds."""
    rows = {}
    for t in symbols:
        v, p = vol_snap.get(t) or {}, price_snap.get(t) or {}
        db = v.get("dailyBar") or {}
        if not db or pd.Timestamp(db["t"]).tz_convert(lp.NY).date() != today:
            continue
        trades = [x for x in (v.get("latestTrade"), p.get("latestTrade")) if x and x.get("p") and x.get("t")]
        last = float(max(trades, key=lambda x: pd.Timestamp(x["t"]))["p"]) if trades else float(db["c"])
        rows[t] = dict(open=float(db["o"]), last=last, volume=float(db["v"]), high=max(float(db["h"]), last),
                       low=min(float(db["l"]), last))
    return pd.DataFrame.from_dict(rows, orient="index")


def live_yahoo(symbols, today):
    import yfinance as yf
    raw = yf.download(symbols, period="5d", interval="1d", auto_adjust=False, group_by="column", threads=True,
                      progress=False)
    if raw.empty:
        return None
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    if raw.index[-1].date() != today:
        print("  Yahoo has no bar for today yet")
        return None
    df = pd.DataFrame({k: raw[c].iloc[-1] for k, c in (("open", "Open"), ("last", "Close"), ("volume", "Volume"),
                                                       ("high", "High"), ("low", "Low"))}).dropna()
    df = df[df["volume"] > 0]
    df.attrs["source"] = "Yahoo (live daily bar)"
    return df


# ---------------------------------------------------------------------------- picks
def same_theme(hist, a, b):
    """Correlation of the daily moves of two stocks over the last THEME_DAYS days (0 if there is too little history)."""
    if a not in hist.columns or b not in hist.columns:
        return 0.0
    r = hist[[a, b]].pct_change(fill_method=None).iloc[-THEME_DAYS:].dropna()
    c = r[a].corr(r[b]) if len(r) >= 30 else 0.0
    return 0.0 if pd.isna(c) else float(c)


def lower_wick(tbl):
    """Lower wick as % of today's range so far (empty if there is no high / low)."""
    if "high" not in tbl or "low" not in tbl:
        return pd.Series(np.nan, index=tbl.index)
    rng = (tbl["high"] - tbl["low"]).where(tbl["high"] > tbl["low"])
    return 100 * (tbl[["open", "last"]].min(axis=1) - tbl["low"]) / rng


def apply_rules(tbl, hist, check=None, max_theme=0, short=None, max_short=0, min_price=0, max_wick=0):
    """The extra rules. Going down the ranks, a stock is left out if it costs less than min_price (0 = rule off), if its
    lower wick is at least max_wick % of today's range (0 = rule off; no high / low = not skipped), if it
    does not need money
    (check(ticker) -> (True / False / None, reason); None = rule off), if more than max_short % of its shares are sold short
    (short(ticker) -> (percent or None, text); max_short 0 = rule off) or if max_theme stocks of its own theme are already
    bought tonight (0 = rule off). The next rank takes its place. The picks without these rules stay in decision_base."""
    if max_wick:                                              # the same night without the wick rule, for --review
        tbl["decision_no_skips"] = apply_rules(tbl.copy(), hist, check, max_theme, short, max_short, min_price)["decision"]
        tbl["lower_wick_pct"] = lower_wick(tbl)
    tbl["decision_base"], tbl["needs_money"], tbl["money_why"], tbl["theme_why"] = tbl["decision"], "", "", ""
    tbl["short_pct"], tbl["short_why"] = np.nan, ""
    bought = []
    for t in tbl.index:
        if tbl.at[t, "decision_base"].startswith("skip"):
            continue
        if min_price and tbl.at[t, "last"] < min_price:
            tbl.at[t, "decision"] = f"skip: price under ${min_price:g} (fees too high)"
            continue
        if max_wick and tbl.at[t, "lower_wick_pct"] >= max_wick - 1e-9:
            tbl.at[t, "decision"] = f"skip: long lower wick ({tbl.at[t, 'lower_wick_pct']:.0f}% of today's range, limit {max_wick:g}%)"
            continue
        if check:
            ok, why = check(t)
            tbl.at[t, "needs_money"] = "?" if ok is None else "yes" if ok else "no"
            tbl.at[t, "money_why"] = why
            if ok is False:
                tbl.at[t, "decision"] = f"skip: does not need money ({why})"
                continue
        if max_short and short:
            pct, why = short(t)
            tbl.at[t, "short_pct"], tbl.at[t, "short_why"] = np.nan if pct is None else pct, why
            if pct is not None and pct > max_short:
                tbl.at[t, "decision"] = f"skip: {why}, limit {max_short:g}%"
                continue
        if len(bought) >= SLOTS:
            tbl.at[t, "decision"] = f"pass, not needed ({SLOTS} slots full)"
            continue
        if max_theme:
            alike = {b: c for b in bought for c in [same_theme(hist, t, b)] if c >= THEME_CORR}
            tbl.at[t, "theme_why"] = ", ".join(f"{b} {c:.2f}" for b, c in alike.items())
            if len(alike) >= max_theme:
                tbl.at[t, "decision"] = f"skip: same theme as {', '.join(alike)} (at most {max_theme} a night)"
                continue
        bought.append(t)
        tbl.at[t, "decision"] = "BUY"
    return tbl


def make_picks(hist, live, earnings, today, spy_adj=None, check=None, max_theme=0, short=None, max_short=0, min_price=0,
               max_wick=0):
    ok, spy, tbl = g2.make_picks_g2(hist, live, earnings, today, SLOTS, MAX_RANK, MIN_UP, MAX_BETA, SF, spy_adj)
    extra = bool(check or max_theme or max_short or min_price or max_wick)
    if extra:
        tbl = apply_rules(tbl, hist, check, max_theme, short, max_short, min_price, max_wick)
    rng = (tbl["high"] - tbl["low"]).replace(0, np.nan)
    tbl["range_pos"] = (tbl["last"] - tbl["low"]) / rng
    tbl["stretched"] = (tbl["day_pct"] > HALF_UP) | (tbl["range_pos"] >= HALF_RANGE)
    full = np.where(tbl["stretched"], 0.5, 1.0)
    tbl["size"] = np.where(tbl["decision"] == "BUY", full, 0.0)
    if extra:
        tbl["size_base"] = np.where(tbl["decision_base"] == "BUY", full, 0.0)
    return ok, spy, tbl


def add_shares(tbl, capital, stop_pct):
    tbl = lp.add_shares(tbl, capital, SLOTS, stop_pct)
    tbl["shares"] = np.floor(tbl["size"] * capital / SLOTS / tbl["last"]).fillna(0).astype(int)
    return tbl


def size_lines(tbl, capital):
    out = []
    for t, r in tbl[tbl["decision"] == "BUY"].iterrows():
        why = [x for x, c in ((f"up {r['day_pct']:.0f}% today", r["day_pct"] > HALF_UP),
                              (f"at {100 * r['range_pos']:.0f}% of today's range", r["range_pos"] >= HALF_RANGE)) if c]
        out.append(f"{t}: {'HALF' if r['size'] < 1 else 'full'} size, up to {r['size'] * capital / SLOTS:,.0f}"
                   + (f" ({', '.join(why)})" if why else ""))
        if r.get("money_why"):
            out.append(f"{t} {'needs money' if r['needs_money'] == 'yes' else 'NEEDS-MONEY RULE NOT CHECKED'}: {r['money_why']}")
        if r.get("short_why"):
            out.append(f"{t}: {'SHORT SELLING NOT CHECKED, ' if pd.isna(r['short_pct']) else ''}{r['short_why']}")
        if "lower_wick_pct" in tbl and pd.isna(r["lower_wick_pct"]):
            out.append(f"{t}: LOWER WICK NOT CHECKED (no high / low for today)")
        if r["shares"] == 0:
            out.append(f"  {t}: one share costs more than its slot - raise CAPITAL or skip it")
    return out


RULES = (f"Rules (Russell 2000 side plan): SPY filter as in the S&amp;P plan. Leave out beta &gt; {MAX_BETA:g}, rank the Russell 2000 "
         f"by dollar volume, go down ranks 1-{MAX_RANK} and buy the first {SLOTS} above their SMA200, without earnings today or "
         f"next trading day, at least {MIN_UP:g}% above today's open, cost at least $3, have no long lower wick (under 40% of today's range), and that need money (share offering in the last year or burning cash) and have at most 30% of their shares sold short; at most 2 stocks of the same theme (moves of the last 60 days correlate 0.5 or more). Half size if up more than {HALF_UP:g}% today or in the "
         f"top {100 * (1 - HALF_RANGE):.0f}% of today's range.")


def add_news(news_html):
    """Put the news check right under the summary, in the desktop and the phone report (for this process only)."""
    desk, lite = lp._summary_card_html, lp._summary_lite_html
    lp._summary_card_html = lambda *a, **k: desk(*a, **k) + news_html
    lp._summary_lite_html = lambda *a, **k: lite(*a, **k) + news_html


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=10000.0, help="capital of THIS side plan")
    ap.add_argument("--stop-pct", type=float, default=20.0)
    ap.add_argument("--needs-money", type=int, choices=[0, 1], default=1, help="1 = only companies that need money (default)")
    ap.add_argument("--max-theme", type=int, choices=[0, 1, 2], default=2, help="most stocks of one theme a night, 0 = rule off")
    ap.add_argument("--min-price", type=float, default=3.0, help="skip stocks that cost less than this, 0 = rule off")
    ap.add_argument("--max-short", type=float, default=30.0, help="skip stocks with more %% of shares sold short, 0 = rule off")
    ap.add_argument("--max-wick", type=float, default=40.0, help="skip stocks whose lower wick is at least this %% of today's range, 0 = rule off")
    ap.add_argument("--source", choices=["auto", "alpaca", "yahoo"], default="auto")
    ap.add_argument("--notify", action="store_true", help="push the picks to your phone via ntfy")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--review", action="store_true", help="paper-trading results of logged picks")
    ap.add_argument("--cost-bps", type=float, default=4.0, help="round-trip cost used by --review")
    lp.load_env()
    a = ap.parse_args()
    if a.review:
        print("Paper-trading review: Russell 2000 side plan (every trade counted equally, half-size ones too; no stop)")
        if not os.path.exists(LOG_PATH):
            lp.review(a.cost_bps, log_path=LOG_PATH, backtest_note=NOTE)
        else:
            import tempfile
            log = pd.read_csv(LOG_PATH)
            wick = "decision_no_skips" in log
            if wick:                                          # nights before the rule: nothing was skipped
                log["decision_no_skips"] = log["decision_no_skips"].fillna(log["decision"])
                print("('Candle rules' below = this plan's long lower wick rule)")
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "log.csv")
                log.to_csv(p, index=False)
                lp.review(a.cost_bps, log_path=p, backtest_note=NOTE)
            log = log.drop(columns="decision_no_skips", errors="ignore")
            if "decision_base" in log and log["decision_base"].notna().any():
                print("\nFOR COMPARISON - the same nights WITHOUT the price, lower-wick, needs-money, short-selling and same-theme rules:")
                log["decision"] = log["decision_base"].fillna(log["decision"])
                with tempfile.TemporaryDirectory() as d:
                    p = os.path.join(d, "base.csv")
                    log.to_csv(p, index=False)
                    lp.review(a.cost_bps, log_path=p, backtest_note="~47 bps before costs")
        return

    now_ny = dt.datetime.now(lp.NY)
    today, t = now_ny.date(), now_ny.time()
    if now_ny.weekday() >= 5:
        print("Weekend - the market is closed.")
        return
    if t < dt.time(9, 30) or t > dt.time(16, 0):
        print(f"Note: it is {now_ny:%H:%M} in New York - the market is closed; numbers may be stale.")
    elif t < dt.time(15, 0):
        print(f"Note: it is only {now_ny:%H:%M} in New York. Run again around 15:30-15:45 for the real picks.")
    elif t > dt.time(15, 50):
        print("Note: it is after 15:50 New York - the MOC order deadline has passed.")

    lp.alpaca_snapshots, lp._snap_rows = snapshots, snap_rows          # for this process only
    lp.HIST_CACHE = os.path.join(HERE, "live_daily_cache_r2000.pkl")
    symbols = sorted(set(members()) | {"SPY"})
    live = None
    if a.source in ("auto", "alpaca"):
        print(f"Fetching live data for {len(symbols):,} stocks from Alpaca ...")
        live = lp.live_alpaca(symbols, today)
    if (live is None or "SPY" not in live.index) and a.source in ("auto", "yahoo"):
        print("Fetching live data from Yahoo (slow for 2,000 stocks) ...")
        live = live_yahoo(symbols, today)
    if live is None or "SPY" not in live.index:
        print("No live data for today - is the market open?")
        return 1
    source = live.attrs.get("source", "")
    dv = (live["volume"] * live["last"]).drop("SPY").sort_values(ascending=False)
    live = live.loc[["SPY"] + list(dv.index[:PRESELECT])]
    hist = lp.daily_history(sorted(live.index), today)
    lost = [s for s in dv.index[:10] if s not in hist.columns or hist[s].notna().sum() < 200]
    if lost:
        print("  Under 200 days of Yahoo history (cannot pass the SMA200 check): " + ", ".join(lost))

    nxt = pick_calendar.next_open_day(today)                  # knows the market holidays
    earnings = lp.earnings_finnhub(today, nxt)
    earn_src = "Finnhub" if earnings is not None else "Yahoo only (no FINNHUB_API_KEY)"
    earnings = earnings or {}
    spy_adj = g2.spy_adjusted_closes(today)
    seen = {}

    def check(t2):                                            # one SEC lookup per stock
        if t2 not in seen:
            seen[t2] = nm.check(t2, today)
        return seen[t2]
    check = check if a.needs_money else None
    seen_short = {}

    def short(t2):
        if t2 not in seen_short:
            seen_short[t2] = short_interest.check(t2, today)
        return seen_short[t2]
    ok, spy, tbl = make_picks(hist, live, earnings, today, spy_adj, check, a.max_theme, short, a.max_short, a.min_price, a.max_wick)
    second = lp.earnings_yahoo(list(tbl.index), today, nxt)
    if second:
        earnings = {**second, **earnings}
        ok, spy, tbl = make_picks(hist, live, earnings, today, spy_adj, check, a.max_theme, short, a.max_short, a.min_price, a.max_wick)
    earn_src += f" + Yahoo (top {MAX_RANK})"

    tbl = add_shares(tbl, a.capital, a.stop_pct)
    label = f"{LABEL} [filter {spy['filter']['value']}]"
    sizes = size_lines(tbl, a.capital)
    text = lp.format_report(tbl, ok, spy, now_ny, source, earn_src, a.capital, SLOTS, label=label)
    text += "\n" + "\n".join(["Sizes: " + " | ".join(sizes)] if sizes else [])
    print("\n" + text)
    if not a.no_log:
        f = spy["filter"]
        lp.log_run(tbl, now_ny, source, ok, log_path=LOG_PATH, extra=dict(
            spy_filter=f["value"], beta_limit=SF["below_beta"] if f["value"] in (2, 3) else MAX_BETA,
            **({c: tbl[c].values for c in ("needs_money", "money_why", "theme_why", "short_pct", "short_why", "decision_base", "size_base",
                                               "lower_wick_pct", "decision_no_skips") if c in tbl}
               if "decision_base" in tbl else {}),
            size=tbl["size"].values, range_pos=tbl["range_pos"].values, capital=a.capital))
        print(f"\nLogged to {LOG_PATH}")
    try:
        infos = pick_news.lookup_all(list(tbl.index[tbl["decision"] == "BUY"]), now_ny)
        if infos:
            print("\nNews and calendar (information only):\n  " + "\n  ".join(pick_news.text_lines(infos, today)))
        add_news(pick_news.html_section(infos, today))
    except Exception as e:
        print(f"News check failed ({type(e).__name__}) - check the news by hand; the picks above are still valid")
        add_news('<section class="card"><h2>News check</h2><p><b>The news check failed. Please check the news by hand.</b></p></section>')
    html_ok = False
    if not a.no_html:
        try:
            lp.build_html(tbl, ok, spy, now_ny, source, earn_src, a.capital, SLOTS, notify_phone=a.notify, label=label,
                          file_prefix=FILE_PREFIX, rules_html=RULES + (" <b>Tonight: " + " | ".join(sizes) + ".</b>" if sizes else ""))
            html_ok = True
        except Exception as e:
            print(f"HTML report failed ({type(e).__name__}: {e}) - the picks above are still valid")
    if a.notify and not html_ok:
        buys = tbl[tbl["decision"] == "BUY"]
        lp.notify(text, f"Russell 2000: BUY {', '.join(buys.index)}" if len(buys) else "Russell 2000: no buys tonight")


if __name__ == "__main__":
    sys.exit(main())
