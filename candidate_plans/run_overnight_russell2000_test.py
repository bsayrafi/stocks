#!/usr/bin/env python3
"""
candidate_plans/run_overnight_russell2000_test.py - the overnight plan (0.3% + refill, 4-value market filter) on the
Russell 2000, sized to limit the losses.

Rules (28 Dec 2026): beta <= 3 (<= 2 when the market is below its average); every stock is sold at the next open.
  A  up to 3 stocks x 1/3 of the account
  B  up to 5 stocks x 20% (ranks 1-5)
  C  as B, but half size (10%) if the stock is already up more than 30% today, or trades in the top 20% of today's range
  D  as C, with IWM (Russell 2000 ETF) as the market filter instead of SPY
  E  as A, with the same half-size rule; F as E with IWM as the market filter
  G  as E, but only companies that need money (share offering in the last 365 days or negative operating cash flow)
  H  as G, but at most 2 stocks of the same theme a night
  I  THE LIVE PLAN = H without stocks under $3 and without stocks that have more than 30% of their shares sold short
     (known from about Jan 2018)
G, H and I are decided by the live picker's own code (apply_rules in overnight_gap/live_picker_r2000.py).
B, C, E and I are also run with a stop (--stops, default 8, 10, 15 and 20% below the entry). Traded live: I with the 20% stop.

Data (each step is cached; stop with Ctrl+C any time and rerun, it resumes)
  1 Members    Russell 2000 per quarter from the SEC filings of IWM / VTWO, incl. companies that later failed or moved
               up (github.com/PatrickReck01/HistoricIndexMembership). Quarter-level precision.
               Every symbol is checked: its price must match the price in the fund's own report, else it is dropped.
  2 Prices     Alpaca daily bars, incl. delisted companies (symbols looked up as of the time they were members)
  3 Earnings   SEC filings - also covers delisted companies: the day a results 8-K (item 2.02) was filed, the event day
               written in it (some are filed days later), and the day of a 10-Q / 10-K if no such 8-K came before it.
               Share offerings (424B5 / 424B4) come from the same lists, cash flow and share counts from fetch_r2000_fundamentals.py,
               shares sold short from fetch_r2000_short_interest.py (run each once)
  4 15:45      Alpaca minute bars for every stock that reaches ranks 1-5
  5 Stop       replayed on Alpaca extended-hours minute bars, 0.5% slippage
  A stock with no trading the next day (halt) is sold at its next available open, not silently dropped.

Setup (once)
  pip install "git+https://github.com/PatrickReck01/HistoricIndexMembership@bc644af41e3efa6239f8829a40b385bb0332ea4f" "selectolax<1"
  add to .env (the SEC asks for a name and email; it is sent only to sec.gov):  SEC_USER_AGENT="Your Name you@example.com"
Usage (repo root)
  python candidate_plans/run_overnight_russell2000_test.py --check     # 1-minute test of keys and access
  python candidate_plans/run_overnight_russell2000_test.py             # everything (first run: a few hours)
Report: candidate_plans/overnight_tweaks/results/russell2000_test_<date>.txt (+ _trades.csv)
"""
import argparse
import bisect
import csv
import datetime as dt
import glob
import hashlib
import html
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, "overnight_gap")):
    if p not in sys.path:
        sys.path.insert(0, p)
from overnight_tweaks import engine as E  # noqa: E402
import run_overnight_g2_refill_full_test as F  # noqa: E402
import run_overnight_spy_band_test as B  # noqa: E402
import run_overnight_spy_bounce_test as BT  # noqa: E402
import run_overnight_spy_reentry_test as RE  # noqa: E402

CACHE = os.path.join(ROOT, "cache", "overnight_r2000")
MEMBERS = os.path.join(ROOT, "cache", "universe", "russell2000_membership.csv")
NY = "America/New_York"
URL = "https://data.alpaca.markets/v2/stocks/bars"
FIRST = pd.Timestamp("2016-01-04")                       # Alpaca's history starts here
DEPTH = 40                                               # keep stocks that ever rank this high by dollar volume
SYM_OK = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")
INF = float("inf")
# name: (most stocks, weight each, half size for stretched stocks, market filter)
VARIANTS = {"A 3 x 1/3": (3, 1 / 3, False, "SPY"), "B 5 x 20%": (5, 0.2, False, "SPY"),
            "C 5 x 20%, half if stretched": (5, 0.2, True, "SPY"), "D as C, IWM filter": (5, 0.2, True, "IWM"),
            "E 3 x 1/3, half if stretched": (3, 1 / 3, True, "SPY"), "F as E, IWM filter": (3, 1 / 3, True, "IWM")}
MAX_BETA, HALF_UP, HALF_RANGE = 3.0, 0.30, 0.80
G_, H_, I_ = "G as E, needs money", "H as G, max 2 per theme", "I live plan: H, max 30% short, min $3"
MAX_THEME, MAX_SHORT, MIN_PRICE = 2, 30.0, 3.0
SHORT_LAG = 9                                            # business days from the report date until a figure is used
PLANS = {**{n: v[3] for n, v in VARIANTS.items()}, G_: "SPY", H_: "SPY", I_: "SPY"}       # name: market filter


# ---------------------------------------------------------------------------- network
class Limiter:
    def __init__(self, per_min):
        self.gap, self.next, self.lock = 60.0 / per_min, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


ALP, SEC = Limiter(190), Limiter(420)


def http(url, limiter, **kw):
    for k in range(6):
        limiter.wait()
        try:
            r = requests.get(url, timeout=60, **kw)
        except requests.RequestException:
            if k == 5:
                raise
            time.sleep(2 ** k)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 * (k + 1))
            continue
        return r
    r.raise_for_status()
    return r


def bars(symbols, timeframe, start, end, hdr, asof="-", adjustment="raw"):
    """{symbol: DataFrame[t, o, h, l, c, v]}, t in New York time. Unknown symbols are left out."""
    symbols, out, tok = list(symbols), {}, None
    # Alpaca only accepts times with a zone (RFC 3339)
    start, end = (t if t.tzinfo else t.tz_localize(NY) for t in (pd.Timestamp(start), pd.Timestamp(end)))
    while symbols:
        q = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start.isoformat(), "end": end.isoformat(),
             "feed": "sip", "adjustment": adjustment, "asof": asof, "limit": 10000}
        if tok:
            q["page_token"] = tok
        r = http(URL, ALP, headers=hdr, params=q)
        if r.status_code == 400:                           # 'invalid symbol: XYZ' -> drop it and start again
            bad = [s for s in symbols if re.search(rf"\b{re.escape(s)}\b", r.text)]
            if not bad:
                raise RuntimeError(f"Alpaca: {r.text[:200]}")
            symbols, out, tok = [s for s in symbols if s not in bad], {}, None
            continue
        r.raise_for_status()
        js = r.json()
        for s, b in (js.get("bars") or {}).items():
            out.setdefault(s, []).extend((x["t"], x["o"], x["h"], x["l"], x["c"], x["v"]) for x in b)
        tok = js.get("next_page_token")
        if not tok:
            break
    res = {}
    for s, b in out.items():
        df = pd.DataFrame(b, columns=["t", "o", "h", "l", "c", "v"])
        df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY)
        res[s] = df.sort_values("t").reset_index(drop=True)
    return res


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.to_pickle(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def parallel(jobs, fn, label, on_done=None, every=100):
    """fn(job) in 4 threads; failures are reported and retried on the next run."""
    if not jobs:
        return
    print(f"{label}: {len(jobs)} to do ...", flush=True)
    t0, failed = time.time(), 0

    def safe(j):
        try:
            return j, fn(j), None
        except Exception as e:                              # network problem: leave it uncached
            return j, None, e
    with ThreadPoolExecutor(4) as ex:
        for n, (j, v, err) in enumerate(ex.map(safe, jobs), 1):
            if err is not None:
                failed += 1
                if failed <= 3:
                    print(f"  failed: {type(err).__name__}: {str(err)[:150]}")
            elif on_done:
                on_done(j, v, n)
            if n % every == 0 or n == len(jobs):
                left = (time.time() - t0) / n * (len(jobs) - n) / 60
                print(f"  {n}/{len(jobs)} (~{left:.0f} min left)", flush=True)
    if failed:
        print(f"  {failed} failed - rerun the script to fetch them")
        FAILED.append(f"{label}: {failed} of {len(jobs)}")


FAILED = []


# ---------------------------------------------------------------------------- 1 members
def build_members(start, end):
    if not os.path.exists(MEMBERS):
        try:
            from historic_index_membership import get_index_membership
        except ImportError as e:
            raise SystemExit(f"The membership tool cannot be loaded (see Setup at the top of this script): {e}")
        if not os.environ.get("SEC_USER_AGENT"):
            raise SystemExit('Add SEC_USER_AGENT="Your Name you@example.com" to .env')
        print("Rebuilding Russell 2000 membership from SEC filings (long the first time; cached) ...", flush=True)
        m = get_index_membership("russell2000", start=str(start.date()), end=str(end.date()),
                                 user_agent=os.environ["SEC_USER_AGENT"], cache_dir=os.path.join(CACHE, "edgar"))
        with open(MEMBERS + ".log", "w", encoding="utf-8") as fh:
            fh.write("\n".join([f"{r.period} {r.fund} {r.form} {r.stocks}" for r in m.reports] + m.warnings))
        m.to_csv(MEMBERS + ".tmp")
        os.replace(MEMBERS + ".tmp", MEMBERS)
    d = pd.read_csv(MEMBERS, dtype=str, keep_default_na=False)
    for c in ("valid_from", "valid_to", "last_seen"):
        d[c] = pd.to_datetime(d[c].replace("", None))
    d["ticker"] = d["ticker"].str.strip().str.upper().str.replace("-", ".", regex=False)
    return d


def series_table(d, today):
    """One row per company: key, symbol, the date to look the symbol up at, first / last needed day."""
    snaps = sorted(set(d["valid_from"]) | set(d["last_seen"]))
    rows, used = [], set()
    for (cik, tk), g in d[(d["cik"] != "") & d["ticker"].str.match(SYM_OK)].groupby(["cik", "ticker"]):
        seen = [s for s in snaps if ((g["valid_from"] <= s) & (g["last_seen"] >= s)).any()]
        now = (g["ticker_source"] == "today").any()
        asof = today if now else seen[len(seen) // 2]
        if (tk, asof) in used:
            continue
        used.add((tk, asof))
        last = today if g["valid_to"].isna().any() else g["valid_to"].max() + pd.Timedelta(days=30)
        rows.append(dict(key=f"{tk}#{cik}", sym=tk, cik=cik, asof=asof,
                         start=max(FIRST, g["valid_from"].min() - pd.Timedelta(days=430)), end=min(today, last)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 2 daily bars
def daily(tab, adjustment, hdr, label):
    """{key: DataFrame indexed by day}; chunks of up to 100 symbols that share a look-up date."""
    folder, jobs, files = os.path.join(CACHE, "daily"), [], []
    for asof, g in tab.sort_values(["asof", "start", "key"]).groupby("asof"):
        for i in range(0, len(g), 100):
            c = g.iloc[i:i + 100]
            sig = f"{adjustment}|{asof.date()}|{c['start'].min().date()}|{c['end'].max().date()}|" + ",".join(c["key"])
            path = os.path.join(folder, hashlib.md5(sig.encode()).hexdigest() + ".pkl")
            files.append(path)
            if not os.path.exists(path):
                jobs.append((path, asof, c))

    def get(job):
        path, asof, c = job
        b = bars(c["sym"], "1Day", c["start"].min(), c["end"].max(), hdr, asof=str(asof.date()), adjustment=adjustment)
        out = {}
        for k, s in zip(c["key"], c["sym"]):
            if s in b:
                df = b[s]
                df.index = pd.DatetimeIndex(df["t"].dt.tz_localize(None).dt.normalize())
                out[k] = df.loc[~df.index.duplicated(), ["o", "h", "l", "c", "v"]].astype("float64")
        save(out, path)
    parallel(jobs, get, label, every=10)
    res = {}
    for path in files:
        if os.path.exists(path):
            res.update(pd.read_pickle(path))
    return res


# ---------------------------------------------------------------------------- identity check
# Right tickers for companies the membership tool mislabels and that have none on file today (checked like all others)
FIX = {"1133470": "CVGW", "1575828": "XPRO"}
# Nights where the price jump is a share exchange, not a return: CLBK's 21 Jul 2026 conversion into new shares
EXCHANGES = [("CLBK#2115119", "2026-07-20")]


def fund_prices():
    """cache/overnight_r2000/fund_prices.csv: report date, holding name, CUSIP and price = value / shares, read from the
    fund reports the membership step already saved (NPORT-P XML; N-Q / N-CSR tables 'name | shares | value')."""
    path=os.path.join(CACHE, "fund_prices.csv")
    if os.path.exists(path): return path
    docs,period={},{}
    for m in glob.glob(os.path.join(CACHE, "edgar", "*", "*.meta.json")):
        with open(m,encoding="utf-8") as fh: url=json.load(fh)["url"]
        g=re.search(r"/data/(1100663|1021882)/(\d{18})/(.+)$",url)
        if not g: continue
        body=m.replace(".meta.json",".body")
        if g.group(3).endswith("index.htm"):
            with open(body,encoding="utf-8") as fh: t=re.sub(r"<[^>]+>"," ",fh.read())
            p=re.search(r"Period of Report\s+(\d{4}-\d\d-\d\d)",t)
            if p: period[g.group(2)]=p.group(1)
        else: docs.setdefault(g.group(2),[]).append((g.group(1),body))
    num=re.compile(r"[\d,]+"); out=set()
    for acc,fs in docs.items():
        for trust,body in fs:
            with open(body,encoding="utf-8") as fh: s=fh.read()
            if "<invstOrSec>" in s:
                day=re.search(r"<repPdDate>(.*?)<",s).group(1)
                for b in s.split("<invstOrSec>")[1:]:
                    f=lambda k:(re.search(rf"<{k}>(.*?)</{k}>",b,re.S) or [None,""])[1].strip()
                    try: n,v=float(f("balance")),float(f("valUSD"))
                    except ValueError: continue
                    if n>0 and v>0 and f("units")=="NS": out.add((day,html.unescape(f("name")),f("cusip"),round(v/n,4)))
            elif acc in period:
                k=1000 if trust=="1021882" else 1
                for row in re.split(r"(?i)<tr\b",s)[1:]:
                    row=re.sub(r"(?is)<sup\b.*?</sup>"," ",row)
                    cells=[" ".join(html.unescape(re.sub(r"<[^>]+>"," ",c)).replace("\xa0"," ").split()) for c in re.split(r"(?i)<td\b[^>]*>",row)[1:]]
                    cells=[c for c in cells if c not in ("","$")]
                    if len(cells)==3 and num.fullmatch(cells[1]) and num.fullmatch(cells[2]) and re.search("[A-Za-z]{2}",cells[0]):
                        n,v=int(cells[1].replace(",","") or 0),int(cells[2].replace(",","") or 0)*k
                        if n>0 and v>0: out.add((period[acc],cells[0],"",round(v/n,4)))
    with open(path+".tmp","w",newline="",encoding="utf-8") as fh:
        w=csv.writer(fh); w.writerow(["date","name","cusip","price"]); w.writerows(sorted(out))
    os.replace(path+".tmp",path); return path


def name_key(s):
    s = re.sub(r"[.,\u2019'/()&-]", " ", s.lower())
    s = re.sub(r"\b(inc|corp|corporation|incorporated|co|company|ltd|limited|the|class [a-z]|cl [a-z]|plc|nv|lp|llc)\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def identity(d, raw):
    """{key: [(report date, 'ok' / 'bad' / 'unknown')]}: is the price behind the symbol the price the fund reported?"""
    fp = pd.read_csv(fund_prices(), dtype={"cusip": str}, parse_dates=["date"], keep_default_na=False)
    fp["k"] = fp["name"].map(name_key)
    by_cusip = {k: g["price"].values for k, g in fp[fp["cusip"].str.len() == 9].groupby(["date", "cusip"])}
    by_name = {k: g["price"].values for k, g in fp.groupby(["date", "k"])}
    dates, out = sorted(fp["date"].unique()), {}
    for key, g in d.assign(key=d["ticker"] + "#" + d["cik"]).groupby("key"):
        if key not in raw:
            continue
        c = raw[key]["c"]
        for row in g.itertuples():
            for t in dates:
                if not row.valid_from <= t <= row.last_seen:
                    continue
                p = by_cusip.get((t, row.cusip))
                p = by_name.get((t, name_key(row.name))) if p is None else p
                x = c.loc[t - pd.Timedelta(days=5):t]
                tol = 0.10 if t == pd.Timestamp("2018-11-30") else 0.03          # that report is in thousands
                out.setdefault(key, []).append((t, "unknown" if p is None or not len(x) else
                                                "ok" if (abs(p / x.iloc[-1] - 1) < tol).any() else "bad"))
    return {k: sorted(v) for k, v in out.items()}


def trusted_days(days, marks):
    """Days whose neighbouring fund reports do not contradict the symbol; nothing if no report ever confirmed it."""
    ok = np.zeros(len(days), dtype=bool)
    if not any(m == "ok" for _, m in marks):
        return ok
    ok[:] = True
    for i, (t, m) in enumerate(marks):
        if m == "bad":
            a = marks[i - 1][0] if i else pd.Timestamp.min
            b = marks[i + 1][0] if i + 1 < len(marks) else pd.Timestamp.max
            ok &= ~((days > a) & (days < b))
    return ok


# ---------------------------------------------------------------------------- 3 earnings (SEC 8-K item 2.02, 10-Q, 10-K)
def report_dates(rows):
    """Days on which results came out, from [(form, items, accepted, event or period date)] of one company."""
    ny = lambda a: pd.Timestamp(a).tz_convert(NY).tz_localize(None).normalize()
    news, quarterly = set(), set()
    for form, items, acc, event in rows:
        if form.startswith("8-K") and "2.02" in (items or ""):
            day = ny(acc)
            news.add(day)
            if event and 0 <= (day - pd.Timestamp(event)).days <= 7:
                news.add(pd.Timestamp(event))                     # announced on this day, filed later
        elif form in ("10-Q", "10-K", "10-QT", "10-KT"):
            quarterly.add(ny(acc))
    known = np.array(sorted(news), dtype="datetime64[D]")
    for day in quarterly:                                         # results that no 8-K announced in the 45 days before
        d = np.datetime64(day, "D")
        if not ((known <= d) & (known >= d - np.timedelta64(45, "D"))).any():
            news.add(day)
    return sorted(news)


def sec_dates(ciks):
    """{cik: {"results": [days results came out], "offerings": [filing days of share offerings, YYYY-MM-DD]}}"""
    import needs_money as nm
    path = os.path.join(CACHE, "sec_dates.pkl")
    cache = pd.read_pickle(path) if os.path.exists(path) else {}
    hdr = {"User-Agent": os.environ.get("SEC_USER_AGENT", "")}

    def get(cik):
        def pull(b):
            rows.extend(zip(b["form"], b["items"], b["acceptanceDateTime"], b["reportDate"]))
            offers.update(x for f, x in zip(b["form"], b["filingDate"]) if f in nm.OFFERING_FORMS)
        rows, offers = [], set()
        r = http(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", SEC, headers=hdr)
        if r.status_code == 404:
            return {"results": [], "offerings": []}
        r.raise_for_status()
        js = r.json()
        pull(js["filings"]["recent"])
        for f in js["filings"].get("files", []):
            if f["filingTo"] >= "2016-06-01":
                q = http("https://data.sec.gov/submissions/" + f["name"], SEC, headers=hdr)
                q.raise_for_status()
                pull(q.json())
        return {"results": report_dates(rows), "offerings": sorted(offers)}

    def done(cik, v, n):
        cache[cik] = v
        if n % 200 == 0:
            save(cache, path)
    todo = [c for c in ciks if c not in cache]
    parallel(todo, get, "Earnings and share offering dates from SEC filings", done)
    if todo:
        save(cache, path)
    return cache


def figures():
    """{cik: {tag: rows}}: cash flow and share counts only; a small extract of fundamentals.pkl, remade when that changes."""
    import needs_money as nm
    import short_interest as si
    tags = nm.OCF_TAGS + (si.OUT_TAG, si.DILUTED_TAG)
    full, small = os.path.join(CACHE, "fundamentals.pkl"), os.path.join(CACHE, "figures.pkl")
    if not os.path.exists(full):
        raise SystemExit("Cash flow and share figures missing. Run once: python candidate_plans/fetch_r2000_fundamentals.py")
    if not os.path.exists(small) or os.path.getmtime(small) < os.path.getmtime(full):
        pd.to_pickle({c: {t: v[t] for t in tags if t in v} for c, v in pd.read_pickle(full).items()}, small)
    return pd.read_pickle(small)


def money_check(offers, figures):
    """check(key, day) -> (True / False, reason) for the needs-money rule, only from what was filed before that day."""
    import needs_money as nm
    unknown = set()

    def check(key, day):
        cik = key.split("#")[1]
        last = max((x for x in offers.get(cik, []) if x < str(day)), default=None)
        if cik not in figures:
            unknown.add(key)
        rows = figures.get(cik) or {}
        ocf = next((v for v in (nm.ttm(rows[t], day) for t in nm.OCF_TAGS if t in rows) if v is not None), None)
        offer = last is not None and nm._days(last, str(day)) <= nm.OFFERING_DAYS
        return bool(offer or (ocf is not None and ocf < 0)), ""
    return check, unknown


def short_check(figures):
    """short(key, day) -> (percent of shares sold short or None, text), only from reports published before that day."""
    import short_interest as si
    path = os.path.join(CACHE, "short_interest.pkl")
    if not os.path.exists(path):
        raise SystemExit("Short-selling figures missing. Run once: python candidate_plans/fetch_r2000_short_interest.py")
    data = {s: ([x[0] for x in v], np.busday_offset([x[0] for x in v], SHORT_LAG, roll="backward").astype(str).tolist(), [x[1] for x in v])
            for s, v in pd.read_pickle(path).items() if v}

    def short(key, day):
        sym, cik = key.split("#")
        if sym not in data:
            return None, ""
        dates, known, rows = data[sym]                       # report date, usable from, shares short
        i = bisect.bisect_right(known, str(day)) - 1
        if i < 0 or (day - dt.date.fromisoformat(dates[i])).days > si.MAX_AGE:
            return None, ""
        f = figures.get(cik) or {}
        p = si.percent(rows[i], f.get(si.OUT_TAG, []), f.get(si.DILUTED_TAG, []), day)
        return p, "" if p is None else f"{p:.0f}% short"
    return short


def live_weights(P, passed, stretched, check, max_theme, short, max_short, min_price):
    """Weights of the live plan: the live picker's extra rules on the stocks that passed the other checks (ranks 1-5)."""
    import live_picker_r2000 as live
    W, rk = pd.DataFrame(0.0, index=P.dates, columns=P.tickers), P.ranks()
    for i in np.nonzero(passed.any(axis=1).values)[0]:
        t = P.dates[i]
        ks = rk.iloc[i][passed.iloc[i].values].sort_values().index
        tbl = pd.DataFrame({"decision": ["BUY" if n < live.SLOTS else "pass" for n in range(len(ks))],
                            "last": P.raw_open.loc[t, ks] * (1 + P.dec_up.loc[t, ks])}, index=ks)
        hist = P.close[list(ks)].iloc[max(0, i - live.THEME_DAYS - 1):i]                # up to yesterday
        tbl = live.apply_rules(tbl, hist, lambda k: check(k, t.date()), max_theme, lambda k: short(k, t.date()), max_short, min_price)
        for k in tbl.index[tbl["decision"] == "BUY"]:
            W.at[t, k] = (0.5 if stretched.at[t, k] else 1.0) / live.SLOTS
    return W


# ---------------------------------------------------------------------------- 4 / 5 minute bars
def night_bars(want, info, name, window, hdr, label):
    """{(day, key): value or None}. Symbols are asked for by their plain name first; the ones without data are
    asked again as of the company's own look-up date (renamed later or earlier)."""
    path = os.path.join(CACHE, name)
    cache = pd.read_pickle(path) if os.path.exists(path) else {}
    jobs = [(d, [k for k in ks if (d, k) not in cache]) for d, ks in sorted(want.items())]
    jobs = [j for j in jobs if j[1]]

    def get(job):
        d, ks = job
        t0, t1, shrink = window(d)
        out, by = {}, {}
        for k in ks:
            by.setdefault(info[k][0], []).append(k)
        b = bars(by, "1Min", t0, t1, hdr)
        for s, kk in by.items():
            for k in kk:
                out[k] = shrink(k, d, b.get(s))
        again = {}
        for k in ks:
            if out[k] is None:
                again.setdefault(info[k][1], []).append(k)
        for asof, kk in again.items():
            b = bars([info[k][0] for k in kk], "1Min", t0, t1, hdr, asof=asof)
            for k in kk:
                out[k] = shrink(k, d, b.get(info[k][0]))
        return out

    def done(job, v, n):
        cache.update({(job[0], k): x for k, x in v.items()})
        if n % 250 == 0:
            save(cache, path)
    parallel(jobs, get, label, done)
    if jobs:
        save(cache, path)
    return cache


# ---------------------------------------------------------------------------- panel
def make_panel(adj, raw, earn, tab, d):
    data = {}
    for k in set(adj) & set(raw):
        a, r = adj[k], raw[k]
        ix = a.index.intersection(r.index)
        df = pd.DataFrame({"Open": r["o"], "High": r["h"], "Low": r["l"], "Close": r["c"], "Volume": r["v"]}).loc[ix]
        # raw high / low / close / volume, dividend- and split-adjusted close
        df["Adj Close"] = a["c"].loc[ix]
        data[k] = df[df["Volume"] > 0]
    P = F.FullPanel(data, [(pd.Timestamp("2000-01-01"), set())], earn, 10)
    P.raw_close = pd.DataFrame({t: data[t]["Close"] for t in P.tickers}).reindex(P.dates)
    P.raw_open = pd.DataFrame({t: data[t]["Open"] for t in P.tickers}).reindex(P.dates)
    P.high = pd.DataFrame({t: data[t]["High"] for t in P.tickers}).reindex(P.dates)
    P.low = pd.DataFrame({t: data[t]["Low"] for t in P.tickers}).reindex(P.dates)
    M = pd.DataFrame(False, index=P.dates, columns=P.tickers)
    for r in d.itertuples():
        k = f"{r.ticker}#{r.cik}"
        if k in M.columns:
            M.loc[(P.dates >= r.valid_from) & ((P.dates <= r.valid_to) if pd.notna(r.valid_to) else True), k] = True
    P.member = M & P.close.notna()
    # no bar the next day: sold at the next open there is; none at all (delisted overnight): 0%, counted below
    later = P.open.bfill().shift(-1)
    ret = later / P.close - 1
    P.halted = P.close.notna() & P.open.shift(-1).isna()
    P.halted.iloc[-1] = False
    P.gone = P.halted & later.isna()
    P.ret = ret.mask(P.gone, 0.0)
    P.ret.iloc[-1] = np.nan
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=180000.0)
    ap.add_argument("--stops", default="8,10,15,20", help="stops to test, %% below the entry (empty = none)")
    ap.add_argument("--slip", type=float, default=0.50, help="stop slippage, %% (default 0.5)")
    ap.add_argument("--check", action="store_true", help="test keys and access, then stop")
    a = ap.parse_args()
    import ah_exit
    hdr = ah_exit.headers()                                 # also loads .env
    today = pd.Timestamp(dt.date.today())

    if a.check:
        b = bars(["AAPL"], "1Day", today - pd.Timedelta(days=12), today - pd.Timedelta(days=2), hdr)
        print(f"Alpaca: {'OK' if b else 'NO DATA'} ({len(b.get('AAPL', []))} AAPL bars)")
        b = bars(["SIVB"], "1Day", pd.Timestamp("2022-06-01"), pd.Timestamp("2022-07-01"), hdr, asof="2022-06-15")
        print(f"Alpaca, delisted company (SIVB 2022): {'OK' if b else 'NO DATA - results would miss failed companies'}")
        ua = os.environ.get("SEC_USER_AGENT", "")
        r = http("https://data.sec.gov/submissions/CIK0000320193.json", SEC, headers={"User-Agent": ua}) if ua else None
        print("SEC: " + ("SEC_USER_AGENT missing in .env" if not ua else "OK" if r.ok else f"HTTP {r.status_code}"))
        try:
            import historic_index_membership  # noqa: F401
            print("Membership tool: OK")
        except ImportError as e:
            print(f"Membership tool: cannot be loaded - {e}")
        return

    d = build_members(pd.Timestamp("2016-12-01"), today)
    tab = series_table(d, today)
    etf = pd.DataFrame([dict(key=s, sym=s, cik="", asof=today, start=FIRST, end=today) for s in ("SPY", "IWM")])
    print(f"Members: {d.shape[0]:,} spans, {len(tab):,} companies with a symbol")
    adj = daily(tab, "all", hdr, "Daily prices (chunks of 100 companies)")
    etf_adj, etf_raw = daily(etf, "all", hdr, "SPY and IWM"), daily(etf, "raw", hdr, "SPY and IWM, unadjusted")
    if "SPY" not in etf_adj or "IWM" not in etf_adj:
        raise SystemExit("No SPY / IWM prices from Alpaca - try again")
    days = etf_adj["SPY"].index

    # who ever gets near the top by dollar volume (all betas)
    print("Finding the most-traded members ...", flush=True)
    keys = [k for k in tab["key"] if k in adj]
    dv = np.full((len(days), len(keys)), np.nan)
    spans = {k: g for k, g in d.assign(key=d["ticker"] + "#" + d["cik"]).groupby("key")}
    n_member = np.zeros(len(days))
    for j, k in enumerate(keys):
        x = (adj[k]["c"] * adj[k]["v"]).reindex(days).values
        m = np.zeros(len(days), dtype=bool)
        for r in spans[k].itertuples():
            m |= (days >= r.valid_from) & ((days <= r.valid_to) if pd.notna(r.valid_to) else True)
        dv[:, j] = np.where(m, x, np.nan)
        n_member += m & np.isfinite(x)
    all_members = np.array([((d["valid_from"] <= t) & (d["valid_to"].isna() | (d["valid_to"] >= t))).sum() for t in days])
    filled = np.where(np.isfinite(dv), dv, -1.0)
    top = np.argpartition(-filled, min(DEPTH, filled.shape[1] - 1), axis=1)[:, :DEPTH]
    cand = sorted({keys[j] for i in range(len(days)) for j in top[i] if filled[i, j] > 0})
    ctab = tab[tab["key"].isin(cand)]
    print(f"  {len(cand):,} companies were in the top {DEPTH} at least once")
    del dv, filled
    adj = {k: adj[k] for k in cand}                         # the other companies are not needed any more
    raw = daily(ctab, "raw", hdr, "Unadjusted prices for those")
    # does the price behind each symbol match what the fund reported for the company? mislabelled ones get a second try
    # with the symbol the company has today (or FIX)
    marks = identity(d, raw)
    wrong = sorted(k for k in cand if k in raw and (any(m == "bad" for _, m in marks.get(k, [])) or
                                                    not any(m == "ok" for _, m in marks.get(k, []))))
    alt = []
    for k in wrong:
        tk, cik = k.split("#")
        g = d[(d["cik"] == cik) & (d["ticker"] == tk)]
        now = FIX.get(cik) or g["tickers_today"].iloc[0].split("|")[0].replace("-", ".")
        if now and now != tk and SYM_OK.match(now):
            alt.append(g.assign(ticker=now, ticker_source="today"))
    if alt:
        d2 = pd.concat(alt)
        tab2 = series_table(d2, today)
        adj2, raw2 = daily(tab2, "all", hdr, "Corrected symbols"), daily(tab2, "raw", hdr, "Corrected symbols, unadjusted")
        marks2 = {k: v for k, v in identity(d2, raw2).items() if k in adj2 and k not in marks}
        adj.update(adj2), raw.update(raw2), marks.update(marks2)
        d, ctab, cand = pd.concat([d, d2]), pd.concat([ctab, tab2]).drop_duplicates("key"), sorted(set(cand) | set(marks2))
    fixed = sorted(k for k in marks if k not in wrong and any(k.endswith("#" + w.split("#")[1]) for w in wrong)
                   and any(m == "ok" for _, m in marks[k]))
    print(f"  symbols that did not match the fund's own prices: {len(wrong)}; replaced by a confirmed symbol: {len(fixed)}")
    ev = sec_dates(sorted(set(ctab["cik"])))
    earn = {k: set((ev.get(c) or {}).get("results", [])) for k, c in zip(ctab["key"], ctab["cik"])}
    fig = figures()
    check, no_figures = money_check({c: v["offerings"] for c, v in ev.items()}, fig)
    short = short_check(fig)

    P = make_panel({**{k: adj[k] for k in cand if k in adj}, **etf_adj}, {**raw, **etf_raw}, earn, tab, d)
    for k in P.tickers:
        if k != "IWM":
            P.member[k] &= trusted_days(P.dates, marks.get(k, []))
    for k, t in EXCHANGES:
        if k in P.ret and pd.Timestamp(t) in P.ret.index:
            P.ret.at[pd.Timestamp(t), k] = np.nan           # not tradable that night
    info = {r.key: (r.sym, str(r.asof.date())) for r in ctab.itertuples()}
    info.update(SPY=("SPY", str(today.date())), IWM=("IWM", str(today.date())))
    win = slice(P.start, P.end)

    def ranks(cap):
        E.RANK_MAX_BETA = cap
        P.__dict__.pop("_rk", None)
        return P.ranks()
    caps = [MAX_BETA]
    want = {t: {"SPY", "IWM"} for t in P.dates[(P.dates >= P.start) & (P.dates <= P.end)]}
    depth_bad = 0
    for cap in caps:
        rk = ranks(cap).loc[win]
        depth_bad += int(((rk <= 5).sum(axis=1) < 5).sum())
        for t, row in zip(rk.index, (rk <= 5).values):
            want[t] |= {P.tickers[j] for j in np.nonzero(row)[0]}

    def w1545(t):
        z = t.tz_localize(NY)

        def shrink(k, t, df):
            if df is None or df.empty:
                return None
            p = float(df["c"].iloc[-1])
            if k == "SPY":
                return p
            lo, hi = P.low.at[t, k], P.high.at[t, k]        # a different company behind the symbol fails this
            return p if lo * 0.98 <= p <= hi * 1.02 else None
        return z + pd.Timedelta(hours=15), z + pd.Timedelta(hours=15, minutes=44), shrink
    q = night_bars({t: sorted(s) for t, s in want.items()}, info, "p1545.pkl", w1545, hdr, "15:45 prices (nights)")
    spy_open = etf_raw["SPY"]["o"]
    dec = {}
    for (t, k), p in q.items():
        if p is not None and t in want:
            o = spy_open.get(t) if k == "SPY" else P.raw_open.at[t, k] if k in P.raw_open else None
            if o and np.isfinite(o):
                dec.setdefault(t, {})[k] = (float(o), p)
    P.apply_1545(dec)

    # market filters (4-value rule) for SPY and IWM
    def market(sym):
        if sym == "SPY":
            ratio, _ = B.spy_ratio(P, dec)
            p, c = RE.spy_decision_price(P, dec), P.spy.reindex(P.dates).astype(float)
        else:
            c = etf_adj["IWM"]["c"].reindex(P.dates)
            f = c / etf_raw["IWM"]["c"].reindex(P.dates)
            p = c.copy()
            for t, row in dec.items():
                if "IWM" in row:
                    p.loc[t] = row["IWM"][1] * f.loc[t]
            ratio = p / ((c.rolling(199).sum().shift(1) + p) / 200) - 1
        s = RE.state_series(ratio, 1.0, None)
        b = ((s == 0) & (ratio > -0.015) & (ratio <= 0) & (p / c.shift(1).rolling(10).min() - 1 >= 0.02)).fillna(False)
        return (s > 0) | b, (ratio > 0).fillna(False)
    P.member["IWM"] = False                                 # IWM is a column only for its prices
    three = pd.Series(3, index=P.dates)
    mk = {s: market(s) for s in ("SPY", "IWM")}

    ranks(MAX_BETA)
    # stretched at 15:45: far up on the day, or near the top of the day's range (daily high / low, adjusted)
    p = P.open * (1 + P.dec_up)
    f = P.close / P.raw_close
    stretched = (p / P.close.shift(1) - 1 > HALF_UP) | ((p - P.low * f) / ((P.high - P.low) * f) >= HALF_RANGE)

    def weights(slots, wt, half, sym):
        w = BT.weights_top(P, 0.3, 5, *mk[sym], 2.0, pd.Series(slots, index=P.dates)) * F.TOP * wt
        return w.where(~stretched, w / 2) if half else w
    W = {n: weights(*v) for n, v in VARIANTS.items()}
    passed = weights(5, 1.0, False, "SPY") > 0                # every stock of ranks 1-5 that passes the checks
    passed.loc[P.dates < P.start] = False
    for n, m, x, y in ((G_, 0, 0, 0), (H_, MAX_THEME, 0, 0), (I_, MAX_THEME, MAX_SHORT, MIN_PRICE)):
        W[n] = live_weights(P, passed, stretched, check, m, short, x, y)
    C = "C 5 x 20%, half if stretched"
    keep = P.earnings
    P.earnings = keep & False
    W["C, earnings nights kept"] = weights(*VARIANTS[C])
    P.earnings = keep

    # stop replay
    cells = sorted({c for w in W.values() for c in w.loc[win].stack().loc[lambda s: s > 0].index})
    byn = {}
    for t, k in cells:
        byn.setdefault(t, []).append(k)
    nxt = dict(zip(P.dates[:-1], P.dates[1:]))

    def wah(t):
        t0 = t.tz_localize(NY) + pd.Timedelta(hours=16)
        t1 = nxt[t].tz_localize(NY) + pd.Timedelta(hours=9, minutes=29)

        def shrink(k, t, df):
            if df is None or df.empty:
                return None
            c0 = P.raw_close.at[t, k]
            pre = (df["t"] < nxt[t].tz_localize(NY)).values
            split = (P.ret.at[t, k] + 1) / (P.raw_open.shift(-1).at[t, k] / c0) if not P.halted.at[t, k] else 1.0
            f = np.where(pre, 1.0, split if np.isfinite(split) and abs(split - 1) > 0.2 else 1.0) / c0
            o, l = df["o"].values * f, df["l"].values * f   # as a fraction of the close, split-corrected
            if not 0.5 < o[0] < 2:
                return None                                 # another company behind the symbol
            low = np.minimum.accumulate(l)                  # keep only the bars that make a new low: any stop can use them
            i = np.nonzero(l < np.concatenate([[np.inf], low[:-1]]))[0]
            return [(float(o[x]), float(l[x])) for x in i]
        return t0, t1, shrink
    stops = [float(x) for x in a.stops.split(",") if x.strip()]
    ah = night_bars(byn, info, "ah_lows.pkl", wah, hdr, "After-hours / pre-market bars (nights)") if stops else {}
    replayed = sum(c in ah for c in cells)

    def with_stop(pct):
        """Returns with a stop: filled at the stop, or at the bar's open if it gapped below, minus slippage."""
        r, hit, lvl = P.ret.copy(), {}, 1 - pct / 100
        for t, k in cells:
            if (t, k) not in ah:                            # not downloaded: model the stop on the next open
                if r.at[t, k] <= -pct / 100:
                    r.at[t, k], hit[(t, k)] = lvl * (1 - a.slip / 100) - 1, True
                continue
            o = next((o for o, l in ah[(t, k)] or () if l <= lvl), None)
            if o is not None:
                r.at[t, k], hit[(t, k)] = min(o, lvl) * (1 - a.slip / 100) - 1, True
        return r, hit
    px = {(t, k): float(P.raw_close.at[t, k]) for t, k in cells}
    res, hits = {n: F.run_ibkr(P, w, P.ret, a.capital, px, {}) for n, w in W.items()}, {}
    for pct in stops:
        r, hit = with_stop(pct)
        for n in ("B 5 x 20%", C, "E 3 x 1/3, half if stretched", I_):
            res[f"{n[0]}, {pct:g}% stop"], hits[f"{n[0]}, {pct:g}% stop"] = F.run_ibkr(P, W[n], r, a.capital, px, hit), hit

    # ------------------------------------------------------------------------ report
    mid = P.dates[P.dates >= P.start + (P.end - P.start) / 2][0]
    s1 = P.dates[P.dates < mid][-1]
    on = P.dates.get_indexer([P.start, P.end])
    cov = 100 * n_member[on[0]:on[1]].sum() / all_members[on[0]:on[1]].sum()
    t5 = {}
    L = ["Overnight plan (0.3% + refill + market filter) on the RUSSELL 2000", "=" * 68, "",
         f"Run {dt.datetime.now():%Y-%m-%d %H:%M} | nights {P.start:%Y-%m-%d} -> {P.end:%Y-%m-%d} | IBKR fees, capital "
         f"{a.capital:,.0f} | "
         + f"no stop unless named; stops fill with {a.slip:g}% slippage",
         f"Members with prices: {cov:.1f}% of all member-days (about {n_member[on[0]:on[1]].mean():,.0f} stocks a day). "
         "The rest have no symbol or no Alpaca data.",
         f"Symbols checked against the fund's own prices: {len(marks):,}; {len(wrong)} did not match on some or all dates and "
         f"are left out there; {len(fixed)} of them replaced: " + ", ".join(k.split("#")[0] for k in fixed),
         (f"Stop replayed for {replayed:,} of {len(cells):,} trades. " if stops else "") + f"Trades checked at the 15:45 "
         f"price: {100 * np.mean([P.dec_source.at[c] == '15:45' for c in cells]):.0f}% (the rest at the close). Nights with fewer than 5 ranked stocks: {depth_bad}",
         "Incomplete downloads: " + ("; ".join(FAILED) + " -> RERUN before trusting this" if FAILED else "none"), "",
         "S&P 500 for comparison (documented): CAGR 29.3%, worst drawdown -9.2%, Sharpe 2.49, 23 bps per trade", ""]
    rows, slip_rows, quality = [], [], []
    for n, (dly, tr, ex) in res.items():
        x = dly.loc[win]
        r = E.summarize(n, dly, tr, ex, dly * 0, P.start, P.end)
        tr = tr.assign(stop=[hits.get(n, {}).get(i, False) for i in tr.index])
        rows.append(dict(plan=n, trades=r["trades"], win_pct=r["win_pct"], avg_bps=r["avg_bps"],
                         median_bps=1e4 * tr["net"].median(), t_nightly=x.mean() / x.std() * np.sqrt(len(x)),
                         cagr=r["cagr"], max_dd=r["max_dd"], sharpe=r["sharpe"], worst_pct=r["worst_pct"],
                         stops=int(tr["stop"].sum()), expo_pct=r["expo_pct"],
                         cagr_half1=E.curve(dly.loc[P.start:s1])["cagr"], cagr_half2=E.curve(dly.loc[mid:P.end])["cagr"]))
        held = tr.groupby(level=0)["weight"].sum().reindex(P.dates, fill_value=0.0)
        slip_rows.append({"plan": n, **{f"+{b} bps": E.curve((dly - held * b / 1e4).loc[win])["cagr"] for b in (0, 5, 10, 20, 30)}})
        dvol = np.array([P.dollar_vol.at[i] for i in tr.index])
        best = tr["net"].sort_values(ascending=False)
        quality.append(dict(plan=n, median_price=np.median([px[i] for i in tr.index]), median_dollar_vol_m=np.median(dvol) / 1e6,
                            size_vs_day_volume_p95=100 * np.percentile(tr["invested"] / dvol, 95),
                            avg_bps_without_best_20=1e4 * best.iloc[20:].mean() if len(best) > 20 else np.nan,
                            names=tr.index.get_level_values(1).nunique(),
                            halted=sum(P.halted.at[i] for i in tr.index), delisted=sum(P.gone.at[i] for i in tr.index)))
    fmt = dict(float_format=lambda v: f"{v:,.2f}")
    L += ["RESULTS (net of IBKR fees)", pd.DataFrame(rows).set_index("plan").to_string(**fmt), "",
          "CAGR % WITH EXTRA TRADING COST per round trip (spread and price impact on top of fees)",
          pd.DataFrame(slip_rows).set_index("plan").to_string(**fmt), "",
          "WHAT IT TRADES", pd.DataFrame(quality).set_index("plan").to_string(**fmt),
          "  size_vs_day_volume_p95 = position as % of the stock's whole-day dollar volume (95th percentile)",
          "  halted = no trading the next day, sold at the next open there was; delisted = never traded again, counted as 0%", ""]
    ctl = []
    for n, sym in PLANS.items():
        m = P.market_frame(mk[sym][0]).loc[win]
        five = (P.ranks().loc[win] <= 5) & m & ~P.earnings.loc[win]
        pick, G = W[n].loc[win] > 0, P.ret.loc[win]
        df = (G.where(pick).mean(axis=1) - G.where(five).mean(axis=1)).dropna()
        ctl.append(dict(plan=n, top5_no_checks=1e4 * np.nanmean(G.values[five.values]), picks=1e4 * np.nanmean(G.values[pick.values]),
                        picks_minus_top5=1e4 * df.mean(), t=df.mean() / df.std() * np.sqrt(len(df))))
        dep, risk = [], []
    for n in PLANS:
        t = res[n][1]
        best = t["net"].sort_values(ascending=False).index
        for m in (0, 1, 5, 10, 20, 50):
            x = t.drop(best[:m])
            row = {"plan": n, "without best": m}
            for b in (0, 10):
                y = ((x["net"] - b / 1e4) * x["weight"]).groupby(level=0).sum().reindex(P.dates, fill_value=0.0)
                row[f"cagr +{b} bps"] = E.curve(y.loc[win])["cagr"]
            dep.append(row)
        g, y = t["ret"], res[n][0].loc[win]
        risk.append({"plan": n, **{f"trades <= -{x}%": int((g <= -x / 100).sum()) for x in (8, 10, 15, 20, 30)},
                     "worst night % of account": 100 * y.min(), "nights <= -5%": int((y <= -0.05).sum()),
                     "trades >= +20%": int((g >= 0.2).sum())})
    L += ["HOW MUCH RESTS ON THE BEST TRADES (CAGR %, after fees, and with 10 bps extra cost)",
          pd.DataFrame(dep).set_index(["plan", "without best"]).to_string(**fmt), "",
          "OVERNIGHT LOSSES", pd.DataFrame(risk).set_index("plan").to_string(**fmt), ""]
    L += ["DO THE CHECKS ADD ANYTHING? gross bps per overnight hold, no stop (S&P 500: 10.3 / 21.0 / +7.3, t 3.9)",
          pd.DataFrame(ctl).set_index("plan").to_string(**fmt), ""]
    yt = pd.DataFrame({n[:1]: E.yearly(res[n][0].loc[win]) for n in PLANS})
    for x in stops:
        yt[f"I {x:g}% stop"] = E.yearly(res[f"I, {x:g}% stop"][0].loc[win])
    yt["SPY hold"] = E.yearly(P.spy.pct_change().fillna(0).loc[win])
    yt["IWM hold"] = E.yearly(etf_adj["IWM"]["c"].reindex(P.dates).pct_change().fillna(0).loc[win])
    L += ["RETURN BY YEAR (%)", yt.to_string(float_format=lambda v: f"{v:6.1f}"), ""]
    for n in PLANS:
        t = res[n][1]
        g = t.groupby(level=1)["net"].agg(["size", "mean"]).sort_values("size", ascending=False).head(15)
        L += [f"{n}: most-traded (trades, avg bps): " + ", ".join(f"{k.split('#')[0]} {int(r['size'])} ({1e4 * r['mean']:+.0f})" for k, r in g.iterrows()),
              "  worst trades: " + ", ".join(f"{k.split('#')[0]} {t0:%Y-%m-%d} {100 * v:+.1f}%" for (t0, k), v in t["net"].nsmallest(8).items())]
    L += ["", "Limits: quarterly membership; the earnings check uses SEC filings after the fact, so surprise announcements are",
          "avoided too (compare the 'earnings nights kept' rows); auction fills at the official prices, no market impact.",
          "The rules were chosen after about 200 tries on this same history: expect less than shown.",
          f"Companies without cash flow figures (only the offering part of the needs-money rule): {len(no_figures)}"
          + (" - " + ", ".join(sorted(k.split("#")[0] for k in no_figures)[:15]) if no_figures else "")]
    text = "\n".join(L)
    print("\n" + text)
    os.makedirs(E.RESULTS, exist_ok=True)
    out = os.path.join(E.RESULTS, f"russell2000_test_{today:%Y-%m-%d}.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    allt = []
    for n, (_, tr, _) in res.items():
        t = tr.reset_index()
        t.insert(0, "plan", n)
        allt.append(t)
    pd.concat(allt).to_csv(out.replace(".txt", "_trades.csv"), index=False, float_format="%.5f")
    print(f"\nSaved {os.path.relpath(out, ROOT)} (+ _trades.csv)")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    main()
