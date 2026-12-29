#!/usr/bin/env python3
"""
needs_money.py - does a company "need money"? (Russell 2000 side plan)

True if, using only what was public BEFORE today, the company
  - filed a share offering (final prospectus, form 424B5 or 424B4) in the last 365 days, or
  - burned cash: operating cash flow below zero over its last 12 reported months (10-K / 10-Q).
Backtest 2017-2026: such stocks averaged +74 bps a night, all others -6 bps (project doc
overnight-plan-other-us-indexes-test.md). Data: SEC.gov (free; needs SEC_USER_AGENT="Name email" in .env).

  python overnight_gap/needs_money.py SMCI PLUG CROX      # look up some tickers
"""
import datetime as dt
import json
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
TICKERS = os.path.join(HERE, "sec_company_tickers.json")
OFFERING_FORMS = ("424B5", "424B4")
OFFERING_DAYS = 365
OCF_TAGS = ("NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")


def _get(url):
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError("SEC_USER_AGENT missing in .env")
    for k in range(4):
        r = requests.get(url, headers={"User-Agent": ua}, timeout=30)
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(1 + 2 * k)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def cik_of(ticker, max_age_days=7):
    if not os.path.exists(TICKERS) or time.time() - os.path.getmtime(TICKERS) > max_age_days * 86400:
        js = _get("https://www.sec.gov/files/company_tickers.json")
        if js:
            with open(TICKERS, "w", encoding="utf-8") as fh:
                json.dump({x["ticker"].upper(): x["cik_str"] for x in js.values()}, fh)
    with open(TICKERS, encoding="utf-8") as fh:
        return json.load(fh).get(ticker.upper().replace(".", "-"))


def last_offering(cik, today):
    """Date (YYYY-MM-DD) of the newest offering prospectus filed before today, looking back at least a year."""
    js = _get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
    if js is None:
        return None
    since = str(today - dt.timedelta(days=OFFERING_DAYS))
    tables = [js["filings"]["recent"]]
    tables += [_get("https://data.sec.gov/submissions/" + f["name"]) or {} for f in js["filings"].get("files", [])
               if f["filingTo"] >= since]
    days = [d for t in tables for d, f in zip(t.get("filingDate", []), t.get("form", []))
            if f in OFFERING_FORMS and d < str(today)]
    return max(days, default=None)


def _days(a, b):
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


def ttm(rows, today):
    """Last 12 reported months from [(start, end, value, filed, form)]: last full year + this year so far - the same
    part of last year. None if not known or older than 250 days."""
    seen = {}
    for s, e, v, filed, _ in sorted(rows, key=lambda r: (r[3], r[1], r[0] or "")):
        if s and filed < str(today):
            seen[(s, e)] = v                                  # a later filing corrects an earlier one
    x = [(s, e, _days(s, e), v) for (s, e), v in seen.items()]
    if not x:
        return None
    last = max(r[1] for r in x)
    if _days(last, str(today)) > 250:
        return None
    years = [r for r in x if 350 <= r[2] <= 380]
    if not years:
        return None
    y = max(years, key=lambda r: r[1])
    part = [r for r in x if r[1] > y[1] and r[2] < 350 and abs(_days(y[1], r[0])) <= 10]
    if not part:
        return y[3] if _days(y[1], last) <= 200 else None
    q = max(part, key=lambda r: r[1])
    p = [r for r in x if abs(_days(r[0], q[0]) - 365) <= 10 and abs(_days(r[1], q[1]) - 365) <= 10]
    return y[3] + q[3] - p[0][3] if p else y[3]


def operating_cash_flow(cik, today):
    js = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
    facts = ((js or {}).get("facts") or {}).get("us-gaap") or {}
    for tag in OCF_TAGS:
        rows = [(r.get("start"), r["end"], r["val"], r["filed"], r["form"])
                for u in (facts.get(tag) or {}).get("units", {}).values() for r in u
                if r.get("filed") and r.get("form", "")[:4] in ("10-K", "10-Q")]
        v = ttm(rows, today)
        if v is not None:
            return v
    return None


def money(v):
    a = abs(v)
    return ("-" if v < 0 else "") + (f"${a / 1e9:.1f}B" if a >= 1e9 else f"${a / 1e6:.0f}M")


def check(ticker, today):
    """(True / False / None, reason). None = the lookup failed, so the rule could not be checked."""
    try:
        cik = cik_of(ticker)
        if cik is None:
            return None, "not found on SEC.gov"
        day = last_offering(cik, today)
        recent = day is not None and _days(day, str(today)) <= OFFERING_DAYS
        ocf = operating_cash_flow(cik, today)
    except Exception as e:
        return None, f"SEC lookup failed ({type(e).__name__}: {str(e)[:80]})"
    why = [f"share offering {day}" if recent else "no share offering in a year",
           "cash flow unknown" if ocf is None else f"{'burned' if ocf < 0 else 'made'} {money(abs(ocf))} cash in 12 months"]
    return bool(recent or (ocf is not None and ocf < 0)), ", ".join(why)


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(HERE), ".env"))
    except ImportError:
        pass
    for t in sys.argv[1:]:
        ok, why = check(t, dt.date.today())
        print(f"{t:6} {'NEEDS MONEY' if ok else 'not checked' if ok is None else 'does not need money'}: {why}")
