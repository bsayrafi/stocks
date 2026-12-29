#!/usr/bin/env python3
"""
short_interest.py - what share of a company's stock is sold short? (Russell 2000 side plan)

Percent = shares sold short (FINRA, free, no key, twice a month) / shares outstanding (the company's own SEC reports).
This is a little lower than the "% of float" on Yahoo, which counts only the tradable shares.
Rule: stocks above 30% are skipped. It is insurance, not an improvement: since 2018 such stocks fell 15% or more overnight about
6 times as often as others (4 times among rising stocks) - project doc overnight-plan-other-us-indexes-test.md.

  python overnight_gap/short_interest.py GME ANF TEM      # look up some tickers
"""
import datetime as dt
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import needs_money as nm  # noqa: E402

URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
MAX_AGE = 50                     # days since the report's date; older = unknown
OUT_TAG, DILUTED_TAG = "EntityCommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"


def shares(rows, day):
    """Newest figure filed before `day` from [(start, end, value, filed, form)]; None if older than 200 days."""
    x = [r for r in rows if r[3] < str(day) and r[2]]
    if not x:
        return None
    r = max(x, key=lambda r: (r[1], r[3]))
    return r[2] if nm._days(r[1], str(day)) < 200 else None


def percent(short, out_rows, diluted_rows, day):
    """Percent of all shares sold short, or None. Companies with several share classes list only one of them as
    'outstanding'; then the larger diluted count is used."""
    a, w = shares(out_rows, day), shares(diluted_rows, day)
    if short is None or not (a or w):
        return None
    n = a if a and w and 1 / 1.8 < a / w < 1.8 else max(x for x in (a, w) if x)
    p = 100 * short / n
    return p if p < 120 else None                             # above that the share count must be wrong


def finra(symbol, day):
    """(settlement date, shares short) of the newest published report, or None."""
    body = {"limit": 5000, "compareFilters": [{"compareType": "equal", "fieldName": "symbolCode", "fieldValue": symbol}]}
    for k in range(3):
        r = requests.post(URL, json=body, headers={"Accept": "application/json"}, timeout=30)
        if r.status_code != 429 and r.status_code < 500:
            break
        time.sleep(2 + 2 * k)
    r.raise_for_status()
    rows = r.json() if r.status_code != 204 and r.text.strip() else []
    rows = [(x["settlementDate"][:10], x.get("currentShortPositionQuantity")) for x in rows]
    rows = [x for x in rows if x[0] < str(day) and nm._days(x[0], str(day)) <= MAX_AGE and x[1] is not None]
    return max(rows, default=None)


def check(ticker, today):
    """(percent or None, text). None = could not be checked."""
    try:
        got = next((x for x in map(lambda s: finra(s, today), dict.fromkeys((ticker.replace("-", "."), ticker.replace("-", " "),
                                                                             ticker.replace("-", "")))) if x), None)
        if got is None:
            return None, "no short-selling figure from FINRA"
        cik = nm.cik_of(ticker)
        if cik is None:
            return None, "not found on SEC.gov"
        facts = (nm._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json") or {}).get("facts") or {}

        def rows(space, tag):
            return [(r.get("start"), r["end"], r["val"], r["filed"], r["form"])
                    for u in ((facts.get(space) or {}).get(tag) or {}).get("units", {}).values() for r in u
                    if r.get("filed") and r.get("form", "")[:4] in ("10-K", "10-Q")]
        p = percent(got[1], rows("dei", OUT_TAG), rows("us-gaap", DILUTED_TAG), today)
    except Exception as e:
        return None, f"lookup failed ({type(e).__name__}: {str(e)[:80]})"
    if p is None:
        return None, "number of shares unknown"
    return p, f"{p:.0f}% of shares sold short (report of {got[0]})"


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(HERE), ".env"))
    except ImportError:
        pass
    for t in sys.argv[1:]:
        pct, why = check(t.upper(), dt.date.today())
        print(f"{t.upper():6} {'NOT CHECKED: ' if pct is None else ''}{why}")
