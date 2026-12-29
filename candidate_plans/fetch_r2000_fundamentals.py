#!/usr/bin/env python3
"""
candidate_plans/fetch_r2000_fundamentals.py - company fundamentals for the Russell 2000 overnight test.

Downloads the figures companies reported in their 10-K / 10-Q filings (SEC 'company facts', free) for every company that
reached ranks 1-5 in run_overnight_russell2000_test.py, and keeps, for each figure, the period it covers and the DAY IT
WAS FILED - so a test can use only what was public at the time.

Needs SEC_USER_AGENT in .env (as the main test). About 1,400 companies, roughly 10-20 minutes; saved every 100 companies,
stop with Ctrl+C and rerun to resume.
  python candidate_plans/fetch_r2000_fundamentals.py
Output: cache/overnight_r2000/fundamentals.pkl  {cik: {tag: [(start, end, value, filed, form), ...]}}
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_overnight_russell2000_test as T  # noqa: E402

OUT = os.path.join(T.CACHE, "fundamentals.pkl")
TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet", "SalesRevenueGoodsNet", "InterestAndDividendIncomeOperating", "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", "ProfitLoss",
        "NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        "CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "ShortTermInvestments", "MarketableSecuritiesCurrent", "Assets", "Liabilities", "StockholdersEquity",
        "LongTermDebt", "LongTermDebtNoncurrent", "ConvertibleNotesPayableNoncurrent", "ResearchAndDevelopmentExpense",
        "ShareBasedCompensation", "WeightedAverageNumberOfDilutedSharesOutstanding", "EntityCommonStockSharesOutstanding"]


def compact(js):
    out = {}
    for space in ("us-gaap", "dei"):
        for tag, body in (js.get("facts", {}).get(space) or {}).items():
            if tag in TAGS:
                rows = {(x.get("start"), x["end"], x["val"], x["filed"], x["form"])
                        for u in body.get("units", {}).values() for x in u if x.get("filed") and x.get("form", "")[:4] in ("10-K", "10-Q")}
                if rows:
                    out[tag] = sorted(rows, key=lambda r: (r[3], r[1], r[0] or ""))
    return out


def main():
    import ah_exit
    ah_exit.headers()                                         # loads .env
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit('Add SEC_USER_AGENT="Your Name you@example.com" to .env')
    p = os.path.join(T.CACHE, "p1545.pkl")
    if not os.path.exists(p):
        raise SystemExit("Run run_overnight_russell2000_test.py first")
    ciks = sorted({k.split("#")[1] for _, k in pd.read_pickle(p) if "#" in k})
    cache = pd.read_pickle(OUT) if os.path.exists(OUT) else {}

    def get(cik):
        r = T.http(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json", T.SEC, headers={"User-Agent": ua})
        if r.status_code == 404:                              # no structured reports (e.g. foreign filers)
            return {}
        r.raise_for_status()
        return compact(r.json())

    def done(cik, v, n):
        cache[cik] = v
        if n % 100 == 0:
            T.save(cache, OUT)
    todo = [c for c in ciks if c not in cache]
    print(f"{len(ciks):,} companies, {len(todo):,} still to download")
    try:
        T.parallel(todo, get, "Fundamentals from the SEC", done, every=50)
    finally:
        T.save(cache, OUT)
    print(f"Saved {len(cache):,} companies ({sum(bool(v) for v in cache.values()):,} with figures) to {os.path.relpath(OUT, T.ROOT)}")
    if T.FAILED:
        print("Some failed - run it again to fetch the rest.")


if __name__ == "__main__":
    main()
