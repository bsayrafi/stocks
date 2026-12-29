#!/usr/bin/env python3
"""
candidate_plans/fetch_r2000_short_interest.py - shares sold short, twice a month, for the Russell 2000 overnight test.

Source: FINRA consolidated short interest (free, no account or key), for every company that reached ranks 1-5 in
run_overnight_russell2000_test.py. History starts about December 2017. FINRA publishes a figure on the 7th business day after
its settlement date, so a test must not use it earlier.
About 5-10 minutes; saved every 100 companies, stop with Ctrl+C and rerun to resume.
  python candidate_plans/fetch_r2000_short_interest.py
Output: cache/overnight_r2000/short_interest.pkl  {symbol: [(settlement date, shares short, average daily volume, days to cover,
        split flag, market, company name), ...]}
"""
import os
import sys
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_overnight_russell2000_test as T  # noqa: E402

OUT = os.path.join(T.CACHE, "short_interest.pkl")
URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
LIMIT = T.Limiter(240)


def fetch(sym):
    body = {"limit": 5000, "compareFilters": [{"compareType": "equal", "fieldName": "symbolCode", "fieldValue": sym}]}
    for k in range(6):
        LIMIT.wait()
        try:
            r = requests.post(URL, json=body, headers={"Accept": "application/json"}, timeout=60)
        except requests.RequestException:
            if k == 5:
                raise
            time.sleep(2 ** k)
            continue
        if r.status_code == 204:                              # no rows
            return []
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (k + 1))
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        if not r.text.strip():
            return []
        return sorted((x["settlementDate"][:10], x.get("currentShortPositionQuantity"), x.get("averageDailyVolumeQuantity"),
                       x.get("daysToCoverQuantity"), x.get("stockSplitFlag") or "", x.get("marketClassCode") or "",
                       x.get("issueName") or "") for x in r.json())
    raise RuntimeError(f"HTTP {r.status_code} after 6 tries")


def main():
    p = os.path.join(T.CACHE, "p1545.pkl")
    if not os.path.exists(p):
        raise SystemExit("Run run_overnight_russell2000_test.py first")
    syms = {k.split("#")[0] for _, k in pd.read_pickle(p) if "#" in k}
    syms |= {v for s in syms if "." in s for v in (s.replace(".", " "), s.replace(".", ""), s.replace(".", "/"))}
    cache = pd.read_pickle(OUT) if os.path.exists(OUT) else {}
    test = fetch("GME")
    print(f"Test with GME: {len(test)} reports, {test[0][0]} to {test[-1][0]}" if test else "Test with GME: NO DATA")
    if not test:
        raise SystemExit("FINRA returned nothing - please paste this output")
    todo = sorted(s for s in syms if s not in cache)
    print(f"{len(syms):,} symbols, {len(todo):,} still to download")

    def done(s, v, n):
        cache[s] = v
        if n % 100 == 0:
            T.save(cache, OUT)
    try:
        T.parallel(todo, fetch, "Short interest from FINRA", done, every=50)
    finally:
        T.save(cache, OUT)
    got = [v for v in cache.values() if v]
    print(f"Saved {len(cache):,} symbols ({len(got):,} with figures, earliest {min(v[0][0] for v in got) if got else '-'}) to "
          + os.path.relpath(OUT, T.ROOT))
    if T.FAILED:
        print("Some failed - run it again to fetch the rest.")


if __name__ == "__main__":
    main()
