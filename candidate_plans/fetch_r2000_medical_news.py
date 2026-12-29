#!/usr/bin/env python3
"""
candidate_plans/fetch_r2000_medical_news.py - what health companies had announced BEFORE each possible trade of the
Russell 2000 overnight test, to find scheduled result dates (medical meetings, trial data calls, FDA dates).

For each health stock that could have been bought (cache/overnight_r2000/medical_candidates.csv) it downloads
  - its 8-K filings of the 60 days before, with the press releases attached (SEC; list in medical_filings.csv)
  - the news about it of the 60 days before, up to 15:45 that day (Alpaca)
Needs SEC_USER_AGENT and the Alpaca keys in .env. About 5-10 minutes; stop with Ctrl+C and rerun to resume.
  python candidate_plans/fetch_r2000_medical_news.py
Output: cache/overnight_r2000/medical_text.pkl  {"sec": {accession: text}, "news": {(day, key): [(created, headline, summary, text)]}}
"""
import html
import os
import re
import sys

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_overnight_russell2000_test as T  # noqa: E402

OUT = os.path.join(T.CACHE, "medical_text.pkl")
MAX_BYTES = 1_500_000                                         # the announcement comes first; pictures and tables after it
SKIP = re.compile(r"<TYPE>(?:GRAPHIC|ZIP|EXCEL|PDF|XML|EX-101)", re.I)


def plain(raw):
    """Text of the 8-K and its EX-99 press releases from the full submission file."""
    out = []
    for doc in raw.split("<DOCUMENT>")[1:]:
        kind = re.search(r"<TYPE>([^\s<]+)", doc)
        if SKIP.search(doc[:200]) or not kind or not kind[1].upper().startswith(("8-K", "EX-99")):
            continue
        body = doc.split("<TEXT>", 1)[-1]
        body = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", " ", body)
        body = re.sub(r"(?i)</(?:p|div|tr|li|h\d)>|<br\s*/?>", "\n", body)
        body = html.unescape(re.sub(r"<[^>]+>", " ", body)).replace("\xa0", " ")
        out.append(kind[1] + "\n" + re.sub(r"\s*\n\s*", "\n", re.sub(r"[ \t]+", " ", body)).strip()[:60000])
    return "\n\n".join(out)


def main():
    import ah_exit
    hdr = ah_exit.headers()                                   # loads .env; Alpaca keys
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit('Add SEC_USER_AGENT="Your Name you@example.com" to .env')
    C = pd.read_csv(os.path.join(T.CACHE, "medical_candidates.csv"), dtype=str)
    F = pd.read_csv(os.path.join(T.CACHE, "medical_filings.csv"), dtype=str)
    cache = pd.read_pickle(OUT) if os.path.exists(OUT) else {"sec": {}, "news": {}}

    def filing(job):
        cik, acc = job
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}.txt"
        for k in range(5):
            T.SEC.wait()
            try:
                with requests.get(url, headers={"User-Agent": ua}, timeout=60, stream=True) as r:
                    if r.status_code == 404:
                        return ""
                    r.raise_for_status()
                    buf = b""
                    for chunk in r.iter_content(65536):
                        buf += chunk
                        if len(buf) > MAX_BYTES:
                            break
                return plain(buf.decode("utf-8", "replace"))
            except requests.RequestException:
                if k == 4:
                    raise

    def news(job):
        day, key = job
        t1 = (pd.Timestamp(day) + pd.Timedelta(hours=15, minutes=45)).tz_localize(T.NY)
        q = {"symbols": key.split("#")[0], "start": (t1 - pd.Timedelta(days=60)).isoformat(), "end": t1.isoformat(),
             "limit": 50, "sort": "desc", "include_content": "true"}
        out = []
        for _ in range(6):
            r = T.http("https://data.alpaca.markets/v1beta1/news", T.ALP, params=q, headers=hdr)
            r.raise_for_status()
            js = r.json()
            for x in js.get("news") or []:
                if len(x.get("symbols") or []) <= 8:
                    txt = html.unescape(re.sub(r"<[^>]+>", " ", x.get("content") or ""))
                    out.append((x["created_at"], html.unescape(x.get("headline") or ""), html.unescape(x.get("summary") or ""),
                                re.sub(r"\s+", " ", txt)[:20000]))
            if not js.get("next_page_token"):
                break
            q["page_token"] = js["next_page_token"]
        return out

    def keep(part):
        def done(job, v, n):
            cache[part][job if part == "news" else job[1]] = v
            if n % 100 == 0:
                T.save(cache, OUT)
        return done
    jobs1 = [(c, a) for c, a in zip(F["cik"], F["accession"]) if a not in cache["sec"]]
    jobs2 = [(d, k) for d, k in zip(C["day"], C["key"]) if (d, k) not in cache["news"]]
    print(f"{len(jobs1):,} filings and {len(jobs2):,} news searches still to download")
    try:
        T.parallel(jobs1, filing, "Company announcements from the SEC", keep("sec"), every=50)
        T.save(cache, OUT)
        T.parallel(jobs2, news, "News from Alpaca", keep("news"), every=50)
    finally:
        T.save(cache, OUT)
    n = sum(bool(v) for v in cache["news"].values())
    print(f"Saved {len(cache['sec']):,} of {len(F):,} filings and {len(cache['news']):,} of {len(C):,} news searches ({n:,} with news) to "
          + os.path.relpath(OUT, T.ROOT))
    if T.FAILED:
        print("Some failed - run it again to fetch the rest.")


if __name__ == "__main__":
    main()
