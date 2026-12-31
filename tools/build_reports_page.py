#!/usr/bin/env python3
"""
build_reports_page.py - the GitHub Pages site with the screener reports of the last days (used by run_screener.yml).

Adds this run's desktop reports to the site folder (which the workflow keeps between published runs), deletes the ones
made more than --days days ago and writes index.html, newest first. jumps.html, hhhl.html and hhskip.html always open the
newest report of that kind.

  python tools/build_reports_page.py --reports reports --site site --days 7
"""
import argparse
import datetime as dt
import html
import os
import re
import shutil
import time
from zoneinfo import ZoneInfo

NAME = re.compile(r"big_jumps_(\d{8})_\d{4}(?:_(hhhl|hhskip))?\.html")       # desktop reports only, not _lite
TITLES = {"jumps": "Big jumps", "hhhl": "Higher highs + higher lows", "hhskip": "Higher highs + higher lows, one missed day allowed"}
CSS = ("body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;background:#0f1115;color:#e6e6e6}"
       "a{color:#9cdcfe}h2{font-size:1.05rem;margin:1.6rem 0 .3rem;border-bottom:1px solid #2a2f3a}li{margin:.35rem 0}"
       "small{color:#9aa4b2}")


def build(reports, site, days, tz="Asia/Hebron", now=None):
    now = now or time.time()
    os.makedirs(site, exist_ok=True)
    for f in os.listdir(reports) if os.path.isdir(reports) else []:
        if NAME.fullmatch(f):
            shutil.copy2(os.path.join(reports, f), os.path.join(site, f))     # copy2 keeps the time the report was made
    rows = []
    for f in os.listdir(site):
        m, path = NAME.fullmatch(f), os.path.join(site, f)
        if not m:
            os.remove(path)                                                   # index and "newest" pages are rebuilt below
        elif now - os.path.getmtime(path) > days * 86400:
            os.remove(path)
        else:
            rows.append((os.path.getmtime(path), f, m.group(2) or "jumps", dt.datetime.strptime(m.group(1), "%Y%m%d")))
    rows.sort(reverse=True)
    out, day = [], None
    for made, f, kind, prices in rows:
        when = dt.datetime.fromtimestamp(made, ZoneInfo(tz))
        if when.date() != day:
            out.append(("</ul>" if day else "") + f"<h2>{when:%A %d %B %Y}</h2><ul>")
            day = when.date()
        out.append(f'<li>{when:%H:%M} <a href="{html.escape(f)}">{TITLES[kind]}</a> <small>prices of {prices:%a %d %b}</small></li>')
    body = "\n".join(out) + "</ul>" if rows else "<p>No reports yet.</p>"
    head = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    with open(os.path.join(site, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(f"{head}<title>Screener reports</title><style>{CSS}</style><h1>Screener reports</h1>"
                 f"<p><small>The last {days} days, newest first. Times are Palestine time.</small></p>\n{body}</html>")
    for kind in TITLES:
        newest = next((f for _, f, k, _ in rows if k == kind), None)
        if newest:
            with open(os.path.join(site, f"{kind}.html"), "w", encoding="utf-8") as fh:
                fh.write(f'{head}<meta http-equiv="refresh" content="0;url={newest}"><a href="{newest}">{TITLES[kind]}</a></html>')
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--site", default="site")
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    print("\n".join(f"  {f}" for _, f, _, _ in build(a.reports, a.site, a.days)) or "no reports")
