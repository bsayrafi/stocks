#!/usr/bin/env python3
"""
build_reports_page.py - the GitHub Pages site with the reports of the last days, in four columns: jumps and higher
highs, SPY plan, Russell plan, setups (used by publish_page.yml, which the run_*.yml workflows call).

Adds this run's desktop reports to the site folder (which the workflow keeps between published runs), deletes the ones
made more than --days days ago and writes index.html, newest first. jumps.html, hhhl.html, hhskip.html, spy.html,
russell.html and pullbacks_small / _med / _large.html always open the newest report of that kind. If the site gets bigger than --max-mb
(GitHub allows 1 GB), the oldest reports go first.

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

# desktop reports only, not the _lite ones
JUMPS = re.compile(r"big_jumps_(\d{8})_\d{4}(?:_(hhhl|hhskip))?\.html")
OVERNIGHT = re.compile(r"overnight_(spy|r2000_picks)_\d{8}_\d{4}\.html")
PULLBACKS = re.compile(r"pullbacks_(Small|Med|Large)_\w+_\d\d_(up|down)\.html")
# the page's columns: (heading, {kind: link text}); <kind>.html always opens the newest report of that kind
COLUMNS = [
    ("Jumps and higher highs", {"jumps": "Big jumps", "hhhl": "HH + HL", "hhskip": "HH + HL, one miss allowed"}),
    ("SPY plan", {"spy": "SPY picks"}),
    ("Russell plan", {"russell": "Russell picks"}),
    ("Setups", {"pullbacks_small": "Pullbacks Small", "pullbacks_med": "Pullbacks Med", "pullbacks_large": "Pullbacks Large"}),
]
TITLES = {k: t for _, kinds in COLUMNS for k, t in kinds.items()}
CSS = ("body{font:15px/1.5 system-ui,sans-serif;max-width:80rem;margin:1.5rem auto;padding:0 1rem;background:#0f1115;color:#e6e6e6}"
       "h1{font-size:1.5rem;margin:0}a{color:#9cdcfe}small{color:#9aa4b2}"
       ".cols{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem;margin-top:1rem;align-items:start}"
       "@media(max-width:60rem){.cols{grid-template-columns:repeat(2,minmax(0,1fr))}}"
       "@media(max-width:34rem){.cols{grid-template-columns:minmax(0,1fr)}}"
       "section{background:#171a21;border:1px solid #262c39;border-radius:10px;padding:.8rem 1rem 1rem}"
       "h2{font-size:1.1rem;margin:0 0 .2rem}h3{font-size:.85rem;color:#9aa4b2;font-weight:600;margin:.9rem 0 .2rem;"
       "border-bottom:1px solid #2a2f3a}ul{list-style:none;margin:0;padding:0}li{margin:.35rem 0}li small{display:block}")


def kind_of(name):
    """(kind, day of the prices or None) of a report; ("down", None) for a pullbacks _down report; None = not a report."""
    m = JUMPS.fullmatch(name)
    if m:
        return m.group(2) or "jumps", dt.datetime.strptime(m.group(1), "%Y%m%d")
    m = OVERNIGHT.fullmatch(name)
    if m:
        return ("spy" if m.group(1) == "spy" else "russell"), None
    m = PULLBACKS.fullmatch(name)
    if m:
        return ("pullbacks_" + m.group(1).lower() if m.group(2) == "up" else "down"), None
    return None


def column(heading, kinds, rows, downs, tz):
    """One column: its reports by day, newest first."""
    out, day = [f"<section><h2>{heading}</h2>"], None
    for made, f, kind, prices in rows:
        if kind not in kinds:
            continue
        when = dt.datetime.fromtimestamp(made, ZoneInfo(tz))
        if when.date() != day:
            out.append(("</ul>" if day else "") + f"<h3>{when:%a %d %b %Y}</h3><ul>")
            day = when.date()
        down = f.replace("_up.html", "_down.html")
        note = f"prices of {prices:%a %d %b}" if prices else f'<a href="{html.escape(down)}">falling stocks</a>' if down in downs else ""
        out.append(f'<li>{when:%H:%M} <a href="{html.escape(f)}">{kinds[kind]}</a>' + (f"<small>{note}</small>" if note else "") + "</li>")
    out.append("</ul></section>" if day else "<p><small>No reports yet.</small></p></section>")
    return "\n".join(out)


def build(reports, site, days, tz="Asia/Hebron", now=None, max_mb=800):
    now = now or time.time()
    os.makedirs(site, exist_ok=True)
    for f in os.listdir(reports) if os.path.isdir(reports) else []:
        if kind_of(f):
            shutil.copy2(os.path.join(reports, f), os.path.join(site, f))     # copy2 keeps the time the report was made
    rows = []
    for f in os.listdir(site):
        got, path = kind_of(f), os.path.join(site, f)
        if not got:
            os.remove(path)                                                   # index and "newest" pages are rebuilt below
        elif now - os.path.getmtime(path) > days * 86400:
            os.remove(path)
        else:
            rows.append((os.path.getmtime(path), f, *got))
    rows.sort(key=lambda r: r[:2], reverse=True)
    size = {r[1]: os.path.getsize(os.path.join(site, r[1])) for r in rows}
    while rows and sum(size[r[1]] for r in rows) > max_mb * 1e6:
        print(f"  over {max_mb} MB: removed {rows[-1][1]}")
        os.remove(os.path.join(site, rows.pop()[1]))
    downs = {r[1] for r in rows if r[2] == "down"}
    rows = [r for r in rows if r[2] != "down"]                                # listed next to their _up report
    body = '<div class="cols">' + "\n".join(column(h, kinds, rows, downs, tz) for h, kinds in COLUMNS) + "</div>"
    head = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    with open(os.path.join(site, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(f"{head}<title>Stock reports</title><style>{CSS}</style><h1>Stock reports</h1>"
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
    ap.add_argument("--max-mb", type=int, default=800)
    a = ap.parse_args()
    print("\n".join(f"  {f}" for _, f, _, _ in build(a.reports, a.site, a.days, max_mb=a.max_mb)) or "no reports")
