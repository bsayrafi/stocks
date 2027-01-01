#!/usr/bin/env python3
"""
build_reports_page.py - the GitHub Pages site with the reports of the last days, in four columns: jumps and higher
highs, SPY plan, Russell plan, setups (used by publish_page.yml, which the run_*.yml workflows call).

Adds this run's desktop reports to the site folder (which the workflow keeps between published runs), deletes the ones
made more than --days days ago and writes index.html, newest first. jumps.html, hhhl.html, hhskip.html, spy.html,
russell.html and pullbacks_small / _med / _large.html always open the newest report of that kind. If the site gets bigger than --max-mb
(GitHub allows 1 GB), the oldest reports go first.

An HH + HL + skip report can have a second page with only its daily charts (<report>_charts.html). It gets its own link below the
report's, and is copied and deleted together with the report.

  python tools/build_reports_page.py --reports reports --site site --days 7
  python tools/build_reports_page.py --delete "big_jumps_20261230_0820.html overnight_spy_20261230_1535.html"

Deleting: the page's "Select to delete" makes the list of names, and the workflow delete_reports.yml runs --delete with it. The page
itself cannot delete anything: it is public, so the deleting is done on GitHub, where only the owner can start a workflow.
"""
import argparse
import datetime as dt
import html
import os
import re
import shutil
import time
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
# desktop reports only: not the _lite ones, and not the pullbacks _down ones
JUMPS = re.compile(r"big_jumps_\d{8}_\d{4}(?:_(hhhl|hhskip))?\.html")
OVERNIGHT = re.compile(r"overnight_(spy|r2000_picks)_\d{8}_\d{4}\.html")
PULLBACKS = re.compile(r"pullbacks_(Small|Med|Large)_\w+_\d\d_up\.html")
CHARTS = re.compile(r"(big_jumps_\d{8}_\d{4}_hhskip)_charts\.html")      # the charts page of a report: not a report itself
# the page's columns: (heading, {kind: link text}); <kind>.html always opens the newest report of that kind
COLUMNS = [
    ("Jumps and HH + HL", {"jumps": "Big jumps", "hhhl": "HH + HL", "hhskip": "HH + HL + skip"}),
    ("SPY plan", {"spy": "SPY Picks"}),
    ("Russell plan", {"russell": "Russell Picks"}),
    ("Setups", {"pullbacks_small": "Pullbacks Small", "pullbacks_med": "Pullbacks Med", "pullbacks_large": "Pullbacks Large"}),
]
TITLES = {k: t for _, kinds in COLUMNS for k, t in kinds.items()}
CSS = ("body{font:15px/1.5 system-ui,sans-serif;max-width:92rem;margin:1.5rem auto;padding:0 1rem;background:#0f1115;color:#e6e6e6}"
       "h1{font-size:1.5rem;margin:0}a{color:#9cdcfe}small{color:#9aa4b2}"
       ".cols{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem;margin-top:1rem;align-items:start}"
       "@media(max-width:60rem){.cols{grid-template-columns:repeat(2,minmax(0,1fr))}}"
       "@media(max-width:34rem){.cols{grid-template-columns:minmax(0,1fr)}}"
       "section{background:#171a21;border:1px solid #262c39;border-radius:10px;padding:.8rem 1rem 1rem}"
       "h2{font-size:1.1rem;margin:0 0 .2rem}h3{font-size:.85rem;color:#9aa4b2;font-weight:600;margin:.9rem 0 .2rem;"
       "border-bottom:1px solid #2a2f3a}input[type=checkbox]{display:none;margin:0 .4rem 0 0;vertical-align:-1px}"
       ".pick input[type=checkbox]{display:inline-block}#del{display:none}.pick #del{display:inline-block}"
       "button{font:inherit;font-size:.85rem;color:#e6e6e6;background:#262c39;border:1px solid #3a4560;border-radius:6px;"
       "padding:.25rem .7rem;cursor:pointer;margin-right:.4rem}button:disabled{opacity:.45;cursor:default}#del:enabled{background:#7a2620;border-color:#e74c3c}"
       "#how{background:#171a21;border:1px solid #e74c3c;border-radius:10px;padding:.7rem 1rem;margin-top:.8rem}#how ol{margin:.3rem 0;padding-left:1.3rem}"
       "textarea{width:100%;box-sizing:border-box;background:#0f1115;color:#9aa4b2;border:1px solid #262c39;border-radius:6px;font:12px ui-monospace,monospace}"
       "ul{list-style:none;margin:0;padding:0}li{margin:.35rem 0}li small{white-space:nowrap;font-size:.75rem}"
       ".sub{padding-left:2.7rem;font-size:.9rem}")


# "Select to delete": tick reports (or a whole day), copy their names, open the workflow on GitHub
SCRIPT = """<script>(function(){
var b=document.body,q=function(s){return document.querySelector(s)},all=function(s){return [].slice.call(document.querySelectorAll(s))};
function names(){return all('li input:checked').map(function(i){return i.value})}
function show(){var n=names();q('#del').disabled=!n.length;q('#del').textContent='Delete selected ('+n.length+')';q('#how').hidden=true;
all('h3 input').forEach(function(d){var k=[].slice.call(d.closest('h3').nextElementSibling.querySelectorAll('input'));
var c=k.filter(function(i){return i.checked}).length;d.checked=c===k.length;d.indeterminate=c>0&&c<k.length})}
q('#sel').onclick=function(){var on=b.classList.toggle('pick');this.textContent=on?'Cancel':'Select to delete';
if(!on)all('input[type=checkbox]').forEach(function(i){i.checked=false});show()};
document.addEventListener('change',function(e){var h=e.target.closest('h3');
if(h)[].slice.call(h.nextElementSibling.querySelectorAll('input')).forEach(function(i){i.checked=e.target.checked});show()});
q('#del').onclick=function(){var t=names().join(' '),x=q('#names');x.value=t;q('#how').hidden=false;
var ok=function(m){q('#copied').textContent=m};
if(navigator.clipboard)navigator.clipboard.writeText(t).then(function(){ok('The names are copied.')},function(){x.select();ok('Copy the names below.')});
else{x.select();ok('Copy the names below.')}};
})();</script>"""


def kind_of(name):
    """Kind of a report; None = not shown on the page."""
    m = JUMPS.fullmatch(name)
    if m:
        return m.group(1) or "jumps"
    m = OVERNIGHT.fullmatch(name)
    if m:
        return "spy" if m.group(1) == "spy" else "russell"
    m = PULLBACKS.fullmatch(name)
    if m:
        return "pullbacks_" + m.group(1).lower()
    return None


def charts_of(name):
    """File name of a report's charts page (it may not exist)."""
    return name[:-len(".html")] + "_charts.html"


def column(heading, kinds, rows, tz, charts=()):
    """One column: its reports by day, newest first. charts = the charts pages that exist."""
    out, day = [f"<section><h2>{heading}</h2>"], None
    for made, f, kind in rows:
        if kind not in kinds:
            continue
        when = dt.datetime.fromtimestamp(made, ZoneInfo(tz))
        if when.date() != day:
            out.append(("</ul>" if day else "") + f'<h3><label><input type="checkbox" aria-label="whole day">{when:%a %d %b %Y}</label></h3><ul>')
            day = when.date()
        sub = f'<div class="sub"><a href="{html.escape(charts_of(f))}">Daily charts</a></div>' if charts_of(f) in charts else ""
        out.append(f'<li><input type="checkbox" value="{html.escape(f)}" aria-label="select">{when:%H:%M} <a href="{html.escape(f)}">{kinds[kind]}</a> <small>[{dt.datetime.fromtimestamp(made, NY):%H:%M} NY]</small>{sub}</li>')
    out.append("</ul></section>" if day else "<p><small>No reports yet.</small></p></section>")
    return "\n".join(out)


def add_index_link(path, repo):
    """Put the "Index Page" link at the top right of a report made before the reports had it themselves (1 Jan 2027).
    The file keeps its time, because the page lists and removes reports by it."""
    with open(path, "rb") as fh:
        page = fh.read()
    body = re.search(rb"<body[^>]*>", page)
    if b'class="index-link"' in page or not body:
        return False
    owner, name = repo.split("/")
    link = (f'<a class="index-link" href="https://{owner}.github.io/{name}/" style="float:right;margin:0 0 8px 16px;padding:5px 12px;'
            'border:1px solid #3a4560;border-radius:6px;color:#9cdcfe;font-size:13px;text-decoration:none;white-space:nowrap">Index Page</a>')
    times = os.stat(path)
    with open(path, "wb") as fh:
        fh.write(page[:body.end()] + link.encode() + page[body.end():])
    os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
    return True


def delete(site, names):
    """Remove the named reports from the site folder. Only report names are accepted, so nothing else can be removed."""
    for f in dict.fromkeys(names):
        if not kind_of(f):
            print(f"  not a report name, ignored: {f}")
        elif os.path.exists(os.path.join(site, f)):
            os.remove(os.path.join(site, f))
            print(f"  deleted: {f}")
        else:
            print(f"  already gone: {f}")


def build(reports, site, days, tz="Asia/Hebron", now=None, max_mb=800, repo="bsayrafi/stocks"):
    now = now or time.time()
    os.makedirs(site, exist_ok=True)
    for f in os.listdir(reports) if os.path.isdir(reports) else []:
        if kind_of(f) or CHARTS.fullmatch(f):
            shutil.copy2(os.path.join(reports, f), os.path.join(site, f))     # copy2 keeps the time the report was made
    rows = []
    for f in os.listdir(site):
        got, path = kind_of(f), os.path.join(site, f)
        if CHARTS.fullmatch(f):
            continue                                                          # stays or goes with its report, see below
        if not got:
            os.remove(path)                                                   # index and "newest" pages are rebuilt below
        elif now - os.path.getmtime(path) > days * 86400:
            os.remove(path)
        else:
            rows.append((os.path.getmtime(path), f, got))
    rows.sort(key=lambda r: r[:2], reverse=True)
    charts = {f for f in os.listdir(site) if CHARTS.fullmatch(f)}
    for f in charts - {charts_of(r[1]) for r in rows}:                        # its report was deleted or is too old
        os.remove(os.path.join(site, f))
    charts &= {charts_of(r[1]) for r in rows}
    size = {r[1]: sum(os.path.getsize(os.path.join(site, f)) for f in (r[1], charts_of(r[1])) if f == r[1] or f in charts) for r in rows}
    while rows and sum(size[r[1]] for r in rows) > max_mb * 1e6:
        print(f"  over {max_mb} MB: removed {rows[-1][1]}")
        gone = rows.pop()[1]
        os.remove(os.path.join(site, gone))
        if charts_of(gone) in charts:
            os.remove(os.path.join(site, charts_of(gone)))
            charts.remove(charts_of(gone))
    added = sum(add_index_link(os.path.join(site, r[1]), repo) for r in rows)
    if added:
        print(f"  Index Page link added to {added} older report(s)")
    body = '<div class="cols">' + "\n".join(column(h, kinds, rows, tz, charts) for h, kinds in COLUMNS) + "</div>"
    head = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    with open(os.path.join(site, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(f"{head}<title>Stock reports</title><style>{CSS}</style><h1>Stock reports</h1>"
                 f"<p><small>The last {days} days, newest first. Times on the left are Palestine time.</small></p>"
                 '<button id="sel" type="button">Select to delete</button><button id="del" type="button" disabled>Delete selected (0)</button>'
                 '<div id="how" hidden><b id="copied"></b><ol>'
                 f'<li>Open <a href="https://github.com/{repo}/actions/workflows/delete_reports.yml" target="_blank" rel="noopener">Delete Reports on GitHub</a></li>'
                 "<li>Click <b>Run workflow</b>, paste the names, click the green <b>Run workflow</b></li></ol>"
                 f'<textarea id="names" rows="2" readonly></textarea></div>\n{body}{SCRIPT}</html>')
    for kind in TITLES:
        newest = next((f for _, f, k in rows if k == kind), None)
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
    ap.add_argument("--delete", default="", help="names of reports to remove from the site, separated by spaces or commas")
    a = ap.parse_args()
    if a.delete.strip():
        if not os.path.exists(os.path.join(a.site, "index.html")):       # the saved history is gone: do not publish an empty page
            raise SystemExit("The saved page was not found, so nothing was deleted. Publish a report first, then try again.")
        delete(a.site, re.split(r"[\s,]+", a.delete.strip()))
    print("\n".join(f"  {f}" for _, f, _ in build(a.reports, a.site, a.days, max_mb=a.max_mb,
                                                       repo=os.environ.get("GITHUB_REPOSITORY", "bsayrafi/stocks"))) or "no reports")
