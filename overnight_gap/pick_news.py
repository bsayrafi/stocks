#!/usr/bin/env python3
"""
pick_news.py - the "News check" section of the Russell 2000 side plan's report.

Top: what is on the market calendar in the next days (pick_calendar.py).
For each stock to buy: its own calendar, headlines of the last days (Finnhub + Alpaca), SEC filings of the last days, and a CHECK FIRST box
with anything that looks like a scheduled event (trial results, medical meeting, FDA date, earnings) or a share sale / deal.
It is a reminder to read, found by keywords. It never changes the picks, and an empty box does not prove there is nothing.

  python overnight_gap/pick_news.py NKTR ANF      # look up some tickers
"""
import datetime as dt
import html as _h
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import needs_money as nm  # noqa: E402
import pick_calendar as pc  # noqa: E402

NY = ZoneInfo("America/New_York")
SHOW_DAYS, FLAG_DAYS, FILING_DAYS, MAX_SHOW, MAX_FLAGS = 3, 30, 5, 8, 6
HEALTH_NAMES = {"HIMS", "NNOX"}               # health companies that SEC lists under another industry
SOON = r"\b(?:to (?:present|report|announce|host|release|unveil|showcase|participate)|will (?:present|report|announce|host|release)|upcoming|scheduled|ahead of|preview|late-breaking)\b"
MEETING = r"\b(?:ASCO|ESMO|ASH|AACR|SITC|SABCS|EASL|EHA|AHA|ACC|ADA|AAN|ASGCT|EULAR|J\.?P\.? ?Morgan Healthcare|(?:annual|scientific) (?:meeting|congress|sessions)|medical (?:meeting|congress|conference))\b"
TRIAL = r"(?:top-?line|interim (?:data|results|analysis)|clinical (?:data|results|trial)|phase (?:1|2|3|I{1,3})\w*\b|trial (?:data|results|readout)|data (?:readout|presentation)|late-breaking)"
FDA = r"(?:PDUFA|advisory committee|adcom\b|FDA (?:decision|approval|date|review|action)|complete response letter)"
# (label, pattern, health stocks only, only this many days back)
RULES = [
    ("Medical meeting", re.compile(MEETING), True, 30),
    ("Trial results", re.compile(TRIAL, re.I), True, 30),
    ("FDA", re.compile(FDA, re.I), True, 30),
    ("Earnings date", re.compile(r"(?:" + SOON + r".{0,60}\b(?:earnings|quarter(?:ly)?|results)\b|\bearnings (?:preview|date|call)\b)", re.I), False, 14),
    ("Share sale", re.compile(r"\b(?:(?:public|stock|share|secondary|registered direct|equity|notes?) offering|prices? (?:\$\S+ )?.{0,30}offering|private placement|at-the-market|convertible (?:senior )?notes)\b", re.I), False, 7),
    ("Deal", re.compile(r"\b(?:to acquire|to be acquired|acquisition of|merger|takeover|buyout|strategic alternatives|terminat\w+ .{0,30}(?:agreement|partnership|collaboration))\b", re.I), False, 7),
]
ITEMS = {"1.01": "new agreement", "1.02": "agreement ended", "2.02": "results", "3.01": "listing notice", "3.02": "share sale",
         "5.02": "management change", "7.01": "company update", "8.01": "other news"}
FORMS = {"424B5": "share offering", "424B4": "share offering", "424B3": "prospectus", "S-3": "can sell new shares", "S-3ASR": "can sell new shares",
         "10-Q": "quarterly report", "10-K": "annual report", "4": "insider trade", "144": "insider plans to sell"}


def finnhub_news(t, today):
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        raise RuntimeError("no FINNHUB_API_KEY")
    r = requests.get("https://finnhub.io/api/v1/company-news", timeout=20, headers={"X-Finnhub-Token": key},
                     params={"symbol": t.replace("-", "."), "from": str(today - dt.timedelta(days=FLAG_DAYS)), "to": str(today)})
    r.raise_for_status()
    return [dict(time=dt.datetime.fromtimestamp(x["datetime"], NY), title=x.get("headline") or "", text=x.get("summary") or "",
                 url=x.get("url") or "", source=x.get("source") or "Finnhub") for x in r.json() if x.get("datetime")]


def alpaca_news(t, today):
    h = {"APCA-API-KEY-ID": os.environ.get("APCA_API_KEY_ID", ""), "APCA-API-SECRET-KEY": os.environ.get("APCA_API_SECRET_KEY", "")}
    r = requests.get("https://data.alpaca.markets/v1beta1/news", headers=h, timeout=20,
                     params={"symbols": t.replace("-", "."), "start": f"{today - dt.timedelta(days=FLAG_DAYS)}T00:00:00Z",
                             "limit": 50, "sort": "desc"})
    r.raise_for_status()
    return [dict(time=dt.datetime.fromisoformat(x["created_at"].replace("Z", "+00:00")).astimezone(NY),
                 title=_h.unescape(x.get("headline") or ""), text=_h.unescape(x.get("summary") or ""), url=x.get("url") or "",
                 source=(x.get("source") or "Alpaca").title())
            for x in r.json().get("news", []) if len(x.get("symbols") or []) <= 8]          # no "50 stocks moving" lists


def sec_info(t, today):
    cik = nm.cik_of(t)
    if cik is None:
        raise RuntimeError("not found on SEC.gov")
    js = nm._get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
    if js is None:
        raise RuntimeError("no filings page on SEC.gov")
    f, out = js["filings"]["recent"], []
    for i, form in enumerate(f["form"]):
        if f["filingDate"][i] < str(today - dt.timedelta(days=FILING_DAYS)):
            continue
        when = dt.datetime.fromisoformat(f["acceptanceDateTime"][i].replace("Z", "+00:00")).astimezone(NY)
        what = ", ".join(ITEMS[x] for x in (f["items"][i] or "").split(",") if x in ITEMS) or FORMS.get(form.replace("/A", ""), "")
        doc = f["accessionNumber"][i].replace("-", "") + "/" + (f["primaryDocument"][i] or "")
        out.append(dict(time=when, form=form, what=what, url=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{doc}"))
    return dict(name=js.get("name") or t, health=t in HEALTH_NAMES or is_health(js.get("sic")), filings=out, cik=int(cik))


def is_health(sic):
    s = int(sic or 0)
    return 2833 <= s <= 2836 or 3841 <= s <= 3851 or 8000 <= s <= 8099 or s in (8731, 8734)


def flags_of(news, health, now):
    """health: True / False / None (unknown: medical words are checked too)."""
    out = []
    for x in news:
        txt = x["title"] + " . " + x["text"][:400]
        for label, pat, medical, days in RULES:
            if (not medical or health is not False) and (now - x["time"]).days < days and pat.search(txt):
                out.append(dict(x, label=label, soon=bool(re.search(SOON, txt, re.I))))
                break
    return sorted(out, key=lambda x: (not x["soon"], -x["time"].timestamp()))[:MAX_FLAGS]


def lookup(t, now):
    today, errors, news = now.date(), [], []
    sec = dict(name=t, health=None, filings=[], cik=None)
    for name, fn in (("Finnhub", finnhub_news), ("Alpaca", alpaca_news)):
        try:
            news += fn(t, today)
        except Exception as e:                                # never print the exception text: it can hold the request address
            errors.append(f"{name} news ({type(e).__name__})")
    try:
        sec = sec_info(t, today)
    except Exception as e:
        errors.append(f"SEC filings ({type(e).__name__})")
    seen, uniq = set(), []
    for x in sorted(news, key=lambda x: x["time"], reverse=True):
        k = re.sub(r"\W+", "", x["title"].lower())[:70]
        if k and k not in seen and x["time"] <= now + dt.timedelta(minutes=5):
            seen.add(k)
            uniq.append(x)
    events, next_earnings, err = pc.stock_events(t, today, uniq)
    errors += err
    return dict(sec, ticker=t, errors=errors, events=events, next_earnings=next_earnings, news=uniq, no_news=sum(" news (" in e for e in errors) == 2,
                recent=[x for x in uniq if (now - x["time"]).total_seconds() < SHOW_DAYS * 86400],
                flags=flags_of(uniq, sec["health"], now))


def lookup_all(tickers, now):
    with ThreadPoolExecutor(max_workers=3) as ex:
        return list(ex.map(lambda t: lookup(t, now), tickers))


# ---------------------------------------------------------------------------- output
def _link(url, text):
    text = _h.escape(text)
    return (f'<a href="{_h.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer" style="color:#9cdcfe">{text}</a>'
            if re.match(r"https?://", url) else text)


def _li(x, text, tail=""):
    return (f'<li style="margin:5px 0"><span style="color:#9aa4b2">{x["time"]:%a %d %b %H:%M}</span> {text}'
            + (f' <span style="color:#9aa4b2">{_h.escape(tail)}</span>' if tail else "") + "</li>")


def _events(evs):
    return ('<ul style="margin:4px 0 10px;padding-left:18px">' + "".join(
        f'<li style="margin:5px 0"><b>{x["day"]:%a %d %b}</b> {_link(x["url"], x["what"])}'
        + (f' <span style="color:#9aa4b2">({_h.escape(x["note"])})</span>' if x["note"] else "")
        + (' <b style="color:#e74c3c">BEFORE YOU SELL</b>' if x["hold"] else "") + "</li>" for x in evs) + "</ul>")


def html_section(infos, today):
    ul = '<ul style="margin:4px 0 10px;padding-left:18px">'
    market = pc.market_events(today)
    cal = (f"<b>Market calendar, next {pc.DAYS} days</b>"
           + (_events(market) if market else '<p style="margin:4px 0 10px;color:#9aa4b2">No holiday, Fed decision, jobs or inflation report.</p>'))
    body = "" if infos else '<p>Nothing to buy tonight, so no news was looked up.</p>'
    for r in infos:
        body += f'<div style="border-top:1px solid #2a2f3a;padding-top:10px;margin-top:10px"><h3 style="margin:0 0 6px">{_h.escape(r["ticker"])} - {_h.escape(r["name"])}</h3>'
        if r["health"]:
            body += ('<p style="margin:4px 0;color:#f1c40f"><b>Health stock:</b> are trial results, an FDA date or a medical meeting due before the '
                     'next open? If yes, consider skipping it.</p>')
        if r["errors"]:
            body += f'<p style="margin:4px 0;color:#e74c3c"><b>Could not load:</b> {_h.escape(", ".join(r["errors"]))}. Please check by hand.</p>'
        body += f"<b>On the calendar, next {pc.DAYS} days</b>" + (
            _events(r["events"]) if r["events"] else '<p style="margin:4px 0;color:#9aa4b2">Nothing found.</p>')
        if r["next_earnings"]:
            body += f'<p style="margin:4px 0 10px;color:#9aa4b2">{_h.escape(r["next_earnings"])}</p>'
        if r["flags"]:
            body += (f'<div style="border-left:3px solid #f1c40f;padding-left:10px"><b>CHECK FIRST</b>{ul}'
                     + "".join(_li(x, f'<b>{x["label"]}{" - may be coming up" if x["soon"] else ""}:</b> ' + _link(x["url"], x["title"]), x["source"])
                               for x in r["flags"]) + "</ul></div>")
        elif not r["no_news"]:
            body += '<p style="margin:4px 0;color:#9aa4b2">No warning words found in the headlines.</p>'
        flagged = {x["title"] for x in r["flags"]}
        rest = [x for x in r["recent"] if x["title"] not in flagged]
        if not r["no_news"]:
            body += f"<b>{'Other headlines' if flagged else 'Headlines'}, last {SHOW_DAYS} days</b>" + (
                ul + "".join(_li(x, _link(x["url"], x["title"]), x["source"]) for x in rest[:MAX_SHOW]) + "</ul>"
                + (f'<p style="color:#9aa4b2;margin:0 0 8px">and {len(rest) - MAX_SHOW} more</p>' if len(rest) > MAX_SHOW else "")
                if rest else '<p style="margin:4px 0 10px;color:#9aa4b2">None.</p>')
        if r["cik"]:
            body += f"<b>SEC filings, last {FILING_DAYS} days</b>" + (
                ul + "".join(_li(x, _link(x["url"], x["form"]), x["what"]) for x in r["filings"][:MAX_SHOW]) + "</ul>"
                if r["filings"] else '<p style="margin:4px 0 10px;color:#9aa4b2">None.</p>')
        words = '(presentation OR "trial results" OR FDA OR conference)' if r["health"] else "stock"
        links = [_link("https://news.google.com/search?q=" + quote_plus(f'"{r["name"]}" {words}'), "Search Google News")]
        if r["cik"]:
            links.append(_link(f'https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={r["cik"]}', "All SEC filings"))
        body += f'<p style="margin:4px 0">{" | ".join(links)}</p></div>'
    return ('<section class="card" id="news-check"><h2>News and calendar - tonight\'s buys</h2>'
            '<p style="color:#9aa4b2;margin:4px 0">Times are New York. "Check first" is found by keywords: it can miss things or flag old '
            f'news, and it does not change the picks.</p>{cal}{body}</section>')


def text_lines(infos, today):
    out = [f"Calendar {x['day']:%a %d %b}: {x['what']}{' - BEFORE YOU SELL' if x['hold'] else ''}" for x in pc.market_events(today)]
    for r in infos:
        head = f"{r['ticker']}{' (health stock)' if r['health'] else ''}: "
        if r["errors"]:
            out.append(head + "COULD NOT LOAD " + ", ".join(r["errors"]))
        out += [head + f"CALENDAR {x['day']:%a %d %b}: {x['what'][:110]}{' - BEFORE YOU SELL' if x['hold'] else ''}" for x in r["events"]]
        out += [head + f"CHECK {x['label']}{' (may be coming up)' if x['soon'] else ''}: {x['time']:%d %b} {x['title'][:110]}" for x in r["flags"][:3]]
        if not r["flags"] and not r["errors"]:
            out.append(head + f"no warning words, {len(r['recent'])} headlines in {SHOW_DAYS} days")
    return out


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(HERE), ".env"))
    except ImportError:
        pass
    now = dt.datetime.now(NY)
    print("\n".join(text_lines(lookup_all([x.upper() for x in sys.argv[1:]], now), now.date())))
