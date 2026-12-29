#!/usr/bin/env python3
"""
pick_calendar.py - what is scheduled in the next days, for the "News check" of the Russell 2000 side plan's report.

Market : holidays and early closes (NYSE), Fed decisions, jobs report, CPI, PPI (BLS), big medical meetings (health stocks).
         The 2027 lists below were checked on 2026-12-28; ADD THE 2028 DATES in December 2027 (the report warns when they run out).
Stock  : earnings (Finnhub + Yahoo), dividends, splits and mergers (Alpaca, Yahoo), and dates written in recent headlines.
An event is marked "BEFORE YOU SELL" when it falls between tonight's close and the next open. Information only.
"""
import datetime as dt
import os
import re
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import event_calendar as ec  # noqa: E402

DAYS = 7
D = dt.date.fromisoformat
HOLIDAYS = {D(k): v for k, v in {
    "2026-12-25": "Christmas", "2027-01-01": "New Year's Day", "2027-01-18": "Martin Luther King Day",
    "2027-02-15": "Washington's Birthday", "2027-03-26": "Good Friday", "2027-05-31": "Memorial Day", "2027-06-18": "Juneteenth",
    "2027-07-05": "Independence Day", "2027-09-06": "Labor Day", "2027-11-25": "Thanksgiving", "2027-12-24": "Christmas"}.items()}
EARLY_CLOSE = {D("2027-11-26")}
LISTS_END = D("2027-12-31")
JOBS = ec.JOBS | ec._dates("""2027-01-08 2027-02-05 2027-03-05 2027-04-02 2027-05-07 2027-06-04 2027-07-02 2027-08-06 2027-09-03 2027-10-08
2027-11-05 2027-12-03""")
CPI = ec.CPI | ec._dates("""2027-01-13 2027-02-11 2027-03-10 2027-04-13 2027-05-12 2027-06-10 2027-07-14 2027-08-11 2027-09-14 2027-10-14
2027-11-10 2027-12-10""")
PPI = ec._dates("""2027-01-14 2027-02-12 2027-03-12 2027-04-14 2027-05-13 2027-06-11 2027-07-15 2027-08-10 2027-09-10 2027-10-15
2027-11-12 2027-12-15""")
MEETINGS = [(D(a), D(b), n) for a, b, n in (
    ("2027-01-11", "2027-01-14", "J.P. Morgan Healthcare Conference"), ("2027-04-02", "2027-04-07", "AACR (cancer research)"),
    ("2027-04-10", "2027-04-12", "ACC (heart)"), ("2027-06-04", "2027-06-08", "ASCO (cancer)"), ("2027-06-16", "2027-06-19", "EASL (liver)"),
    ("2027-06-18", "2027-06-21", "ADA (diabetes)"), ("2027-09-17", "2027-09-21", "ESMO (cancer)"),
    ("2027-11-03", "2027-11-07", "SITC (cancer immunotherapy)"), ("2027-11-05", "2027-11-08", "AHA (heart)"),
    ("2027-12-04", "2027-12-07", "ASH (blood diseases)"), ("2027-12-07", "2027-12-10", "SABCS (breast cancer)"))]


def next_open_day(d):
    n = d + dt.timedelta(days=1)
    while n.weekday() >= 5 or n in HOLIDAYS:
        n += dt.timedelta(days=1)
    return n


def ev(day, what, hold=False, url="", note=""):
    return dict(day=day, what=what, hold=hold, url=url, note=note)


def market_events(today):
    nxt, end, out = next_open_day(today), today + dt.timedelta(days=DAYS), []
    for i in range(DAYS + 1):
        d = today + dt.timedelta(days=i)
        am = today < d <= nxt                                  # 8:30 New York, before our 9:30 sale
        if d in HOLIDAYS:
            out.append(ev(d, f"US market closed ({HOLIDAYS[d]})", note=f"stocks bought before it are held until {nxt:%a %d %b}" if today < d < nxt else ""))
        if d in EARLY_CLOSE:
            out.append(ev(d, "US market closes early, 13:00 New York", note="closing orders are due about 3 hours earlier than usual"))
        if d in ec.FOMC:
            out.append(ev(d, "Fed interest-rate decision, 14:00 New York"))
        for days, name in ((JOBS, "Jobs report"), (CPI, "Inflation report (CPI)"), (PPI, "Producer prices (PPI)")):
            if d in days:
                out.append(ev(d, f"{name}, 8:30 New York", am))
    for a, b, n in MEETINGS:
        if a <= end and b >= today:
            out.append(ev(max(a, today), f"Medical meeting: {n}, {a:%d %b} - {b:%d %b}", note="matters for health stocks"))
    if end > LISTS_END:
        out.append(ev(LISTS_END, "The date lists end here: update pick_calendar.py"))
    return sorted(out, key=lambda x: x["day"])


# ---------------------------------------------------------------------------- one stock
HOURS = {"bmo": "before the open", "amc": "after the close", "dmh": "during the day"}


def earnings_finnhub(t, today):
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        raise RuntimeError("no FINNHUB_API_KEY")
    r = requests.get("https://finnhub.io/api/v1/calendar/earnings", timeout=20, headers={"X-Finnhub-Token": key},
                     params={"symbol": t.replace("-", "."), "from": str(today), "to": str(today + dt.timedelta(days=100))})
    r.raise_for_status()
    return {D(x["date"]): HOURS.get(x.get("hour"), "time unknown") for x in r.json().get("earningsCalendar") or []
            if x.get("date") and x.get("symbol", "").replace(".", "-") in ("", t)}


def _date(x):
    return x.date() if isinstance(x, dt.datetime) else x


def yahoo_calendar(t):
    import yfinance as yf
    c = yf.Ticker(t).calendar or {}
    return [_date(x) for x in c.get("Earnings Date") or []], _date(c.get("Ex-Dividend Date"))


def corporate_actions(t, today):
    h = {"APCA-API-KEY-ID": os.environ.get("APCA_API_KEY_ID", ""), "APCA-API-SECRET-KEY": os.environ.get("APCA_API_SECRET_KEY", "")}
    r = requests.get("https://data.alpaca.markets/v1/corporate-actions", headers=h, timeout=20,
                     params={"symbols": t.replace("-", "."), "start": str(today), "end": str(today + dt.timedelta(days=60)), "limit": 100})
    r.raise_for_status()
    out = []
    for kind, rows in (r.json().get("corporate_actions") or {}).items():
        for x in rows or []:
            d = x.get("ex_date") or x.get("effective_date") or x.get("process_date")
            if not d:
                continue
            what = kind.replace("_", " ").rstrip("s")
            if kind == "cash_dividends":
                what = f"goes ex-dividend (${x.get('rate')})"
            elif "split" in kind and x.get("new_rate"):
                what += f", {x['new_rate']} new for {x.get('old_rate')} old shares"
            out.append((D(d[:10]), what))
    return out


MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
WRITTEN = re.compile(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|"
                     r"dec(?:ember)?)\.? (\d{1,2})(?:st|nd|rd|th)?\b(?!\s*%)(?:,? (20\d\d))?", re.I)
NOISE = re.compile(r"class action|lead plaintiff|law (?:firm|offices)|shareholder alert|investors who|securities fraud|\boptions?\b|\bcalls?\b|\bputs?\b|expir", re.I)


def dates_in_news(news, today):
    """Dates of the next days written in headlines and summaries, one line per date and article."""
    out, seen = [], set()
    for x in news:
        txt, wrote = x["title"] + " . " + x["text"][:600], x["time"].date()
        if NOISE.search(re.sub(r"conference call", "", txt, flags=re.I)):
            continue
        for m in WRITTEN.finditer(txt):
            mon = MONTHS.index(m[1][:3].lower()) + 1
            try:
                d = dt.date(int(m[3]) if m[3] else wrote.year, mon, int(m[2]))
                if not m[3] and (wrote - d).days > 180:         # "January 7" written in December
                    d = d.replace(year=d.year + 1)
            except ValueError:
                continue
            if today <= d <= today + dt.timedelta(days=DAYS) and d > wrote and d not in seen:
                seen.add(d)
                out.append((d, x["title"], x["url"]))
    return out[:4]


def stock_events(t, today, news):
    """(events of the next days, text about the next earnings date, errors)"""
    nxt, end, out, errors = next_open_day(today), today + dt.timedelta(days=DAYS), [], []
    earn, ex_div, acts = {}, None, []
    try:
        earn = {d: (h, "Finnhub") for d, h in earnings_finnhub(t, today).items()}
    except Exception as e:
        errors.append(f"Finnhub earnings date ({type(e).__name__})")
    try:
        days, ex_div = yahoo_calendar(t)
        for d in days:
            if d >= today:
                h, s = earn.get(d, ("time unknown", ""))
                earn[d] = (h, (s + " + " if s else "") + "Yahoo")
    except Exception as e:
        errors.append(f"Yahoo calendar ({type(e).__name__})")
    try:
        acts = corporate_actions(t, today)
    except Exception as e:
        errors.append(f"Alpaca dividends and splits ({type(e).__name__})")
    if ex_div and ex_div >= today and not any(d == ex_div and "dividend" in w for d, w in acts):
        acts.append((ex_div, "goes ex-dividend"))
    for d, (h, s) in earn.items():
        if d <= end:
            hold = (d == today and h != "before the open") or today < d < nxt or (d == nxt and h in ("before the open", "time unknown"))
            out.append(ev(d, f"Earnings, {h}", hold, note=s))
    for d, w in acts:
        if today <= d <= end:
            out.append(ev(d, w[0].upper() + w[1:], today < d <= nxt,
                          note="the price drops by about the dividend, which you receive" if "dividend" in w and today < d <= nxt else ""))
    for d, title, url in dates_in_news(news, today):
        out.append(ev(d, "Date in a headline: " + title, today <= d <= nxt, url))
    nx = min(earn, default=None)
    nxt_txt = f"Next earnings: {nx:%a %d %b %Y}, {earn[nx][0]} ({earn[nx][1]}; dates can still change)" if nx and nx > end else (
        "" if nx else "Next earnings: no date found")
    return sorted(out, key=lambda x: x["day"]), nxt_txt, errors
