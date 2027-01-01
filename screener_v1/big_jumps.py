"""Big jumps: which stocks made an unusually large move up today, and which have been running for a month.

Used by run_screener.py (settings JUMPS / JUMP_FILTERS at the top of that file):
    python run_screener.py --jumps            jumps only (ticker list + daily prices, a few minutes)
    python run_screener.py --jumps --notify   ... and send the report to the phone (ntfy)
    python run_screener.py                    the full v1 screener, which now also writes the jumps report

    python run_screener.py --hhhl             instead: stocks with HHHL_MIN+ days in a row of higher highs AND higher lows up to the
                                                      last close; same tables and cards, files end in _hhhl (add --jumps for both)
    python run_screener.py --hhskip           like --hhhl, but one missed day is allowed: HHSKIP_MIN+ such days with at most one
                                                      other day among them; files end in _hhskip (can be combined with the others)

Output: reports/big_jumps_<bar date>_<time>.html (+ _lite.html for the phone) and data/big_jumps_<bar date>.xlsx
--hhskip also writes reports/..._hhskip_charts.html: only the daily charts of the report's cards, all open, one below the other

INFORMATION ONLY, not a buy signal: in the 30 Dec 2026 tests (2005-2026, S&P 500) breakouts, big up days and strong groups
showed no reliable follow-through on average.
"""
import html
import os
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

DEFAULTS = {
    "DAY_PCT": 8.0,          # a jump = up this % on the day ...
    "DAY_PCT_CALM": 4.0,     # ... or up this % AND at least
    "TIMES_NORMAL": 2.0,     #     this many times the stock's normal daily move (average true range, previous 20 days)
    "RUN_DAYS": 21,          # "running": up RUN_PCT % over this many trading days, still above its 20-day EMA
    "RUN_PCT": 25.0,
    "MIN_PRICE": 5.0,        # skip penny stocks
    "MIN_DOLLAR_VOL": 20e6,  # skip stocks trading less than this many dollars a day (20-day average)
    "GROUP_MIN": 3,          # name an industry when at least this many of its stocks jumped
    "MAX_ROWS": 60,          # per table in the HTML report (the Excel file has all)
    "CARDS": 1,              # a v2 setup card (charts, levels, news, analysts, fundamentals) for every stock in the tables
    "MAX_CARDS": 80,         # jumpers first, then runners
    "HHHL_MIN": 2,           # --hhhl: at least this many days in a row, from the last close going back
    "HHSKIP_MIN": 3,         # --hhskip: at least this many such days, with at most one missed day among them
    "HHHL_MAX_CARDS": 150,   # --hhhl / --hhskip can list 100-400 stocks: all are in the table, the first ones get a card
    "CHARTS_PAGE": 1,        # --hhskip: also write a page with only the daily charts (of the stocks with a card)
    "NEWS_ROWS": 25,         # latest headline for the first N jumps (Finnhub key needed; 0 = off)
}


def _one(data, t):
    """Daily bars of one ticker from the yfinance table (columns Price x Ticker)."""
    return data.xs(t, level=1, axis=1)[["Open", "High", "Low", "Close", "Volume"]].dropna()


def _hhhl_run(d):
    """Days in a row, from the latest bar (today, also while the market is open) going back, that each made a higher high
    AND a higher low than the day before. The v2 cards use the same rule but leave out a day still in progress."""
    up = ((d["High"].diff() > 0) & (d["Low"].diff() > 0)).to_numpy()[::-1]
    return int(len(up) if up.all() else np.argmin(up)) if len(up) else 0


def _hhskip_run(d):
    """Like _hhhl_run, but one missed day (no higher high, or no higher low) is allowed. Returns (HH+HL days, date of the missed day or None,
    that day's change in %). The missed day itself is not counted; one with no HH+HL day before it is just where the run began."""
    up = ((d["High"].diff() > 0) & (d["Low"].diff() > 0)).to_numpy()
    n, miss, at = 0, None, 0
    for i in range(len(up) - 1, 0, -1):
        if up[i]:
            n += 1
        elif miss is None:
            miss, at = i, n
        else:
            break
    if miss is None or n == at:
        return n, None, np.nan
    return n, d.index[miss], (float(d["Close"].iloc[miss]) / float(d["Close"].iloc[miss - 1]) - 1) * 100


def measure(data, cfg=None):
    """One row per liquid ticker, with is_jump / is_run flags. `data` = yf.download(...) of many tickers."""
    c = {**DEFAULTS, **(cfg or {})}
    data = data.loc[:, ~data.columns.duplicated()]
    tickers = data.columns.get_level_values(1).unique()
    last = data["Close"].dropna(how="all").index[-1]
    now = datetime.now(ZoneInfo("America/New_York"))
    unfinished = last.date() == now.date() and now.hour < 16
    rows = []
    for t in tickers:
        try:
            d = _one(data, t)
        except KeyError:
            continue
        if len(d) < 25 or d.index[-1] != last:        # too new, or no bar for the latest day
            continue
        C, prev = d["Close"], d["Close"].shift(1)
        tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev).abs(), (d["Low"] - prev).abs()], axis=1).max(axis=1)
        normal = float((tr / prev).iloc[-21:-1].mean() * 100)               # previous 20 days, today left out
        avg_vol, avg_dv = d["Volume"].iloc[-21:-1].mean(), (C * d["Volume"]).iloc[-21:-1].mean()
        px, before = float(C.iloc[-1]), float(prev.iloc[-1])
        if px < c["MIN_PRICE"] or avg_dv < c["MIN_DOLLAR_VOL"] or not normal > 0:
            continue
        chg = lambda n: (px / float(C.iloc[-1 - n]) - 1) * 100 if len(C) > n else np.nan
        day, run, x = (px / before - 1) * 100, chg(int(c["RUN_DAYS"])), (px / before - 1) * 100 / normal
        closed = d.iloc[:-1] if unfinished else d                           # up to the last close
        skip_n, skip_day, skip_chg = _hhskip_run(closed)
        ema20 = float(C.ewm(span=20, adjust=False).mean().iloc[-1])
        rows.append({
            "Ticker": t, "Price": round(px, 2), "Day%": round(day, 1), "xNormal": round(x, 1),
            "Gap%": round((float(d["Open"].iloc[-1]) / before - 1) * 100, 1),
            "Open": round(float(d["Open"].iloc[-1]), 2),
            "VsOpen%": round((px / float(d["Open"].iloc[-1]) - 1) * 100, 1),
            "VolX": round(float(d["Volume"].iloc[-1] / avg_vol), 1) if avg_vol else np.nan,
            "5d%": round(chg(5), 1), "Run%": round(run, 1) if np.isfinite(run) else np.nan,
            "HHHLdays": _hhhl_run(d), "HHHLclose": _hhhl_run(closed),      # incl. today so far / up to the last close
            "HHSKIPdays": skip_n, "MissedDay": f"{skip_day:%d %b}" if skip_day is not None else "", "Missed%": round(skip_chg, 1),
            "NewHigh": bool(px > float(d["High"].iloc[:-1].max())),          # above every earlier high in the data (1 year)
            "AvgDollarVol$M": round(avg_dv / 1e6),
            "is_jump": day >= c["DAY_PCT"] or (day >= c["DAY_PCT_CALM"] and x >= c["TIMES_NORMAL"]),
            "is_run": bool(np.isfinite(run) and run >= c["RUN_PCT"] and px > ema20),
        })
    return pd.DataFrame(rows), last


def add_details(df, info=None, ext=None):
    """Name / sector / industry and prices outside market hours. Every source is optional; a failure leaves it blank."""
    df = df.copy()
    got = {}
    if info and len(df):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            got = dict(zip(df["Ticker"], pool.map(info, df["Ticker"])))
    txt = lambda t, k: str((got.get(t) or {}).get(k) or "").replace("_", " ")
    for k in ("Name", "Sector", "Industry"):
        df[k] = [txt(t, k) for t in df["Ticker"]]
    now = {}
    if ext and len(df):
        try:
            now = ext(list(df["Ticker"])) or {}
        except Exception as e:
            print(f"[jumps] prices outside market hours skipped: {e}")
    for col, k in (("AH%", "ah"), ("ON%", "on"), ("Pre%", "pm")):
        df[col] = [(now.get(t) or {}).get(k, np.nan) for t in df["Ticker"]]
    df["News"] = df["NewsUrl"] = ""
    return df


def add_headlines(jumps, runs, c, cards, news=None):
    """Latest headline for the first NEWS_ROWS stocks of the first table. It comes from the news the card already fetched, so each stock costs
    one Finnhub call (the free plan allows 60 a minute); `news(ticker)` is asked only when there is no card or its news was skipped."""
    for t in jumps["Ticker"][:int(c["NEWS_ROWS"])]:
        n = cards[t][4] if t in cards else None
        if n is None and news:
            n = news(t)
        if n:
            for d in (jumps, runs):
                d.loc[d["Ticker"] == t, ["News", "NewsUrl"]] = [n[0]["headline"], n[0]["url"]]


def groups(jumps, minimum):
    g = defaultdict(list)
    for t, i in zip(jumps["Ticker"], jumps["Industry"]):
        if i:
            g[i].append(t)
    return sorted(((k, v) for k, v in g.items() if len(v) >= minimum), key=lambda kv: -len(kv[1]))


_pct = lambda v, s="+.1f": "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, s) + "%"


def _headline(r):
    if not r["News"]:
        return ""
    link = r["NewsUrl"] if str(r["NewsUrl"]).startswith("http") else ""
    t = html.escape(r["News"])
    return f'<div class="n"><a href="{html.escape(link, quote=True)}">{t}</a></div>' if link else f'<div class="n">{t}</div>'


def _table(df, c, link, tip=lambda t: "", first=""):
    """Desktop table. `link(ticker)` = the card to jump to, or None; `tip(ticker)` = HTML of its hover box;
    `first` = the column it is already sorted by. Click a heading to sort; boxes under the headings filter (_TABLE_SCRIPT)."""
    if df.empty:
        return "<p class='m'>None.</p>"
    e = html.escape
    heads = [("Stock", ""), ("Day", "Change from the previous close"),
             ("vs open", "Price against that day's opening price. Before the market opens this is the last trading day: its close against its open"),
             ("x normal", "Day change divided by the stock's normal daily move (average true range of the previous 20 days)"),
             ("Volume", "Volume that day divided by the average of the previous 20 days"), ("5 days", ""),
             (f"{int(c['RUN_DAYS'])} days", ""),
             ("HH+HL days", "Higher highs and higher lows: how many days in a row, from the "
                            + ("last close" if c.get("_hhhl") else "latest day") + " going back, made a higher high AND a higher low than the day before. "
                            + ("Today is not counted until the market closes" if c.get("_hhhl") else "While the market is open, today counts and can still change")),
             *([("Missed day", "The one day in this run without both a higher high and a higher low, and the price change that day. Blank = no day missed")]
               if c.get("_skip") else []),
             ("AH %", "After-hours price against the last regular close"),
             ("ON %", "Overnight price against the last regular close"),
             ("Pre %", "Pre-market price against the last regular close")]
    out = ["<div class='w'><table class='sortable'><thead><tr>" + "".join(
        f"<th tabindex='0'{' data-first' if h == first else ''} data-tip=\"{e((x + '. ' if x else '') + 'Click to sort, click again to flip, click another heading to add a level.', quote=True)}\">{h}</th>"
        for h, x in heads) + "</tr><tr class='flt'>" + "".join(
        f"<td><input type='text' placeholder='{'name or industry' if h == 'Stock' else '&gt; or &lt;'}' aria-label='Filter {h}' autocomplete='off' spellcheck='false'></td>"
        for h, _ in heads) + "</tr></thead><tbody>"]
    out.insert(0, "<div class='m fbar'>Filter in the boxes under the headings: <b>&gt;5</b>, <b>&lt;-2</b>, <b>&gt;1 &lt;5</b> (between). "
                  "<span class='fcount'></span> <button type='button' class='fclear' hidden>Clear filters</button></div>"
                  "<div class='m fbar'>Click a heading to sort, again to flip it, another to add a level. <span class='sinfo'></span> "
                  "<button type='button' class='sreset' hidden>Reset sort</button></div>")
    key = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else v
    for r in df.head(int(c["MAX_ROWS"])).to_dict("records"):
        name = f"<b>{e(r['Ticker'])}</b>"
        box = tip(r["Ticker"])
        if link(r["Ticker"]):
            name = f'<a class="tk" href="#{e(link(r["Ticker"]), quote=True)}" data-tip="{e(box, quote=True)}">{name}</a>'
        tag = " <span class='h'>1-year high</span>" if r["NewHigh"] else ""
        sub = " &middot; ".join(x for x in (e(r["Name"]), e(r["Industry"])) if x)
        cell_tip = {1: f"Opened at {r['Open']:,.2f}, price {r['Price']:,.2f}"}
        cells = [(r["Day%"], _pct(r["Day%"])), (r["VsOpen%"], _pct(r["VsOpen%"])), (r["xNormal"], f"{r['xNormal']:.1f}x"), (r["VolX"], f"{r['VolX']:.1f}x"),
                 (r["5d%"], _pct(r["5d%"])), (r["Run%"], _pct(r["Run%"])),
                 (r["HHHLdays"], str(r["HHHLdays"])),
                 *([(r["Missed%"], f"{r['MissedDay']} {_pct(r['Missed%'])}".strip())] if c.get("_skip") else []),
                 *((round(r[k], 1), _pct(r[k])) for k in ("AH%", "ON%", "Pre%"))]
        row_id = f' data-tk="{e(c["_card_id"](r["Ticker"]), quote=True)}"' if c.get("_card_id") else ""      # for the sector / industry bar
        out.append(f"<tr{row_id}><td class='s' data-v='{e(r['Ticker'])}' data-s=\"{e(' '.join((r['Ticker'], r['Name'], r['Industry'])).lower(), quote=True)}\">{name} ${r['Price']:,.2f}{tag}<div class='m'>{sub}</div>{_headline(r)}</td>"
                   + "".join(f"<td data-v='{key(v)}'{f' data-tip=%r' % cell_tip[i] if i in cell_tip else ''}>{x}</td>" for i, (v, x) in enumerate(cells)) + "</tr>")
    more = len(df) - int(c["MAX_ROWS"])
    return "".join(out) + "</tbody></table></div>" + (f"<p class='m'>+ {more} more in the Excel file.</p>" if more > 0 else "")


def _list(df, c, link):
    """Phone version of the table: a few short lines per stock."""
    if df.empty:
        return "<p class='m'>None.</p>"
    e, out = html.escape, []
    for r in df.head(int(c["MAX_ROWS"])).to_dict("records"):
        name = f"<b>{e(r['Ticker'])}</b>"
        if link(r["Ticker"]):
            name = f'<a href="#{e(link(r["Ticker"]), quote=True)}">{name}</a>'
        hh = f" &middot; HH+HL days {r['HHHLdays']}"
        if c.get("_skip") and r["MissedDay"]:
            hh += f" (missed {r['MissedDay']}, {_pct(r['Missed%'])})"
        ext = "".join(f" &middot; {n} {_pct(r[k])}" for n, k in (("AH", "AH%"), ("ON", "ON%"), ("Pre", "Pre%")) if _pct(r[k]))
        out.append(f"<div class='li'>{name} ${r['Price']:,.2f} <b>{_pct(r['Day%'])}</b>{' <span class=h>1-year high</span>' if r['NewHigh'] else ''}"
                   f"<div class='m'>{e(r['Industry'])}</div><div class='m'>{r['xNormal']:.1f}x normal &middot; vs open ({r['Open']:,.2f}) {_pct(r['VsOpen%'])} &middot; volume {r['VolX']:.1f}x &middot; "
                   f"5d {_pct(r['5d%'])} &middot; {int(c['RUN_DAYS'])}d {_pct(r['Run%'])}{hh}{ext}</div>{_headline(r)}</div>")
    return "".join(out)


# colours come from the v2 report page this sits in (dark), with the same values as a fallback
_CSS = """<style>
.bj .m{color:var(--muted,#9aa4b2);font-size:13px}.bj .n{font-size:13px;margin-top:2px}.bj .n a{color:inherit}.bj .h{color:var(--pass,#2ecc71);font-size:12px}
.bj h2{font-size:18px;margin:0 0 6px}.bj .w{overflow-x:auto;margin-top:12px}.bj table{border-collapse:collapse;width:100%;font-size:14px}
.bj th,.bj td{padding:8px 8px;border-bottom:1px solid var(--border,#2a2f3a);text-align:right;white-space:nowrap;vertical-align:top;font-variant-numeric:tabular-nums}
.bj th{font-size:12px;color:var(--accent,#9cdcfe);font-weight:600}.bj th:first-child,.bj td.s{text-align:left;white-space:normal;min-width:220px}
.bj .sortable tr:first-child th{cursor:pointer;user-select:none}.bj .sortable tr:first-child th:hover,.bj .sortable tr:first-child th:focus-visible{color:#fff}
.bj .sortable tr:first-child th[aria-sort=descending]::after{content:" \\25BC" attr(data-lv)}.bj .sortable tr:first-child th[aria-sort=ascending]::after{content:" \\25B2" attr(data-lv)}
.bj .flt td{padding:4px 4px 8px}.bj .flt input{width:100%;min-width:52px;box-sizing:border-box;font:12px system-ui,sans-serif;padding:4px 6px;border-radius:6px;
border:1px solid var(--border,#2a2f3a);background:#0f1115;color:var(--text,#e6e6e6);text-align:right}.bj .flt td:first-child input{text-align:left;max-width:220px;display:block}
.bj .flt input:focus{outline:1px solid var(--accent,#9cdcfe)}.bj .flt input.bad{border-color:var(--fail,#e74c3c)}.bj .fbar{margin-top:10px}.bj .fbar+.fbar{margin-top:4px}.bj .fcount,.bj .sinfo{color:var(--text,#e6e6e6);margin-left:6px}
.bj .fclear,.bj .sreset{font:inherit;color:var(--accent,#9cdcfe);background:none;border:0;padding:0 4px;cursor:pointer;text-decoration:underline}
.bj .li{padding:10px 0;border-bottom:1px solid var(--border,#2a2f3a)}.bj a.tk{font-size:inherit}
</style>"""


# Filter boxes: every condition must hold (">1 <5" = between; a bare number means "at least"). Blank cells never match a condition.
# Sorting: click (or Enter) on a heading = sort by it, biggest first (names A-Z); again = flip it; another heading = add it as the
# next level, which decides between rows that are equal so far. The order the report starts in is not a level: the first click
# replaces it, and "Reset sort" brings it back. Blanks always stay last.
_TABLE_SCRIPT = """<script>(function(){
function heads(t){return [].slice.call(t.tHead.rows[0].cells)}
function draw(t){var L=t._lv,H=heads(t);H.forEach(function(h,i){h.removeAttribute('aria-sort');h.removeAttribute('data-lv');
L.forEach(function(l,k){if(l.i===i){h.setAttribute('aria-sort',l.up?'ascending':'descending');if(L.length>1)h.setAttribute('data-lv',k+1)}})});
var s=t.closest('section');s.querySelector('.sinfo').textContent=t._own?'Sorted by '+L.map(function(l){return H[l.i].textContent+(l.up?' \\u25B2':' \\u25BC')}).join(', then ')+'.':'';
s.querySelector('.sreset').hidden=!t._own}
function val(r,i){return r.cells[i].getAttribute('data-v')}
function order(t){var b=t.tBodies[0],L=t._lv;[].slice.call(b.rows).sort(function(x,y){
for(var k=0;k<L.length;k++){var i=L[k].i,p=val(x,i),q=val(y,i);if(p===q)continue;if(p==='')return 1;if(q==='')return -1;
var d=i===0?p.localeCompare(q):p-q;if(d)return L[k].up?d:-d}return x._n-y._n}).forEach(function(r){b.appendChild(r)});draw(t)}
function sort(th){var t=th.closest('table'),i=th.cellIndex,l=t._lv.filter(function(x){return x.i===i})[0];
if(l){l.up=!l.up;if(!t._own)t._lv=[l]}else{if(!t._own)t._lv=[];t._lv.push({i:i,up:i===0})}t._own=true;order(t)}
function reset(t){t._own=false;t._lv=[];heads(t).forEach(function(h,i){if(h.hasAttribute('data-first'))t._lv=[{i:i,up:false}]});
var b=t.tBodies[0];[].slice.call(b.rows).sort(function(x,y){return x._n-y._n}).forEach(function(r){b.appendChild(r)});draw(t)}
[].forEach.call(document.querySelectorAll('table.sortable'),function(t){[].forEach.call(t.tBodies[0].rows,function(r,n){r._n=n});reset(t)});
document.addEventListener('click',function(e){var b=e.target.closest&&e.target.closest('.sreset');if(b)reset(b.closest('section').querySelector('table'))});
function tests(q){var re=/(>=|<=|=>|=<|>|<|=)?\\s*([+-]?(?:\\d+\\.?\\d*|\\.\\d+))\\s*[%x]?/g,out=[],m;
q=q.replace(/\\u2265/g,'>=').replace(/\\u2264/g,'<=').replace(/,/g,'.');
if(q.replace(re,'').trim())return null;re.lastIndex=0;while((m=re.exec(q)))out.push([m[1]||'>=',+m[2]]);return out}
function ok(v,t){if(v==='')return false;v=+v;return t.every(function(c){var o=c[0],n=c[1];
return o==='>'?v>n:o==='<'?v<n:o==='='?v===n:o.indexOf('>')>-1?v>=n:v<=n})}
function filter(t){var on=false,f=[].map.call(t.querySelectorAll('.flt input'),function(x,i){var q=x.value.trim();x.classList.remove('bad');
if(!q)return null;if(i===0){on=true;return q.toLowerCase()}var c=tests(q);if(!c||!c.length){x.classList.add('bad');return null}on=true;return c});
var n=0,rows=t.tBodies[0].rows;[].forEach.call(rows,function(r){var show=f.every(function(c,i){
return !c||(i===0?r.cells[0].getAttribute('data-s').indexOf(c)>-1:ok(r.cells[i].getAttribute('data-v'),c))});r.hidden=!show;var off=r.classList.contains('sf-hide');if(off)on=true;if(show&&!off)n++});
var s=t.closest('section');s.querySelector('.fcount').textContent=on?'Showing '+n+' of '+rows.length+'.':'';
s.querySelector('.fclear').hidden=![].some.call(t.querySelectorAll('.flt input'),function(x){return x.value})}
function recount(){[].forEach.call(document.querySelectorAll('table.sortable'),filter)}      // after the sector / industry bar changed
document.addEventListener('click',function(e){if(e.target.closest&&e.target.closest('#sf-bar'))setTimeout(recount,0)},true);
document.addEventListener('DOMContentLoaded',function(){setTimeout(recount,0)});
document.addEventListener('input',function(e){if(e.target.closest('.flt'))filter(e.target.closest('table'))});
document.addEventListener('click',function(e){var b=e.target.closest&&e.target.closest('.fclear');if(!b)return;var t=b.closest('section').querySelector('table');
[].forEach.call(t.querySelectorAll('.flt input'),function(x){x.value=''});filter(t)});
document.addEventListener('click',function(e){var th=e.target.closest&&e.target.closest('.sortable thead tr:first-child th');if(th)sort(th)});
document.addEventListener('keydown',function(e){if(e.key==='Enter'&&e.target.matches&&e.target.matches('.sortable tr:first-child th'))sort(e.target)});
})();</script>"""


def _tables(jumps, runs, c):
    """[(heading, explanation, rows, column it starts sorted by)] of this report."""
    if c.get("_skip"):
        n = int(c["HHSKIP_MIN"])
        return [("Higher highs and higher lows, one missed day allowed", f"{n} or more days, up to the last close, with a higher high and a higher low than "
                 f"the day before, and at most one other day among them. Most days first, then the biggest {int(c['RUN_DAYS'])}-day move.", jumps, "HH+HL days")]
    if c.get("_hhhl"):
        return [("Higher highs and higher lows", f"{int(c['HHHL_MIN'])} or more days in a row, up to the last close, with a higher high and a higher low than the "
                 f"day before. Longest first, then the biggest {int(c['RUN_DAYS'])}-day move.", jumps, "HH+HL days")]
    return [("Jumped", f"Up {c['DAY_PCT']:g}%+, or up {c['DAY_PCT_CALM']:g}%+ and at least {c['TIMES_NORMAL']:g}x the stock's normal daily move. "
             "Most unusual first.", jumps, "x normal"),
            ("Running", f"Up {c['RUN_PCT']:g}%+ in {int(c['RUN_DAYS'])} trading days and above the 20-day average. Biggest first.",
             runs, f"{int(c['RUN_DAYS'])} days")]


def _body(jumps, runs, last, scanned, c, now_ny, link, phone=False, note="", tip=lambda t: "", bar=""):
    live = last.date() == now_ny.date() and (9, 30) <= (now_ny.hour, now_ny.minute) < (16, 0)
    show = lambda d, first: _list(d, c, link) if phone else _table(d, c, link, tip, first)
    hh = c.get("_hhhl")
    g = groups(jumps, c["GROUP_MIN"])[:8 if hh else None]
    some = lambda v: ", ".join(v[:12]) + (f" and {len(v) - 12} more" if len(v) > 12 else "")
    gl = "".join(f"<li><b>{html.escape(k)}</b>: {len(v)} stocks ({html.escape(some(v))})</li>" for k, v in g)
    sec = lambda x: f'<section class="card bj">{x}</section>'
    why = ("day-count streak rules showed no edge in your earlier tests" + (", and this version with a missed day has not been tested." if c.get("_skip") else ".") if hh
           else "in your tests, stocks that had jumped did no better than others afterwards.")
    return _CSS + sec(
        f"""<div>{'Market open: today so far, volume not complete.' if live else 'Full trading day.'} {scanned} stocks passed the price and volume limits.</div>
<div class="m">For information, not a buy signal: {why}{note}</div>"""
    ) + bar + (sec(f"<h2>{'Industries with the most stocks here' if hh else 'Industries jumping together'}</h2><ul>{gl}</ul>") if gl else "") + "".join(
        sec(f'<h2>{h} ({len(d)})</h2><div class="m">{x}</div>{show(d, first)}') for h, x, d, first in _tables(jumps, runs, c)
    ) + ("" if phone else _TABLE_SCRIPT)


def _phone_wait_card(rep, row):
    """Phone card for a WAIT stock. The v2 phone card needs a trade plan (stop, target), which only BUY / WATCH stocks have."""
    from setups_v2 import report_mobile as m
    e, sig, t = html.escape, rep["signal"], rep["ticker"]
    px, ctx = float(rep.get("current_price") or 0), sig.get("context") or {}
    where = " \u00b7 ".join(str(x) for x in (row.get("sector"), row.get("industry")) if x)

    def part(fn, *a):                                     # one broken block must not hide the others
        try:
            return fn(*a) or ""
        except Exception as x:
            return f'<div class="note">({fn.__name__.replace("_m_sec_", "").replace("_m_", "")} unavailable: {type(x).__name__})</div>'

    kv = lambda a, b, small="": f'<div class="kv"><span>{a}</span><span>{b}{f"<small>{small}</small>" if small else ""}</span></div>'
    trend = ""
    if ctx.get("state"):
        num = lambda k, f: format(ctx[k], f) if isinstance(ctx.get(k), (int, float)) else "n/a"
        trend = ('<details open><summary><span>Trend context</span><span>' + e(str(ctx["state"]).replace("_", " ").title()) + "</span></summary>"
                 + kv("Close vs EMA50", f"{ctx.get('close')} vs {ctx.get('ema50')}", num("ext_ema50_atr", "+.1f") + " ATR")
                 + kv("EMA50 slope (5d)", num("ema50_slope_pct", "+.2f") + "%")
                 + kv("Higher lows", "yes" if ctx.get("higher_lows") else "no", e(str(ctx.get("last_swing_lows") or "")))
                 + kv("Higher highs", "yes" if ctx.get("higher_highs") else "no", e(str(ctx.get("last_swing_highs") or ""))) + "</details>")
    sess = part(m._m_sessions, row)
    return (f'<section class="card" id="m-{e(t)}"><div class="ch"><span class="tk">{e(t)}</span><span class="pill" style="background:#222a35;color:#98a2b0">WAIT</span>'
            f'<span class="px">{px:,.2f}</span></div><div class="name">{e(str(row.get("name") or ""))}{"<br>" + e(where) if where else ""}</div>'
            + (f'<div class="sess">{sess}</div>' if sess else "") + part(m._m_charts, rep, sig, px)
            + f'<h3>Why it is not a setup</h3><div class="note">{e(str(row.get("wait_reason") or "no traded setup"))}</div>' + trend
            + "".join(part(f, rep) for f in (m._m_sec_timeframes, m._m_sec_levels, m._m_sec_catalysts, m._m_sec_analysts, m._m_sec_fundamentals))
            + '<a class="top" href="#top">&uarr; back to list</a></section>')


def _hover(v2, rep):
    """The v2 report's hover box for a ticker (company, sector, live price, previous day), plus its v2 signal and why."""
    try:
        row = v2.report_to_row(rep, "up")
        why = str(row.get("wait_reason") or row.get("setup_label") or "")
        why = why if why != "nan" else ""
        cls = {"BUY": "pass", "WATCH": "watch"}.get(row["signal"], "wait")
        return (v2._ticker_tip(row) + '<div class="sep"></div><div style="max-width:340px"><span class="k">v2 signal:</span> '
                f'<span class="badge {cls}">{html.escape(str(row["signal"]))}</span> {html.escape(why)}</div>')
    except Exception:
        return ""


def _chart_section(v2, rep):
    """One stock on the charts page: ticker, price and the card's own daily chart, always open. "" = no chart."""
    chart = v2.render_daily_chart_svg(rep)
    if not chart:
        return ""
    return (f'<section class="card" id="chart-{html.escape(rep["ticker"])}"><div class="card-header"><h2>{html.escape(rep["ticker"])}</h2>'
            f'<div class="price">${rep["current_price"]:.2f}</div></div>{chart}</section>')


def write_charts_html(v2, title, rows, cards, path):
    """The charts page: the daily charts of all cards in the order of the table, without show / hide links. Returns its path, or None."""
    name = dict(zip(rows["Ticker"], rows["Name"]))
    days = dict(zip(rows["Ticker"], rows["HHHLdays"]))
    out = []
    for t, x in cards.items():
        if x[5]:
            about = " &middot; ".join(s for s in (html.escape(name.get(t) or ""), f"{days[t]} HH+HL days" if t in days else "") if s)
            out.append(x[5].replace("</h2>", f'</h2><div class="price">{about}</div>', 1))
    if not out:
        print("[jumps] no daily charts - charts page not written")
        return None
    none = [t for t, x in cards.items() if not x[5]]
    note = f"{len(out)} daily charts" + (f" (the table lists {len(rows)} stocks; only those with a card have a chart)" if len(rows) > len(out) else "")
    note += f". No chart: {html.escape(', '.join(none))}" if none else ""
    with open(path, "w", encoding="utf-8") as f:
        f.write(v2.build_html_report(title, "\n".join(out)).replace("Multi-Timeframe Buy Signal Screener", note, 1))
    return path


def v2_cards(tickers, root="."):
    """The v2 setup report's own cards (charts, levels, news, catalysts, analysts, fundamentals), as in overnight_gap/live_picker.py.
    Returns (v2 module, {ticker: (desktop card, phone card, made it, hover box, news or None, charts-page section or "")})."""
    from concurrent.futures import ThreadPoolExecutor
    cwd = os.getcwd()
    os.chdir(root)                                    # the v2 code uses repo-relative cache paths
    try:
        from setups_v2 import enrich_html_v2 as v2
        cfg = v2.CONFIGH
        cfg["_refresh_mode"] = cfg["_filter_active"] = False

        def quiet(what, fn, default):
            try:
                return fn() or default
            except Exception as e:
                print(f"[jumps] {what} skipped ({type(e).__name__}: {e})")
                return default

        members = quiet("S&P 500 list", lambda: v2.daily_cached("sp500", "all", lambda: v2._get_sp500_membership(verbose=False)), None)
        social = quiet("social mentions", v2.fetch_apewisdom_table, None)
        hourly = quiet("hourly prices in one batch", lambda: v2.prefetch_hourly_data(tickers, cfg["PERIOD"], cfg["INTERVAL"]), {})
        ext = quiet("prices outside market hours", lambda: v2.prefetch_extended_hours(tickers, cfg, hourly), {})

        def one(t):
            try:
                rep = v2.run_screen(t, cfg, sp500_members=members, hourly=hourly.get(t), social_table=social, ext_batch=ext)
                desk = v2.render_ticker_html(rep)
                tip, chart = _hover(v2, rep), _chart_section(v2, rep)
            except Exception as e:
                msg = (f'<section class="card" id="{v2._card_id(t)}"><h2>{html.escape(t)}</h2>'
                       f'<p class="note">No card: {html.escape(f"{type(e).__name__}: {e}")}</p></section>')
                return msg, msg.replace(v2._card_id(t), f"m-{html.escape(t)}"), False, "", None, ""
            # None = the card did not fetch news (v2 does it for up-trends only)
            news = None if (rep.get("catalysts") or {}).get("news_skipped") else (rep.get("news") or [])
            try:
                row = v2.report_to_row(rep, "up")
                full = rep["signal"]["signal"] in ("BUY", "WATCH") and rep["signal"].get("stop") is not None
                return desk, (v2.render_mobile_card if full else _phone_wait_card)(rep, row), True, tip, news, chart
            except Exception as e:
                return desk, (f'<section class="card" id="m-{html.escape(t)}"><h2>{html.escape(t)}</h2><p class="note">No phone card '
                              f'({type(e).__name__}); see the desktop report.</p></section>'), True, tip, news, chart

        with ThreadPoolExecutor(max_workers=5) as pool:
            cards = dict(zip(tickers, pool.map(one, tickers)))
        bad = [t for t, x in cards.items() if not x[2]]
        print(f"[jumps] {len(cards) - len(bad)} of {len(cards)} cards made" + (f"; failed: {', '.join(bad)}" if bad else ""))
        return v2, cards
    finally:
        os.chdir(cwd)


def write_html(jumps, runs, last, scanned, c, now_ny, path, root=".", news=None):
    """Writes the desktop report and the phone version (_lite). Returns the file to send to the phone."""
    what = "Higher highs + higher lows" + (", one miss allowed" if c.get("_skip") else "") if c.get("_hhhl") else "Big jumps"
    title = f"{what} {last:%a %d %b %Y} (made {now_ny:%d %b %H:%M} New York)"
    names = list(dict.fromkeys([*jumps["Ticker"].head(int(c["MAX_ROWS"])), *runs["Ticker"].head(int(c["MAX_ROWS"]))]))
    v2, cards = None, {}
    if c["CARDS"] and names:
        cut = names[:int(c["MAX_CARDS"])]
        print(f"[jumps] making {len(cut)} cards (charts, news, analysts) ...")
        try:
            v2, cards = v2_cards(cut, root)
        except Exception as e:
            print(f"[jumps] cards skipped ({type(e).__name__}: {e}) - the report has the tables only")
    add_headlines(jumps, runs, c, cards, news)
    if v2 is None:
        page = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{title}</title><style>body{{background:#0f1115;color:#e6e6e6;font:15px/1.45 system-ui,sans-serif;max-width:960px;margin:0 auto;padding:16px}}'
                f'.card{{margin:22px 0}}a{{color:#9cdcfe}}</style></head><body><h1>{title}</h1>')
        with open(path, "w", encoding="utf-8") as f:
            f.write(page + _body(jumps, runs, last, scanned, c, now_ny, lambda t: None) + "</body></html>")
        return path
    from setups_v2.report_html import _TIP_SCRIPT, _sector_filter_bar
    c["_card_id"] = v2._card_id
    both = pd.concat([jumps, runs]).drop_duplicates("Ticker")
    bar = _sector_filter_bar([{"ticker": t, "sector": a, "industry": b} for t, a, b in zip(both["Ticker"], both["Sector"], both["Industry"])])
    link = lambda t: v2._card_id(t) if t in cards else None
    note = f" Cards for the first {len(cards)} stocks." if len(cards) < len(names) else ""
    note += " Click a ticker for its card. The BUY / WATCH / WAIT badges on the cards are your v2 setup signals."
    lite = path.replace(".html", "_lite.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(v2.build_html_report(title, _body(jumps, runs, last, scanned, c, now_ny, link, note=note, tip=lambda t: cards[t][3] if t in cards else "", bar=bar)
                                     + "\n".join(x[0] for x in cards.values()) + _TIP_SCRIPT)
                .replace("Multi-Timeframe Buy Signal Screener", "Higher highs and higher lows, from the last close back" if c.get("_hhhl") else "Big jumps and month-long runners", 1))
    with open(lite, "w", encoding="utf-8") as f:
        f.write(v2.build_mobile_report(title, _body(jumps, runs, last, scanned, c, now_ny, lambda t: f"m-{t}" if t in cards else None, True, note.replace("Click", "Tap"))
                                       + "\n".join(x[1] for x in cards.values())))
    if c.get("_skip") and c["CHARTS_PAGE"]:
        charts = write_charts_html(v2, f"Daily charts: {title}", jumps, cards, path.replace(".html", "_charts.html"))
        if charts:
            print(f"[hhskip] {charts}")
    return lite


def run(data, cfg=None, info=None, ext=None, news=None, notify=None, root=".", mode="jumps"):
    """Whole report from daily prices. mode "jumps" = Jumped + Running; "hhhl" = HHHL_MIN+ days of higher highs and higher lows;
    "hhskip" = HHSKIP_MIN+ such days with at most one missed day among them.
    Returns (first table, runners, html path)."""
    c = {**DEFAULTS, **(cfg or {})}
    skip = c["_skip"] = mode == "hhskip"
    hh = c["_hhhl"] = mode in ("hhhl", "hhskip")               # both count from the last close and share the page
    least = int(c["HHSKIP_MIN"] if skip else c["HHHL_MIN"])
    allrows, last = measure(data, c)
    if allrows.empty:
        print(f"[{mode}] no usable prices - no report")
        return allrows, allrows, None
    if hh:
        c["MAX_CARDS"], c["MAX_ROWS"] = c["HHHL_MAX_CARDS"], len(allrows)
        allrows["HHHLdays"] = allrows["HHSKIPdays" if skip else "HHHLclose"]      # this report counts from the last close
        keep = allrows[allrows["HHHLdays"] >= least].sort_values(["HHHLdays", "Run%"], ascending=False)
    else:
        keep = allrows[allrows["is_jump"] | allrows["is_run"]].sort_values("xNormal", ascending=False)
    keep = add_details(keep.drop(columns=["HHHLclose", "HHSKIPdays"] + ([] if skip else ["MissedDay", "Missed%"])).reset_index(drop=True), info, ext)
    jumps, runs = (keep, keep.iloc[:0].copy()) if hh else (keep[keep["is_jump"]].copy(), keep[keep["is_run"]].sort_values("Run%", ascending=False).copy())
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    for d in ("reports", "data"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    end = f"_{mode}" if hh else ""
    path = os.path.join(root, "reports", f"big_jumps_{last:%Y%m%d}_{now_ny:%H%M}{end}.html")
    phone = write_html(jumps, runs, last, len(allrows), c, now_ny, path, root, news)
    xl = os.path.join(root, "data", f"big_jumps_{last:%Y%m%d}{end}.xlsx")
    with pd.ExcelWriter(xl, engine="openpyxl") as w:
        for name, d in (((mode.upper(), jumps),) if hh else (("Jumped", jumps), ("Running", runs))):
            d.drop(columns=["is_jump", "is_run"]).to_excel(w, sheet_name=name, index=False)
            w.sheets[name].freeze_panes = "B2"
    g = groups(jumps, c["GROUP_MIN"])
    if hh:
        top = ", ".join(f"{t} {n}d" for t, n in zip(jumps["Ticker"][:10], jumps["HHHLdays"]))
        text = f"{len(jumps)} stocks with {least}+ days of higher highs and higher lows{', one missed day allowed' if skip else ''}." + (f" Most: {', '.join(k for k, _ in g[:3])}." if g else "")
    else:
        top = ", ".join(f"{t} +{x:.0f}%" for t, x in zip(jumps["Ticker"][:10], jumps["Day%"]))
        text = f"{len(jumps)} jumped, {len(runs)} running." + (f" Together: {', '.join(k for k, _ in g[:3])}." if g else "")
    text += f" {top}" if top else ""
    print(f"[{mode}] {last:%d %b %Y}: {text}\n[{mode}] {path}\n[{mode}] {xl}")
    if notify:
        notify(phone, title=f"{'HH+HL, one miss allowed' if skip else 'HH+HL' if hh else 'Big jumps'} {last:%d %b}", message=text)
    return jumps, runs, path
