"""
Reversal backtests on S&P 500 stocks, long only, daily bars. Rules frozen 2026-12-08.

Common: stock in the S&P 500 on that date (point-in-time), beta < 2 (252d vs SPY,
up to yesterday), 20-day average volume >= 2M shares, price >= $5. Max 5 positions
per strategy, 20% of equity each. Fills at the closing / opening auction:
commission 0.01% per side, no slippage. Earnings dates with unknown history are kept
(excluding them would drop many delisted stocks = survivorship bias); a check row
shows the result when they are excluded.

A  Overnight bounce: buy at the close, sell at the next open. No earnings on the
   previous, same or next trading day.
   A-main : day's drop 1.5x-4x ATR14 (% of price), no more than half of the drop came
            from the opening gap; rank by drop in ATR units, take top 5
   A-5%   : the 5 biggest drops that are not larger than 5% (user's simple cap)
   A-vol  : A-main + today's volume <= 3x the 20-day average
   NOTE   : this stage ranks on the official close; live trading would rank at 15:50.

C  Pullback in an uptrend: close > 200-day SMA, 3-day drop >= 2x ATR14, no earnings
   from 3 trading days before to 5 after; rank by 3-day drop in ATR units. Buy at the
   close; sell at the first close above the 5-day SMA, or at the 5th close.

Pre-registered extra test: A-main split by VIX above / below its 1-year median.
Pass criteria (in-sample 2016-2025): avg > 0, t >= 2, >= 70% of years positive;
plus 2026 (held out) positive.
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("reversal")
COMM = 0.0001
MAX_POS = 5


# --------------------------------------------------------------------------- features

def features(daily: pd.DataFrame, snaps=None, earn: dict | None = None):
    spy = daily[daily["symbol"] == "SPY"].set_index("date")["close"].sort_index()
    cal = list(spy.index)
    pos = {d: i for i, d in enumerate(cal)}
    spy_ret = spy.pct_change()
    out = []
    for _, g in daily.groupby("symbol", sort=False):
        g = g.sort_values("date").copy()
        c = g["close"]
        pc = c.shift(1)
        tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
        g["prev_close"] = pc
        g["atr_pct"] = tr.rolling(14).mean().shift(1) / pc
        g["adv20"] = g["volume"].rolling(20).mean().shift(1)
        r = pd.Series(c.pct_change().to_numpy())
        sr = pd.Series(spy_ret.reindex(g["date"]).to_numpy())
        g["beta"] = (r.rolling(252, min_periods=120).cov(sr) / sr.rolling(252, min_periods=120).var()).shift(1).to_numpy()
        g["sma200"] = c.rolling(200).mean()
        g["sma5"] = c.rolling(5).mean()
        g["day_ret"] = c / pc - 1
        g["gap"] = g["open"] / pc - 1
        g["vol_ratio"] = g["volume"] / g["adv20"]
        g["ret3"] = c / c.shift(3) - 1
        g["next_open"] = g["open"].shift(-1)
        g["next_date"] = g["date"].shift(-1)
        out.append(g)
    F = pd.concat(out, ignore_index=True)
    F["i"] = F["date"].map(pos)
    F = F[F["i"].notna()].copy()
    F["i"] = F["i"].astype(int)
    nxt = {cal[k]: cal[k + 1] for k in range(len(cal) - 1)}
    F["next_ok"] = F["next_date"] == F["date"].map(nxt)

    if snaps is not None:
        from orb_gap.data_orb_gap import members_on
        cache = {}
        F["member"] = [s in cache.setdefault(d, members_on(snaps, d)) for s, d in zip(F["symbol"], F["date"])]
    else:
        F["member"] = F["symbol"] != "SPY"
    F.loc[F["symbol"] == "SPY", "member"] = False

    base = F["member"] & (F["beta"] < 2) & (F["adv20"] >= 2e6) & (F["prev_close"] >= 5)
    F["base"] = base
    earn = earn or {}
    E = set()
    cal_arr = np.array(cal, dtype="datetime64[D]")
    for s, ds in earn.items():
        for d in ds:
            k = int(np.searchsorted(cal_arr, np.datetime64(d, "D")))
            E.add((s, k))
    F["earn_known"] = F["symbol"].map(lambda s: bool(earn.get(s)))
    sub = F[base]
    F["earn_A"] = False
    F["earn_C"] = False
    F.loc[sub.index, "earn_A"] = [any((s, i + k) in E for k in (-1, 0, 1)) for s, i in zip(sub["symbol"], sub["i"])]
    F.loc[sub.index, "earn_C"] = [any((s, i + k) in E for k in range(-3, 6)) for s, i in zip(sub["symbol"], sub["i"])]
    return F, cal


# --------------------------------------------------------------------------- strategies

def strat_A(F: pd.DataFrame, variant: str) -> pd.DataFrame:
    b = F[F["base"] & F["next_ok"] & F["next_open"].notna() & (F["day_ret"] < 0) & ~F["earn_A"]]
    if variant in ("main", "vol"):
        datr = -b["day_ret"] / b["atr_pct"]
        gshare = (-b["gap"].clip(upper=0)) / (-b["day_ret"])
        m = (datr >= 1.5) & (datr <= 4) & (gshare <= 0.5)
        if variant == "vol":
            m &= b["vol_ratio"] <= 3
        b = b[m].assign(score=datr[m])
    elif variant == "cap5":
        b = b[b["day_ret"] >= -0.05].assign(score=-b["day_ret"])
    else:
        raise ValueError(variant)
    p = b.sort_values("score", ascending=False).groupby("date").head(MAX_POS)
    return p.assign(ret=p["next_open"] / p["close"] - 1 - 2 * COMM).sort_values("date")


def strat_C(F: pd.DataFrame, cal: list) -> pd.DataFrame:
    b = F[F["base"] & (F["close"] > F["sma200"]) & (F["ret3"] <= -2 * F["atr_pct"]) & ~F["earn_C"]]
    b = b.assign(score=-b["ret3"] / b["atr_pct"])
    cands = {d: g.sort_values("score", ascending=False) for d, g in b.groupby("date")}
    close = F.pivot_table(index="date", columns="symbol", values="close").reindex(cal)
    sma5 = F.pivot_table(index="date", columns="symbol", values="sma5").reindex(cal)
    cl, s5 = close.to_numpy(), sma5.to_numpy()
    col = {s: j for j, s in enumerate(close.columns)}
    open_pos, trades = {}, []
    for i, d in enumerate(cal):
        for sym, p in list(open_pos.items()):
            j = col[sym]
            px = cl[i, j]
            held = i - p["i"]
            if np.isnan(px):
                if held >= 10:  # stopped trading (delisted / missing): exit at last known close
                    trades.append(dict(p, exit_date=d, exit=p["last"], held=held, reason="no_data"))
                    del open_pos[sym]
                continue
            p["last"] = px
            if px > s5[i, j] or held >= 5:
                trades.append(dict(p, exit_date=d, exit=px, held=held, reason="sma5" if px > s5[i, j] else "time"))
                del open_pos[sym]
        g = cands.get(d)
        if g is not None:
            for r in g.itertuples(index=False):
                if len(open_pos) >= MAX_POS:
                    break
                if r.symbol not in open_pos:
                    open_pos[r.symbol] = dict(symbol=r.symbol, date=d, i=i, entry=r.close, last=r.close,
                                              score=r.score, earn_known=r.earn_known)
    t = pd.DataFrame(trades)
    if t.empty:
        return t
    return t.assign(ret=t["exit"] / t["entry"] - 1 - 2 * COMM).drop(columns=["i", "last"])


# --------------------------------------------------------------------------- metrics

def daily_series(trades: pd.DataFrame, cal: list, date_col: str) -> pd.Series:
    """Portfolio return per trading day: each position = 1/MAX_POS of equity, booked on date_col."""
    s = trades.groupby(date_col)["ret"].sum() / MAX_POS if len(trades) else pd.Series(dtype=float)
    return s.reindex(cal, fill_value=0.0)


def stats(trades: pd.DataFrame, series: pd.Series, period: tuple[date, date], date_col: str, t_on: str) -> dict:
    a, b = period
    tr = trades[(trades[date_col] >= a) & (trades[date_col] <= b)] if len(trades) else trades
    s = series[(series.index >= a) & (series.index <= b)]
    if len(tr) == 0 or len(s) == 0:
        return dict(n=0)
    if t_on == "nights":
        x = tr.groupby(date_col)["ret"].sum() / MAX_POS
    else:
        x = tr["ret"]
    t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 and x.std() > 0 else np.nan
    eq = (1 + s).cumprod()
    yrs = len(s) / 252
    years = s.groupby(pd.Index([d.year for d in s.index])).apply(lambda v: (1 + v).prod() - 1)
    return dict(n=len(tr), win=(tr["ret"] > 0).mean(), avg=tr["ret"].mean(), t=t,
                total=eq.iloc[-1] - 1, cagr=eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
                maxdd=(eq / eq.cummax() - 1).min(), years=years, pos_years=(years > 0).mean(),
                worst=tr["ret"].min())


def passes(a: dict, b: dict) -> dict:
    return {"avg > 0": a.get("avg", 0) > 0, "t ≥ 2": (a.get("t") or 0) >= 2,
            "≥70% years up": a.get("pos_years", 0) >= 0.7, "2026 positive": b.get("avg", 0) > 0}


def run(daily, snaps, earn, vix, start, end, is_end):
    F, cal = features(daily, snaps, earn)
    cal = [d for d in cal if start <= d <= end]
    F = F[(F["date"] >= start) & (F["date"] <= end)]
    P_IS, P_OOS = (start, is_end), (date(is_end.year + 1, 1, 1), end)
    res = dict(start=start, end=end, is_end=is_end, rows=[], series={}, checks=[], vix=None, n_symbols=int(daily["symbol"].nunique()) - 1)

    def add(name, trades, date_col, t_on, desc):
        s = daily_series(trades, cal, date_col)
        a, b = stats(trades, s, P_IS, date_col, t_on), stats(trades, s, P_OOS, date_col, t_on)
        res["rows"].append(dict(name=name, desc=desc, is_=a, oos=b, ok=passes(a, b)))
        res["series"][name] = s
        return trades, s

    A = {}
    A["main"], _ = add("A-main", strat_A(F, "main"), "date", "nights", "drop 1.5–4× ATR, ≤ half from gap, no earnings")
    A["cap5"], _ = add("A-5%", strat_A(F, "cap5"), "date", "nights", "5 biggest drops ≤ 5%, no earnings")
    A["vol"], _ = add("A-vol", strat_A(F, "vol"), "date", "nights", "A-main + volume ≤ 3× normal")
    C, _ = add("C", strat_C(F, cal), "exit_date", "trades", "pullback in uptrend, exit > SMA5 or 5 days")
    res["trades"] = dict(A_main=A["main"], A_cap5=A["cap5"], A_vol=A["vol"], C=C)

    spy = F[F["symbol"] == "SPY"].set_index("date")
    spy_on = (spy["next_open"] / spy["close"] - 1 - 2 * COMM).reindex(cal).fillna(0)
    spy_day = spy["close"].reindex(cal).pct_change().fillna(0)
    res["context"] = {"SPY overnight": spy_on, "SPY buy & hold": spy_day}

    # VIX split (pre-registered): VIX at yesterday's close vs median of the prior 252 closes
    if vix is not None and len(vix):
        v = pd.Series(vix).sort_index()
        hi = (v > v.rolling(252, min_periods=120).median()).shift(1)
        m = A["main"].assign(hi=A["main"]["date"].map(hi))
        rows = []
        for lab, sel in [("VIX above 1-yr median", m["hi"] == True), ("VIX below 1-yr median", m["hi"] == False)]:  # noqa: E712
            tr = m[sel]
            s = daily_series(tr, cal, "date")
            rows.append((lab, stats(tr, s, P_IS, "date", "nights"), stats(tr, s, P_OOS, "date", "nights")))
        res["vix"] = rows

    # weekday analysis (pre-registered 2026-12-08, before results were seen)
    def wd(tr, col):
        return pd.to_datetime(tr[col]).dt.dayofweek if len(tr) else pd.Series(dtype=int)
    res["weekday"] = []
    for name, tr, col, t_on in [("A-main", A["main"], "date", "nights"), ("C", C, "exit_date", "trades")]:
        for k, lab in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
            sel = tr[wd(tr, "date") == k] if len(tr) else tr
            s = daily_series(sel, cal, col)
            a, b = stats(sel, s, P_IS, col, t_on), stats(sel, s, P_OOS, col, t_on)
            yrs = a.get("years")
            res["weekday"].append((f"{name} · entry on {lab}", a, b))
    for lab, keep in [("A-main without Fridays", [0, 1, 2, 3]), ("A-main without Mondays and Fridays", [1, 2, 3])]:
        sel = A["main"][wd(A["main"], "date").isin(keep)]
        s = daily_series(sel, cal, "date")
        res["weekday"].append((lab, stats(sel, s, P_IS, "date", "nights"), stats(sel, s, P_OOS, "date", "nights")))

    # robustness checks (not used for decisions)
    am = A["main"]
    for lab, tr in [("A-main, excluding nights moving more than ±25% (data errors / takeovers)", am[am["ret"].abs() <= 0.25]),
                    ("A-main, excluding stocks with no earnings history", am[am["earn_known"]])]:
        s = daily_series(tr, cal, "date")
        res["checks"].append((lab, stats(tr, s, P_IS, "date", "nights"), stats(tr, s, P_OOS, "date", "nights")))
    res["unknown_earn_share"] = {k: float((~v["earn_known"]).mean()) if len(v) else 0 for k, v in res["trades"].items()}
    return res


# --------------------------------------------------------------------------- report

def _p(v, d=2, sign=True):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v * 100:+.{d}f}%" if sign else f"{v * 100:.{d}f}%"


def _cls(v):
    return "pos" if (v or 0) > 0 else "neg"


SER_COLORS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)"]
EXTRA_CSS = """
.viz-root{--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#888}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#9c9c9c}}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:6px 0}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.ok{color:var(--pos);font-weight:600} .no{color:var(--neg)}
"""

CHART_JS = r"""
document.querySelectorAll('.eqchart').forEach(el=>{
 const D=JSON.parse(el.dataset.json), W=el.clientWidth||1000, H=320, m={l:52,r:16,t:14,b:28}, iw=W-m.l-m.r, ih=H-m.t-m.b;
 const n=D.dates.length; let lo=Infinity,hi=-Infinity; D.series.forEach(s=>s.v.forEach(v=>{lo=Math.min(lo,v);hi=Math.max(hi,v)}));
 lo=Math.min(lo,1); hi=Math.max(hi,1); lo=Math.max(lo,1e-3); const L=Math.log, pad=(L(hi)-L(lo))*0.06, a0=L(lo)-pad, a1=L(hi)+pad;
 const X=i=>m.l+i*iw/Math.max(n-1,1), Y=v=>m.t+ih-(L(v)-a0)/(a1-a0)*ih, ns='http://www.w3.org/2000/svg';
 const svg=document.createElementNS(ns,'svg'); svg.setAttribute('width',W); svg.setAttribute('height',H);
 svg.setAttribute('role','img'); svg.setAttribute('aria-label','Growth of 1 dollar per strategy, log scale');
 const mk=(t,a)=>{const e=document.createElementNS(ns,t);for(const k in a)e.setAttribute(k,a[k]);svg.appendChild(e);return e};
 let ticks=[]; for(let k=-3;k<=4;k++) [1,2,5].forEach(b=>{const v=b*Math.pow(10,k); if(L(v)>=a0&&L(v)<=a1) ticks.push(v)});
 if(ticks.length<3){ticks=[]; const st=(Math.exp(a1)-Math.exp(a0))/4; for(let i=0;i<=4;i++) ticks.push(+(Math.exp(a0)+i*st).toPrecision(2));}
 ticks.forEach(v=>{ mk('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:'var(--grid)','stroke-width':Math.abs(v-1)<1e-9?1.6:1});
   const t=mk('text',{x:m.l-6,y:Y(v)+4,'text-anchor':'end','font-size':11,fill:'var(--text-secondary)'}); t.textContent='$'+v; });
 if(D.split>0&&D.split<n){const x=X(D.split); mk('line',{x1:x,x2:x,y1:m.t,y2:H-m.b,stroke:'var(--text-secondary)','stroke-dasharray':'4 4'});
   const a=mk('text',{x:x-6,y:m.t+10,'text-anchor':'end','font-size':11,fill:'var(--text-secondary)'});a.textContent='in-sample';
   const b=mk('text',{x:x+6,y:m.t+10,'font-size':11,fill:'var(--text-secondary)'});b.textContent='2026';}
 [0,Math.floor(n/3),Math.floor(2*n/3),n-1].forEach((i,k)=>{const t=mk('text',{x:X(i),y:H-8,'text-anchor':k===0?'start':k===3?'end':'middle','font-size':11,fill:'var(--text-secondary)'});t.textContent=D.dates[i];});
 D.series.forEach(s=>mk('path',{d:s.v.map((v,i)=>(i?'L':'M')+X(i).toFixed(1)+','+Y(v).toFixed(1)).join(''),fill:'none',stroke:s.c,'stroke-width':s.dash?1.5:2,'stroke-dasharray':s.dash?'4 3':'', 'stroke-linejoin':'round'}));
 const cross=mk('line',{y1:m.t,y2:H-m.b,stroke:'var(--text-secondary)',visibility:'hidden'});
 const hit=mk('rect',{x:m.l,y:m.t,width:iw,height:ih,fill:'transparent'}); el.appendChild(svg);
 const tip=document.createElement('div'); tip.className='tip'; tip.style.cssText='position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);border-radius:6px;padding:6px 9px;font-size:12px;display:none;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.12)'; el.appendChild(tip);
 hit.addEventListener('mousemove',ev=>{const r=svg.getBoundingClientRect(); const i=Math.max(0,Math.min(n-1,Math.round((ev.clientX-r.left-m.l)/iw*(n-1)))); const x=X(i);
   cross.setAttribute('x1',x);cross.setAttribute('x2',x);cross.setAttribute('visibility','visible');
   tip.innerHTML='<b>'+D.dates[i]+'</b>'+D.series.map(s=>`<br><span style="display:inline-block;width:10px;height:3px;background:${s.c};vertical-align:middle;margin-right:5px"></span>${s.n}: $${s.v[i].toFixed(2)}`).join('');
   tip.style.display='block'; tip.style.left=Math.min(x+12,W-200)+'px'; tip.style.top='10px';});
 hit.addEventListener('mouseleave',()=>{tip.style.display='none';cross.setAttribute('visibility','hidden');});
});
"""


def _chart(series: dict[str, pd.Series], split_date: date, dashed=()) -> str:
    names = list(series)
    df = pd.DataFrame({k: (1 + v).cumprod() for k, v in series.items()})
    df.index = pd.to_datetime(df.index)
    wk = df.resample("W-FRI").last().dropna(how="all")
    split = int((wk.index.date <= split_date).sum())
    data = dict(dates=[d.strftime("%Y-%m-%d") for d in wk.index], split=split,
                series=[dict(n=k, c=SER_COLORS[i % 5], dash=k in dashed, v=[round(float(x), 4) for x in wk[k].ffill().fillna(1)])
                        for i, k in enumerate(names)])
    legend = "".join(f"<span><i style='background:{SER_COLORS[i % 5]}'></i>{html.escape(k)}</span>" for i, k in enumerate(names))
    return (f"<div class=legend>{legend}</div><div class=eqchart style='position:relative' "
            f"data-json='{html.escape(json.dumps(data), quote=True)}'></div>")


def write_report(res: dict, out: Path) -> None:
    from orb_gap.backtest_orb_gap import CSS

    out.parent.mkdir(parents=True, exist_ok=True)
    esc = html.escape
    P = [f"<!DOCTYPE html><html><head><meta charset=utf-8><title>Reversal backtest</title><style>{CSS}{EXTRA_CSS}</style></head>"
         f"<body><div class=viz-root><h1>Reversal strategies — S&amp;P 500, long only</h1>"
         f"<div class=sub>{res['start']} → {res['end']} · in-sample to {res['is_end']}, 2026 held out · "
         f"{res['n_symbols']} symbols (point-in-time membership) · generated {datetime.now():%Y-%m-%d %H:%M}</div>"]
    P.append("<div class=box><b>Rules were fixed before this run.</b> A buys at the close and sells at the next open; "
             "C holds up to 5 days. Max 5 positions × 20% of equity per strategy; auction fills, commission 0.01%/side. "
             "<b>A ranks on the final close</b> — live you'd rank at 15:50, so treat A as an upper bound until that check is done.</div>")

    head = ("<tr><th></th><th></th><th class=grp colspan=7>In-sample</th><th class=grp colspan=4>2026 (held out)</th><th></th></tr>"
            "<tr><th>Strategy</th><th>Rule</th><th>Trades</th><th>Win</th><th>Avg/trade</th><th>t</th><th>CAGR</th><th>Max DD</th>"
            "<th>Years up</th><th>Trades</th><th>Avg/trade</th><th>t</th><th>Return</th><th>Pass</th></tr>")
    P.append("<h2>Results</h2><table>" + head)
    for r in res["rows"]:
        a, b = r["is_"], r["oos"]
        ok = all(r["ok"].values())
        fails = ", ".join(k for k, v in r["ok"].items() if not v)
        P.append(f"<tr><td><b>{esc(r['name'])}</b></td><td style='white-space:normal;text-align:left'>{esc(r['desc'])}</td>"
                 + (f"<td>{a['n']:,}</td><td>{a['win']:.0%}</td><td class={_cls(a['avg'])}>{_p(a['avg'], 3)}</td><td>{a['t']:.2f}</td>"
                    f"<td>{_p(a['cagr'], 1)}</td><td>{_p(a['maxdd'], 1)}</td><td>{a['pos_years']:.0%}</td>" if a.get("n") else "<td colspan=7>no trades</td>")
                 + (f"<td>{b['n']:,}</td><td class={_cls(b['avg'])}>{_p(b['avg'], 3)}</td><td>{b['t']:.2f}</td><td>{_p(b['total'], 1)}</td>" if b.get("n") else "<td colspan=4>–</td>")
                 + (f"<td class=ok>PASS</td>" if ok else f"<td class=no style='white-space:normal'>fails: {esc(fails)}</td>") + "</tr>")
    P.append("</table><div class=sub>t-stat: A on nightly portfolio returns, C on trade returns. Pass = in-sample avg &gt; 0, t ≥ 2, "
             "≥ 70% of years positive, and 2026 positive.</div>")

    years = sorted({y for r in res["rows"] for y in (r["is_"].get("years", pd.Series()).index.tolist() + r["oos"].get("years", pd.Series()).index.tolist())})
    P.append("<h2>Return by year</h2><table><tr><th>Strategy</th>" + "".join(f"<th>{y}</th>" for y in years) + "</tr>")
    for r in res["rows"]:
        yr = pd.concat([r["is_"].get("years", pd.Series(dtype=float)), r["oos"].get("years", pd.Series(dtype=float))])
        P.append(f"<tr><td>{esc(r['name'])}</td>" + "".join(f"<td class={_cls(yr.get(y))}>{_p(yr.get(y), 1)}</td>" for y in years) + "</tr>")
    for k, s in res["context"].items():
        yr = s.groupby(pd.Index([d.year for d in s.index])).apply(lambda v: (1 + v).prod() - 1)
        P.append(f"<tr><td style='color:var(--text-secondary)'>{esc(k)} (context)</td>" + "".join(f"<td>{_p(yr.get(y), 1)}</td>" for y in years) + "</tr>")
    P.append("</table><div class=sub>Strategy rows assume 100% of equity spread over up to 5 positions; days with fewer signals hold cash.</div>")

    ser = {r["name"]: res["series"][r["name"]] for r in res["rows"]}
    ser["SPY overnight"] = res["context"]["SPY overnight"]
    P.append("<h2>Growth of $1 (log scale)</h2>" + _chart(ser, res["is_end"], dashed=("SPY overnight",)))

    def mini(title, rows, note=""):
        P.append(f"<h2>{esc(title)}</h2><table><tr><th></th><th>IS trades</th><th>IS avg</th><th>IS t</th><th>IS CAGR</th><th>IS years up</th>"
                 f"<th>2026 trades</th><th>2026 avg</th><th>2026 t</th></tr>")
        for lab, a, b in rows:
            P.append(f"<tr><td style='white-space:normal'>{esc(lab)}</td>"
                     + (f"<td>{a['n']:,}</td><td class={_cls(a['avg'])}>{_p(a['avg'], 3)}</td><td>{a['t']:.2f}</td><td>{_p(a['cagr'], 1)}</td><td>{a['pos_years']:.0%}</td>" if a.get("n") else "<td colspan=5>–</td>")
                     + (f"<td>{b['n']:,}</td><td class={_cls(b['avg'])}>{_p(b['avg'], 3)}</td><td>{b['t']:.2f}</td>" if b.get("n") else "<td colspan=3>–</td>") + "</tr>")
        P.append("</table>" + (f"<div class=sub>{note}</div>" if note else ""))

    if res["vix"]:
        mini("A-main by market fear (pre-registered test)", res["vix"], "VIX at the previous close vs the median of the prior 252 closes.")
    mini("By entry weekday (pre-registered check)", res["weekday"],
         "Drop a day only if it is clearly worse in-sample, worse in most individual years, and 2026 agrees. "
         "Friday entries for A hold over the weekend.")
    mini("Robustness checks (A-main)", res["checks"],
         "Checks only — not used to choose rules. Share of trades with no earnings history: "
         + ", ".join(f"{k} {v:.0%}" for k, v in res["unknown_earn_share"].items()))
    P.append(f"<script>{CHART_JS}</script></div></body></html>")
    doc = "".join(P).replace("<table", "<div class=tw><table").replace("</table>", "</table></div>")
    out.write_text(doc, encoding="utf-8")


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    from . import data_rev as data

    p = argparse.ArgumentParser(description="Reversal strategies backtest (daily bars)")
    p.add_argument("--start", default="2016-01-04")
    p.add_argument("--end", default=None, help="default: yesterday")
    p.add_argument("--is-end", default="2025-12-31")
    p.add_argument("--cache-dir", default="data/reversal_cache")
    p.add_argument("--out", default="reports/reversal_backtest.html")
    p.add_argument("--open", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    start = date.fromisoformat(a.start)
    end = date.fromisoformat(a.end) if a.end else (pd.Timestamp.now(tz="America/New_York").normalize() - pd.Timedelta(days=1)).date()
    is_end = date.fromisoformat(a.is_end)
    cache = Path(a.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    client = data.get_client()
    snaps = data.load_pit_membership(start, end)
    syms = sorted(set().union(*(s for _, s in snaps)) - {"SPY"})
    log.info("%d symbols were in the S&P 500 at some point in the window", len(syms))
    daily = data.load_daily_all(client, syms, start, end, cache)
    have = sorted(set(daily["symbol"]) - {"SPY"})
    earn = data.load_earnings_long(have, cache)
    try:
        vix = data.load_vix(start, end, cache)
    except Exception as e:
        log.warning("VIX download failed (%s); skipping VIX split", e)
        vix = None
    log.info("running backtests")
    res = run(daily, snaps, earn, vix, start, end, is_end)
    out = Path(a.out)
    write_report(res, out)
    for k, t in res["trades"].items():
        if len(t):
            t.to_csv(out.with_name(out.stem + f".{k}.csv"), index=False)
    log.info("report: %s", out.resolve())
    if a.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
