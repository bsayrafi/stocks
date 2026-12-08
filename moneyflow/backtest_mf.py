"""
Follow-the-money backtest: buy the S&P 500 stocks money is flowing into. Monthly
rebalance, long only, daily bars. Rules frozen 2026-12-08, before any results.

Eligible each month-end: in the S&P 500 on that date (point-in-time), price >= $5,
20-day average volume >= 1M shares, close above its 50-day average (trend filter).

Signals (computed from data up to the rebalance close):
  ACC    accumulation: volume on up days / volume on down days, last 50 days
  CMF    Chaikin money flow, 50 days: sum(((C-L)-(H-C))/(H-L) * V) / sum(V)
  SURGE  20-day / 120-day average dollar volume, only stocks up over the last 3 months
  MOM    control: 12-1 month price momentum (classic "leaders" signal)

Portfolio: top 10 by signal, equal weight, rebalanced at each month-end close, held to
the next month-end close. Costs 0.05% per side on traded weight. A stock that stops
trading mid-month is closed at its last price.

Judged against SPY and against an equal-weight portfolio of all eligible stocks, by
monthly alpha (regression on SPY). Also decile tests: every eligible stock sorted into
10 groups by the signal, average next-month return per group.

Pass (in-sample 2017-2025; Alpaca history starts 2016, signals need up to 12 months): alpha vs SPY > 0 with t >= 2, beats SPY in >= 60% of years,
top-minus-bottom decile spread positive with t >= 2; and 2026 alpha > 0.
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

log = logging.getLogger("moneyflow")
TOP_N = 10
COST = 0.0005
SIGNALS = {
    "ACC": "Accumulation: up-day volume ÷ down-day volume, 50 days",
    "CMF": "Chaikin money flow, 50 days",
    "SURGE": "Dollar-volume surge (20d ÷ 120d), stock up over 3 months",
    "MOM": "Control: 12-1 month price momentum",
}


# --------------------------------------------------------------------------- data

def pivots(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    P = {k: d.pivot_table(index="date", columns="symbol", values=k) for k in ("open", "high", "low", "close", "volume")}
    cal = P["close"]["SPY"].dropna().index
    return {k: v.reindex(cal) for k, v in P.items()}


def signals(P: dict) -> dict[str, pd.DataFrame]:
    c, h, l, v = P["close"], P["high"], P["low"], P["volume"]
    up = (c.diff() > 0)
    dn = (c.diff() < 0)
    upv = v.where(up, 0).rolling(50, min_periods=40).sum()
    dnv = v.where(dn, 0).rolling(50, min_periods=40).sum()
    acc = upv / dnv.replace(0, np.nan)
    rng = (h - l).replace(0, np.nan)
    mfm = (((c - l) - (h - c)) / rng).fillna(0)
    cmf = (mfm * v).rolling(50, min_periods=40).sum() / v.rolling(50, min_periods=40).sum()
    dv = c * v
    surge = dv.rolling(20, min_periods=15).mean() / dv.rolling(120, min_periods=90).mean()
    surge = surge.where(c / c.shift(63) - 1 > 0)
    mom = c.shift(21) / c.shift(252) - 1
    return {"ACC": acc, "CMF": cmf, "SURGE": surge, "MOM": mom}


def month_ends(idx: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(idx, index=idx)
    return list(s.groupby([idx.year, idx.month]).max())


# --------------------------------------------------------------------------- backtest

def run(daily: pd.DataFrame, snaps=None, start=date(2017, 1, 1), end=None, is_end=date(2025, 12, 31)):
    P = pivots(daily)
    S = signals(P)
    c, v = P["close"], P["volume"]
    sma50 = c.rolling(50).mean()
    adv20 = v.rolling(20).mean()
    cff = c.ffill(limit=None)
    me = [d for d in month_ends(c.index) if d.date() >= date(start.year, start.month, 1) - pd.Timedelta(days=31)]
    if end:
        me = [d for d in me if d.date() <= end]
    syms = [s for s in c.columns if s != "SPY"]

    def members(d):
        if snaps is None:
            return set(syms)
        from bisect import bisect_right
        i = bisect_right([x[0] for x in snaps], d.date()) - 1
        return snaps[max(i, 0)][1]

    months, port = [], {k: [] for k in SIGNALS}
    deciles = {k: [] for k in SIGNALS}
    prev_w = {k: pd.Series(dtype=float) for k in SIGNALS}
    holdings = {k: [] for k in SIGNALS}
    for t0, t1 in zip(me[:-1], me[1:]):
        if t1.date() < start:
            continue
        mem = members(t0)
        cols = [s for s in syms if s in mem]
        px0 = c.loc[t0, cols]
        elig = px0.notna() & (px0 >= 5) & (adv20.loc[t0, cols] >= 1e6)
        trend = px0 > sma50.loc[t0, cols]
        # next-month return; a stock that stops trading is closed at its last price
        last = cff.loc[:t1, cols].iloc[-1]
        r = last / px0 - 1
        r = r.where(px0.notna())
        ew = r[elig].mean()
        spy = c.loc[t1, "SPY"] / c.loc[t0, "SPY"] - 1
        months.append(dict(date=t1, spy=spy, ew=ew, ew_trend=r[elig & trend].mean(), n_elig=int(elig.sum())))
        for k, sig in S.items():
            s0 = sig.loc[t0, cols]
            ok = elig & trend & s0.notna()
            pick = s0[ok].sort_values(ascending=False).head(TOP_N).index
            w = pd.Series(1 / len(pick), index=pick) if len(pick) else pd.Series(dtype=float)
            turn = (w.reindex(w.index.union(prev_w[k].index), fill_value=0)
                    - prev_w[k].reindex(w.index.union(prev_w[k].index), fill_value=0)).abs().sum()
            gross = float((r.reindex(pick).fillna(0) * w).sum()) if len(pick) else 0.0
            port[k].append(gross - COST * turn)
            # drifted weights become next month's starting weights
            drift = w * (1 + r.reindex(pick).fillna(0))
            prev_w[k] = drift / drift.sum() if drift.sum() > 0 else w
            holdings[k].append((t1, list(pick)))
            # deciles on all eligible stocks (no trend filter): pure signal test
            sd = s0[elig & s0.notna()]
            if len(sd) >= 100:
                q = pd.qcut(sd.rank(method="first"), 10, labels=False)
                dr = r.reindex(sd.index).groupby(q).mean()
                deciles[k].append(dict(date=t1, **{f"d{int(i) + 1}": dr.get(i, np.nan) for i in range(10)}))
    M = pd.DataFrame(months).set_index("date")
    for k in SIGNALS:
        M[k] = port[k]
    D = {k: pd.DataFrame(v).set_index("date") for k, v in deciles.items()}
    return dict(M=M, D=D, holdings=holdings, is_end=pd.Timestamp(is_end), start=start,
                end=M.index[-1].date() if len(M) else None)


# --------------------------------------------------------------------------- metrics

def perf(r: pd.Series, spy: pd.Series) -> dict:
    r, spy = r.dropna(), spy.reindex(r.dropna().index)
    if len(r) < 3:
        return dict(n=len(r))
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    X = np.vstack([np.ones(len(r)), spy.to_numpy()]).T
    beta_hat, *_ = np.linalg.lstsq(X, r.to_numpy(), rcond=None)
    resid = r.to_numpy() - X @ beta_hat
    se = math.sqrt((resid ** 2).sum() / (len(r) - 2) * np.linalg.inv(X.T @ X)[0, 0])
    yr = r.groupby(r.index.year).apply(lambda v: (1 + v).prod() - 1)
    yspy = spy.groupby(spy.index.year).apply(lambda v: (1 + v).prod() - 1)
    return dict(n=len(r), cagr=eq.iloc[-1] ** (1 / yrs) - 1, vol=r.std() * math.sqrt(12),
                sharpe=r.mean() / r.std() * math.sqrt(12) if r.std() > 0 else np.nan,
                maxdd=(eq / eq.cummax() - 1).min(), alpha=beta_hat[0] * 12, beta=beta_hat[1],
                t_alpha=beta_hat[0] / se if se > 0 else np.nan, years=yr, beat_spy=(yr > yspy.reindex(yr.index)).mean(),
                total=eq.iloc[-1] - 1)


def spread(Dk: pd.DataFrame) -> dict:
    if Dk.empty:
        return dict(n=0)
    s = (Dk["d10"] - Dk["d1"]).dropna()
    return dict(n=len(s), avg=s.mean(), t=s.mean() / (s.std() / math.sqrt(len(s))) if len(s) > 2 else np.nan,
                deciles=[Dk[f"d{i}"].mean() for i in range(1, 11)])


def evaluate(res: dict) -> dict:
    M, D, ie = res["M"], res["D"], res["is_end"]
    IS, OOS = M[M.index <= ie], M[M.index > ie]
    out = {}
    for k in list(SIGNALS) + ["ew", "ew_trend"]:
        a, b = perf(IS[k], IS["spy"]), perf(OOS[k], OOS["spy"])
        out[k] = dict(is_=a, oos=b)
        if k in SIGNALS:
            out[k]["dec_is"] = spread(D[k][D[k].index <= ie])
            out[k]["dec_oos"] = spread(D[k][D[k].index > ie])
            out[k]["ok"] = {"alpha t ≥ 2": (a.get("t_alpha") or 0) >= 2 and a.get("alpha", 0) > 0,
                            "beats SPY ≥ 60% of years": a.get("beat_spy", 0) >= 0.6,
                            "decile spread t ≥ 2": (out[k]["dec_is"].get("t") or 0) >= 2 and out[k]["dec_is"].get("avg", 0) > 0,
                            "2026 alpha > 0": b.get("alpha", -1) > 0}
    out["spy"] = dict(is_=perf(IS["spy"], IS["spy"]), oos=perf(OOS["spy"], OOS["spy"]))
    return out


# --------------------------------------------------------------------------- report

def write_report(res: dict, ev: dict, out: Path, note: str = "") -> None:
    from orb_gap.backtest_orb_gap import CSS
    from reversal.backtest_rev import EXTRA_CSS, CHART_JS, _chart

    p = lambda v, d=1: "–" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:+.{d}f}%"
    cls = lambda v: "pos" if (v or 0) > 0 else "neg"
    esc = html.escape
    M = res["M"]
    names = {**SIGNALS, "ew": "Equal-weight, all eligible S&P 500 stocks", "ew_trend": "Equal-weight, eligible and above 50-day average", "spy": "SPY"}
    H = [f"<!DOCTYPE html><html><head><meta charset=utf-8><title>Follow the money backtest</title><style>{CSS}{EXTRA_CSS}</style></head>"
         f"<body><div class=viz-root><h1>Follow the money — S&amp;P 500, monthly, long only</h1>"
         f"<div class=sub>{M.index[0].date()} → {M.index[-1].date()} month-ends · in-sample to {res['is_end'].date()}, 2026 held out · "
         f"top {TOP_N}, equal weight, cost {COST:.2%}/side · generated {datetime.now():%Y-%m-%d %H:%M}</div>"]
    if note:
        H.append(f"<div class=box>{note}</div>")
    H.append("<div class=box><b>Rules were fixed before this run.</b> Alpha = return not explained by SPY (monthly regression, annualised). "
             "Decile test sorts every eligible stock by the signal each month — it checks the signal itself, not just one portfolio.</div>")
    H.append("<h2>Results</h2><table><tr><th></th><th class=grp colspan=7>In-sample</th><th class=grp colspan=3>2026 (held out)</th><th></th></tr>"
             "<tr><th>Portfolio</th><th>CAGR</th><th>Max DD</th><th>Sharpe</th><th>Beta</th><th>Alpha/yr</th><th>t</th><th>Years beat SPY</th>"
             "<th>Return</th><th>Alpha/yr</th><th>t</th><th>Pass</th></tr>")
    for k in list(SIGNALS) + ["ew", "ew_trend", "spy"]:
        a, b = ev[k]["is_"], ev[k]["oos"]
        okc = ""
        if "ok" in ev[k]:
            ok = all(ev[k]["ok"].values())
            okc = "<td class=ok>PASS</td>" if ok else "<td class=no style='white-space:normal'>fails: " + esc(", ".join(x for x, y in ev[k]["ok"].items() if not y)) + "</td>"
        else:
            okc = "<td style='color:var(--text-secondary)'>benchmark</td>"
        H.append(f"<tr><td style='white-space:normal'><b>{esc(k.upper() if k in SIGNALS else '')}</b> {esc(names[k])}</td>"
                 + (f"<td>{p(a['cagr'])}</td><td>{p(a['maxdd'])}</td><td>{a['sharpe']:.2f}</td><td>{a['beta']:.2f}</td>"
                    + (f"<td class={cls(a['alpha'])}>{p(a['alpha'])}</td><td>{a['t_alpha']:.2f}</td><td>{a['beat_spy']:.0%}</td>" if k != "spy" else "<td>–</td><td>–</td><td>–</td>") if a.get("n", 0) >= 3 else "<td colspan=7>–</td>")
                 + ((f"<td>{p(b['total'])}</td><td class={cls(b['alpha'])}>{p(b['alpha'])}</td><td>{b['t_alpha']:.2f}</td>" if k != "spy" else f"<td>{p(b['total'])}</td><td>–</td><td>–</td>") if b.get("n", 0) >= 3 else "<td colspan=3>–</td>")
                 + okc + "</tr>")
    H.append("</table>")

    H.append("<h2>Decile test (all eligible stocks, next-month return)</h2><table><tr><th>Signal</th>"
             + "".join(f"<th>D{i}</th>" for i in range(1, 11)) + "<th>D10−D1 /mo</th><th>t</th><th>2026 D10−D1</th></tr>")
    for k in SIGNALS:
        a, b = ev[k]["dec_is"], ev[k]["dec_oos"]
        if not a.get("n"):
            continue
        H.append(f"<tr><td>{k}</td>" + "".join(f"<td>{p(x, 2)}</td>" for x in a["deciles"])
                 + f"<td class={cls(a['avg'])}>{p(a['avg'], 2)}</td><td>{a['t']:.2f}</td><td class={cls(b.get('avg'))}>{p(b.get('avg'), 2)}</td></tr>")
    H.append("</table><div class=sub>D1 = lowest signal, D10 = highest. A real money-flow effect should rise from D1 to D10.</div>")

    years = sorted(set(M.index.year))
    H.append("<h2>Return by year</h2><table><tr><th>Portfolio</th>" + "".join(f"<th>{y}</th>" for y in years) + "</tr>")
    for k in list(SIGNALS) + ["ew", "spy"]:
        yr = M[k].groupby(M.index.year).apply(lambda v: (1 + v).prod() - 1)
        H.append(f"<tr><td>{esc(k.upper())}</td>" + "".join(f"<td class={cls(yr.get(y))}>{p(yr.get(y))}</td>" for y in years) + "</tr>")
    H.append("</table>")
    ser = {k: M[k] for k in list(SIGNALS) + ["spy"]}
    ser = {k.upper(): pd.Series(v.to_numpy(), index=[d.date() for d in v.index]) for k, v in ser.items()}
    H.append("<h2>Growth of $1 (log scale)</h2>" + _chart(ser, res["is_end"].date(), dashed=("SPY",)))
    H.append(f"<script>{CHART_JS}</script></div></body></html>")
    doc = "".join(H).replace("<table", "<div class=tw><table").replace("</table>", "</table></div>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="Follow-the-money monthly backtest")
    ap.add_argument("--daily", default=None, help="daily bars pickle; default: newest data/reversal_cache/daily_all_*.pkl")
    ap.add_argument("--is-end", default="2025-12-31")
    ap.add_argument("--out", default="reports/moneyflow_backtest.html")
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    f = Path(a.daily) if a.daily else max(Path("data/reversal_cache").glob("daily_all_*.pkl"), key=lambda x: x.stat().st_mtime)
    daily = pd.read_pickle(f)
    from orb_gap.data_orb_gap import load_pit_membership
    snaps = load_pit_membership(date(2015, 1, 1), date.today())
    res = run(daily, snaps, is_end=date.fromisoformat(a.is_end))
    ev = evaluate(res)
    out = Path(a.out)
    write_report(res, ev, out)
    res["M"].to_csv(out.with_suffix(".monthly.csv"))
    log.info("report: %s", out.resolve())
    if a.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
