"""
Backtest: pre-market gap screen + opening-range breakout (ORB) entry, long only.

Rules (times New York):
  09:25  screen S&P 500 for: pre-market gap >= min_gap, gap minus SPY gap >= min_rel_gap,
         gap <= max_gap_atr x ATR14%, pre-market volume >= min_pm_vol_adv x ADV20,
         beta < max_beta, no earnings within +/- earn_window business days.
         Watch the top `watch_n` by pre-market volume/ADV, then relative gap.
  09:30  build the opening range (or_minutes). Skip if the range trades below
         yesterday's close (gap filled) or is wider than max_or_width.
  entry  first 1-min close above OR high AND above session VWAP (optionally SPY above
         its VWAP) before entry_cutoff; fill next bar open + slippage. Max `max_trades`/day
         (earliest signals first).
  exit   stop under OR low (or OR midpoint), target = target_r x risk, time exit.
         If a bar touches both stop and target, the stop is assumed (conservative).

Also runs the ORIGINAL plan as a baseline: top-2 pre-market gappers (>= min_gap, beta,
no earnings), buy the open, sell at +1% or at 11:30, no stop.

Fundamental filters (P/E, PEG, analyst rating) are NOT used: their historical
values are not point-in-time in free data, and using today's values on past dates
leaks the future. Beta, ATR and ADV are computed point-in-time from daily bars.
"""
from __future__ import annotations

import argparse
import html
import itertools
import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("orb_gap")
OPEN = 9 * 60 + 30
PM_START = 4 * 60


def hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def fmt_t(m: int) -> str:
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


# --------------------------------------------------------------------------- config

@dataclass(frozen=True)
class Screen:
    min_gap: float = 0.01
    min_rel_gap: float = 0.01
    max_gap_atr: float = 1.0
    min_pm_vol_adv: float = 0.02
    max_beta: float = 2.0
    earn_window: int = 2
    earnings_unknown: str = "exclude"  # or "keep"
    watch_n: int = 5
    max_trades: int = 2
    screen_time: str = "09:25"


@dataclass(frozen=True)
class Mgmt:
    or_minutes: int = 15
    stop_mode: str = "low"  # "low" | "mid"
    target_r: float = 1.5
    time_exit: str = "11:00"
    spy_filter: bool = False
    entry_cutoff: str = "10:30"
    max_or_width: float | None = None  # None = no limit (risk-based sizing handles wide ranges)

    def label(self) -> str:
        return (f"OR{self.or_minutes} · stop {self.stop_mode} · {self.target_r:g}R · "
                f"exit {self.time_exit}{' · SPY>VWAP' if self.spy_filter else ''}")


@dataclass(frozen=True)
class Costs:
    equity: float = 100_000.0
    risk_pct: float = 0.005
    max_pos_pct: float = 0.25
    slip: float = 0.0003       # per side, fraction of price
    comm_per_share: float = 0.005  # IBKR Fixed
    comm_min: float = 1.0


GRID = dict(
    or_minutes=[5, 15],
    stop_mode=["low", "mid"],
    target_r=[1.5, 2.0],
    time_exit=["11:00", "11:30"],
    spy_filter=[False, True],
)


# --------------------------------------------------------------------------- daily features

def daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time features per symbol/day (all use data up to yesterday's close)."""
    spy = daily[daily["symbol"] == "SPY"].set_index("date")["close"].sort_index()
    spy_ret = spy.pct_change()
    out = []
    for _, g in daily.groupby("symbol", sort=False):
        g = g.sort_values("date").copy()
        pc = g["close"].shift(1)
        tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
        g["prev_close"] = pc
        g["atr_pct"] = tr.rolling(14).mean().shift(1) / pc
        g["adv20"] = g["volume"].rolling(20).mean().shift(1)
        r = pd.Series(g["close"].pct_change().to_numpy())
        sr = pd.Series(spy_ret.reindex(g["date"]).to_numpy())
        cov = r.rolling(252, min_periods=120).cov(sr)
        var = sr.rolling(252, min_periods=120).var()
        g["beta"] = (cov / var).shift(1).to_numpy()
        g["open_gap"] = g["open"] / pc - 1
        # prior-day context, all known before today's open
        g["ret_1d"] = pc / pc.shift(1) - 1
        g["ret_5d"] = pc / g["close"].shift(6) - 1
        g["dist_ma20"] = pc / g["close"].rolling(20).mean().shift(1) - 1
        g["dist_hi20"] = pc / g["high"].rolling(20).max().shift(1) - 1
        out.append(g)
    d = pd.concat(out, ignore_index=True)
    spy_pc = d[d["symbol"] == "SPY"].set_index("date")["prev_close"]
    d["spy_prev_close"] = d["date"].map(spy_pc)
    return d


def prefilter(feat: pd.DataFrame, start: date, end: date, screen: Screen, loose_gap: float = 0.004) -> pd.DataFrame:
    """Cheap daily-bar superset of possible candidates (decides which intraday data to fetch)."""
    m = (
        (feat["date"] >= start) & (feat["date"] <= end) & (feat["symbol"] != "SPY")
        & (feat["open_gap"] >= loose_gap) & (feat["beta"] < screen.max_beta)
        & feat["atr_pct"].gt(0) & feat["adv20"].gt(0) & feat["spy_prev_close"].gt(0)
    )
    return feat[m].copy()


# --------------------------------------------------------------------------- candidates

def _earn_status(sym: str, d: date, earn: dict, window: int) -> str:
    ds = earn.get(sym)
    if not ds:
        return "unknown"
    for e in ds:
        a, b = (e, d) if e <= d else (d, e)
        if np.busday_count(a, b) <= window:
            return "near"
    return "clear"


def _session(bars: pd.DataFrame) -> dict:
    t = bars["tmin"].to_numpy()
    o, h, l, c, v = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume"))
    tp = (h + l + c) / 3
    cv = np.cumsum(v)
    vwap = np.where(cv > 0, np.cumsum(tp * v) / np.where(cv > 0, cv, 1), c)
    return dict(t=t, o=o, h=h, l=l, c=c, v=v, vwap=vwap)


def build_candidates(pre: pd.DataFrame, intraday: dict, earn: dict, screen: Screen):
    """Pre-market features at screen_time for every prefiltered symbol-day."""
    st = hm(screen.screen_time)
    rows, sessions, spy_sessions = [], {}, {}
    for d, grp in pre.groupby("date"):
        bars = intraday.get(d)
        if bars is None or bars.empty:
            continue
        ts = bars["timestamp"]
        bars = bars.assign(tmin=ts.dt.hour * 60 + ts.dt.minute)
        by = {s: g.sort_values("tmin") for s, g in bars.groupby("symbol")}
        spy = by.get("SPY")
        if spy is None:
            continue
        spy_pm = spy[(spy["tmin"] >= PM_START) & (spy["tmin"] < st)]
        spy_reg = spy[spy["tmin"] >= OPEN]
        if spy_pm.empty or spy_reg.empty:
            continue
        spy_gap = spy_pm["close"].iloc[-1] / grp["spy_prev_close"].iloc[0] - 1
        spy_sessions[d] = _session(spy_reg)
        for r in grp.itertuples(index=False):
            b = by.get(r.symbol)
            if b is None:
                continue
            pm = b[(b["tmin"] >= PM_START) & (b["tmin"] < st)]
            reg = b[b["tmin"] >= OPEN]
            if pm.empty or reg.empty or reg["tmin"].iloc[0] > OPEN + 2:
                continue
            pm_price = float(pm["close"].iloc[-1])
            gap = pm_price / r.prev_close - 1
            pm_vol = float(pm["volume"].sum())
            pm_tp = (pm["high"] + pm["low"] + pm["close"]) / 3
            pm_vwap = float((pm_tp * pm["volume"]).sum() / pm_vol) if pm_vol > 0 else pm_price
            rows.append(dict(
                pm_high=float(pm["high"].max()), pm_vwap=pm_vwap, open=float(reg["open"].iloc[0]),
                ret_1d=getattr(r, "ret_1d", np.nan), ret_5d=getattr(r, "ret_5d", np.nan),
                dist_ma20=getattr(r, "dist_ma20", np.nan), dist_hi20=getattr(r, "dist_hi20", np.nan),
                adv20=r.adv20,
                date=d, symbol=r.symbol, prev_close=r.prev_close, pm_price=pm_price,
                gap=gap, spy_gap=spy_gap, rel_gap=gap - spy_gap, pm_vol=pm_vol,
                pm_vol_adv=pm_vol / r.adv20, atr_pct=r.atr_pct, gap_atr=gap / r.atr_pct,
                beta=r.beta, earnings=_earn_status(r.symbol, d, earn, screen.earn_window),
            ))
            sessions[(d, r.symbol)] = _session(reg)
    return pd.DataFrame(rows), sessions, spy_sessions


def apply_screen(c: pd.DataFrame, s: Screen) -> pd.DataFrame:
    if c.empty:
        return c
    ok_earn = c["earnings"].eq("clear") if s.earnings_unknown == "exclude" else c["earnings"].ne("near")
    m = (
        (c["gap"] >= s.min_gap) & (c["rel_gap"] >= s.min_rel_gap) & (c["gap_atr"] <= s.max_gap_atr)
        & (c["pm_vol_adv"] >= s.min_pm_vol_adv) & (c["beta"] < s.max_beta) & ok_earn
    )
    return c[m]


# --------------------------------------------------------------------------- simulation

def _commission(shares: int, price: float, cst: Costs) -> float:
    return min(max(cst.comm_min, cst.comm_per_share * shares), 0.01 * shares * price)


def _spy_ok(spy: dict | None, t: int) -> bool:
    if spy is None:
        return False
    i = np.searchsorted(spy["t"], t, side="right") - 1
    return i >= 0 and spy["c"][i] > spy["vwap"][i]


def _spy_ret(spy: dict | None, t: int) -> float:
    if spy is None:
        return np.nan
    i = np.searchsorted(spy["t"], t, side="right") - 1
    return float(spy["c"][i] / spy["o"][0] - 1) if i >= 0 else np.nan


def find_entry(sess: dict, spy: dict | None, prev_close: float, m: Mgmt):
    """Return (signal dict | None, reason)."""
    t, h, l, c, vw = sess["t"], sess["h"], sess["l"], sess["c"], sess["vwap"]
    k = int(np.searchsorted(t, OPEN + m.or_minutes))
    if k == 0:
        return None, "no_or_bars"
    orh, orl = float(h[:k].max()), float(l[:k].min())
    if orl <= prev_close:
        return None, "gap_filled_in_or"
    if m.max_or_width and (orh - orl) / orl > m.max_or_width:
        return None, "or_too_wide"
    cutoff, tex = hm(m.entry_cutoff), hm(m.time_exit)
    for i in range(k, len(t)):
        if t[i] >= cutoff:
            break
        if c[i] > orh and c[i] > vw[i]:
            if m.spy_filter and not _spy_ok(spy, t[i]):
                continue
            if i + 1 >= len(t) or t[i + 1] >= tex:
                return None, "no_fill"
            return dict(i=i, orh=orh, orl=orl), "signal"
    return None, "no_breakout"


def run_exit(sess: dict, j0: int, stop: float, target: float, tex: int, slip: float):
    """Walk bars from the entry bar j0 (entered at its open). Returns (price, tmin, reason, exit_index)."""
    t, o, h, l, c = sess["t"], sess["o"], sess["h"], sess["l"], sess["c"]
    for j in range(j0, len(t)):
        if t[j] >= tex:
            return o[j] * (1 - slip), t[j], "time", j
        if j > j0:
            if o[j] <= stop:
                return o[j] * (1 - slip), t[j], "stop_gap", j
            if o[j] >= target:
                return o[j], t[j], "target", j
        if l[j] <= stop:
            return stop * (1 - slip), t[j], "stop", j
        if h[j] >= target:
            return target, t[j], "target", j
    return c[-1] * (1 - slip), t[-1], "data_end", len(t) - 1


def _trade_row(d, r, sess, j0, entry, stop, target, shares, cst, tex, extra=None):
    px, tx, reason, jx = run_exit(sess, j0, stop, target, tex, cst.slip)
    comm = _commission(shares, entry, cst) + _commission(shares, px, cst)
    pnl = (px - entry) * shares - comm
    risk = entry - stop
    hi = float(sess["h"][j0 : jx + 1].max())
    lo = float(sess["l"][j0 : jx + 1].min())
    diag = dict(
        mfe_r=(hi - entry) / risk if math.isfinite(risk) else np.nan,
        mae_r=(entry - lo) / risk if math.isfinite(risk) else np.nan,
        mins_held=int(tx - sess["t"][j0]),
        gap_atr=r.gap_atr, atr_pct=r.atr_pct, beta=r.beta, spy_gap=r.spy_gap,
        open_vs_pm=r.open / r.pm_price - 1 if hasattr(r, "open") else np.nan,
        entry_vs_pmhigh=entry / r.pm_high - 1 if hasattr(r, "pm_high") else np.nan,
        entry_vs_pmvwap=entry / r.pm_vwap - 1 if hasattr(r, "pm_vwap") else np.nan,
        ret_1d=getattr(r, "ret_1d", np.nan), ret_5d=getattr(r, "ret_5d", np.nan),
        dist_ma20=getattr(r, "dist_ma20", np.nan), dist_hi20=getattr(r, "dist_hi20", np.nan),
    )
    diag.update(extra or {})
    return dict(
        date=d, symbol=r.symbol, gap=r.gap, rel_gap=r.rel_gap, pm_vol_adv=r.pm_vol_adv,
        entry_t=fmt_t(sess["t"][j0]), entry=entry, stop=stop, target=target,
        exit_t=fmt_t(tx), exit=px, reason=reason, shares=shares, pnl=pnl,
        r=pnl / (risk * shares) if math.isfinite(risk) else np.nan,
        ret=(px - entry) / entry - comm / (entry * shares), **diag,
    )


def simulate_orb(cs: pd.DataFrame, sessions, spy_sessions, s: Screen, m: Mgmt, cst: Costs):
    trades, why = [], Counter()
    tex = hm(m.time_exit)
    for d, grp in cs.groupby("date"):
        watch = grp.sort_values(["pm_vol_adv", "rel_gap"], ascending=False).head(s.watch_n)
        sigs = []
        for r in watch.itertuples(index=False):
            sess = sessions[(d, r.symbol)]
            e, reason = find_entry(sess, spy_sessions.get(d), r.prev_close, m)
            why[reason] += 1
            if e:
                sigs.append((sess["t"][e["i"]], r, e, sess))
        sigs.sort(key=lambda x: x[0])
        for _, r, e, sess in sigs[: s.max_trades]:
            j0 = e["i"] + 1
            entry = sess["o"][j0] * (1 + cst.slip)
            stop = e["orl"] if m.stop_mode == "low" else (e["orh"] + e["orl"]) / 2
            if entry <= stop:
                why["opened_below_stop"] += 1
                continue
            risk = entry - stop
            target = entry + m.target_r * risk
            shares = math.floor(min(cst.equity * cst.risk_pct / risk, cst.equity * cst.max_pos_pct / entry))
            if shares < 1:
                continue
            i = e["i"]
            spy = spy_sessions.get(d)
            k = int(np.searchsorted(sess["t"], OPEN + m.or_minutes))
            extra = dict(
                or_width=(e["orh"] - e["orl"]) / r.prev_close,
                or_width_atr=(e["orh"] - e["orl"]) / r.prev_close / r.atr_pct,
                or_vol_adv=float(sess["v"][:k].sum()) / r.adv20 if hasattr(r, "adv20") else np.nan,
                ext_vwap=sess["c"][i] / sess["vwap"][i] - 1,
                sig_min=int(sess["t"][i] - OPEN),
                open_to_orh=e["orh"] / sess["o"][0] - 1,
                spy_above_vwap=bool(_spy_ok(spy, sess["t"][i])),
                spy_ret_open=_spy_ret(spy, sess["t"][i]),
                dow=pd.Timestamp(d).dayofweek,
            )
            trades.append(_trade_row(d, r, sess, j0, entry, stop, target, shares, cst, tex, extra))
        why["signal_not_taken_max_trades"] += max(0, len(sigs) - s.max_trades)
    return pd.DataFrame(trades), why


def simulate_original(c: pd.DataFrame, sessions, s: Screen, cst: Costs, target_pct=0.01, time_exit="11:30"):
    """Original plan: top-2 pre-market gappers, buy the open, +1% target, no stop."""
    if c.empty:
        return pd.DataFrame()
    ok_earn = c["earnings"].eq("clear") if s.earnings_unknown == "exclude" else c["earnings"].ne("near")
    base = c[(c["gap"] >= s.min_gap) & (c["beta"] < s.max_beta) & ok_earn]
    trades, tex = [], hm(time_exit)
    for d, grp in base.groupby("date"):
        for r in grp.sort_values("gap", ascending=False).head(2).itertuples(index=False):
            sess = sessions[(d, r.symbol)]
            entry = sess["o"][0] * (1 + cst.slip)
            shares = math.floor(cst.equity * cst.max_pos_pct / entry)
            if shares < 1:
                continue
            trades.append(_trade_row(d, r, sess, 0, entry, -math.inf, entry * (1 + target_pct), shares, cst, tex))
    return pd.DataFrame(trades)


# --------------------------------------------------------------------------- metrics

def metrics(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return dict(n=0)
    tr = tr.sort_values(["date", "entry_t"])
    use_r = tr["r"].notna().all()
    x = tr["r"] if use_r else tr["ret"] * 100
    wins = tr["pnl"] > 0
    gl = -tr.loc[~wins, "pnl"].sum()
    cum = np.concatenate([[0.0], x.cumsum().to_numpy()])
    dd = float((cum - np.maximum.accumulate(cum)).min())
    streak = best = 0
    for w in wins:
        streak = 0 if w else streak + 1
        best = max(best, streak)
    sd = x.std(ddof=1) if len(x) > 1 else np.nan
    months = pd.to_datetime(tr["date"]).dt.to_period("M").nunique()
    return dict(
        n=len(tr), per_month=len(tr) / max(months, 1), win=wins.mean(), avg=x.mean(), total=x.sum(),
        t=x.mean() / (sd / math.sqrt(len(x))) if sd and sd > 0 else np.nan,
        pf=tr.loc[wins, "pnl"].sum() / gl if gl > 0 else np.inf, maxdd=dd, streak=best,
        pnl=tr["pnl"].sum(), worst=x.min(), unit="R" if use_r else "%",
    )


def split(tr: pd.DataFrame, is_end: date):
    if tr.empty:
        return tr, tr
    return tr[tr["date"] <= is_end], tr[tr["date"] > is_end]


# --------------------------------------------------------------------------- driver

def run_backtest(daily, intraday, earn, start, end, is_end, screen=Screen(), cst=Costs(), pre=None):
    feat = daily_features(daily)
    pre = prefilter(feat, start, end, screen) if pre is None else pre
    cands, sessions, spy_sessions = build_candidates(pre, intraday, earn, screen)
    return evaluate(cands, sessions, spy_sessions, start, end, is_end, screen, cst,
                    n_pre=len(pre), n_symbols=int(daily["symbol"].nunique()) - 1)


def evaluate(cands, sessions, spy_sessions, start, end, is_end, screen=Screen(), cst=Costs(), n_pre=0, n_symbols=0):
    """Everything after candidate building (lets saved candidate sets be re-evaluated quickly)."""
    cs = apply_screen(cands, screen)
    log.info("candidates %d, passing screen %d on %d days", len(cands), len(cs),
             cs["date"].nunique() if len(cs) else 0)

    combos = [Mgmt(**dict(zip(GRID, v))) for v in itertools.product(*GRID.values())]
    results, all_trades = [], []
    for m in combos:
        tr, why = simulate_orb(cs, sessions, spy_sessions, screen, m, cst)
        a, b = split(tr, is_end)
        results.append(dict(mgmt=m, is_=metrics(a), oos=metrics(b), why=why, trades=tr))
        if not tr.empty:
            all_trades.append(tr.assign(combo=m.label()))

    elig = [x for x in results if x["is_"].get("n", 0) >= 30] or [x for x in results if x["is_"].get("n", 0)]
    best = max(elig, key=lambda x: x["is_"]["avg"]) if elig else None

    sens = {}
    if best:
        for name, field, values in [
            ("Pre-market volume ÷ ADV20 (min)", "min_pm_vol_adv", [0.0, 0.01, 0.02, 0.04, 0.08]),
            ("Gap minus SPY gap (min)", "min_rel_gap", [0.0, 0.005, 0.01, 0.02]),
        ]:
            rows = []
            for v in values:
                s2 = replace(screen, **{field: v})
                tr, _ = simulate_orb(apply_screen(cands, s2), sessions, spy_sessions, s2, best["mgmt"], cst)
                a, b = split(tr, is_end)
                rows.append(dict(value=v, is_=metrics(a), oos=metrics(b), current=(v == getattr(screen, field))))
            sens[name] = rows

    orig = simulate_original(cands, sessions, screen, cst)
    oa, ob = split(orig, is_end)
    return dict(
        start=start, end=end, is_end=is_end, screen=screen, costs=cst,
        funnel=dict(prefiltered=n_pre, with_intraday=len(cands), screened=len(cs),
                    screened_days=int(cs["date"].nunique()) if len(cs) else 0,
                    earnings_unknown=int((cands["earnings"] == "unknown").sum()) if len(cands) else 0,
                    symbols=n_symbols),
        results=results, best=best, sens=sens,
        original=dict(is_=metrics(oa), oos=metrics(ob), trades=orig),
        all_trades=pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame(),
    )


# --------------------------------------------------------------------------- report

def _f(v, kind="num", unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "∞" if isinstance(v, float) and v == math.inf else "–"
    if kind == "pct":
        return f"{v * 100:.0f}%"
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "money":
        return f"{'-' if v < 0 else ''}${abs(v):,.0f}"
    if kind == "signed":
        return f"{v:+.2f}{unit}"
    return f"{v:.2f}{unit}"


def _mcells(mt: dict, money=False) -> str:
    if not mt.get("n"):
        return "<td class=n>0</td>" + "<td>–</td>" * (7 if money else 6)
    u = mt["unit"]
    cells = [
        f"<td class=n>{_f(mt['n'], 'int')}</td>",
        f"<td>{_f(mt['win'], 'pct')}</td>",
        f"<td class='{'pos' if mt['avg'] > 0 else 'neg'}'>{_f(mt['avg'], 'signed', u)}</td>",
        f"<td>{_f(mt['t'])}</td>",
        f"<td>{_f(mt['pf'])}</td>",
        f"<td>{_f(mt['maxdd'], 'num', u)}</td>",
        f"<td>{mt['streak']}</td>",
    ]
    if money:
        cells.append(f"<td>{_f(mt['pnl'], 'money')}</td>")
    return "".join(cells)


MHEAD = "<th>Trades</th><th>Win</th><th>Avg</th><th>t-stat</th><th>PF</th><th>Max DD</th><th>Loss run</th>"

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
 --grid:#e4e4e0;--series-1:#257de0;--pos:#0a7a1f;--neg:#c0392b;--hl:#eef5fd;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;
 background:var(--surface-1);color:var(--text-primary);max-width:1180px;margin:0 auto;padding:24px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
 --surface-2:#232323;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--pos:#4cc46a;--neg:#ef7b6e;--hl:#1d2b3a}}
body{margin:0;background:var(--surface-1)} h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 8px}
.sub{color:var(--text-secondary)} .box{background:var(--surface-2);border-radius:8px;padding:12px 16px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:5px 7px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600} td:first-child,th:first-child{text-align:left;white-space:normal;min-width:150px}
th.grp{text-align:center;border-bottom:none} tr.best td{background:var(--hl);font-weight:600}
.pos{color:var(--pos)} .neg{color:var(--neg)} .kv{display:grid;grid-template-columns:repeat(4,1fr);gap:6px 18px}
.kv div span{color:var(--text-secondary);display:block;font-size:12px}
.tw{overflow-x:auto} #chart{position:relative} #tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);
 border-radius:6px;padding:6px 9px;font-size:12px;display:none;box-shadow:0 2px 8px rgba(0,0,0,.12);white-space:nowrap}
"""

CHART_JS = """
const D=JSON.parse(document.getElementById('cumdata').textContent);
(function(){
 const el=document.getElementById('chart'); if(!D.pts.length){el.textContent='No trades.';return;}
 const W=el.clientWidth||1000,H=300,m={l:48,r:16,t:14,b:28},iw=W-m.l-m.r,ih=H-m.t-m.b;
 const n=D.pts.length, ys=D.pts.map(p=>p.c).concat([0]); let lo=Math.min(...ys),hi=Math.max(...ys);
 const pad=(hi-lo)*0.08||1; lo-=pad; hi+=pad;
 const X=i=>m.l+(n<2?iw/2:i*iw/(n-1)), Y=v=>m.t+ih-(v-lo)/(hi-lo)*ih;
 const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg');
 svg.setAttribute('width',W); svg.setAttribute('height',H); svg.setAttribute('role','img');
 svg.setAttribute('aria-label','Cumulative R by trade for the chosen settings');
 const mk=(t,a)=>{const e=document.createElementNS(ns,t);for(const k in a)e.setAttribute(k,a[k]);svg.appendChild(e);return e};
 const step=Math.pow(10,Math.floor(Math.log10((hi-lo)/4))); const tick=[1,2,5,10].map(s=>s*step).find(s=>(hi-lo)/s<=6);
 for(let v=Math.ceil(lo/tick)*tick; v<=hi; v+=tick){
   mk('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:'var(--grid)','stroke-width':v===0?1.5:1});
   const t=mk('text',{x:m.l-6,y:Y(v)+4,'text-anchor':'end','font-size':11,fill:'var(--text-secondary)'}); t.textContent=(+v.toFixed(2))+'R';}
 if(D.split>0&&D.split<n){const x=(X(D.split-1)+X(D.split))/2;
   mk('line',{x1:x,x2:x,y1:m.t,y2:H-m.b,stroke:'var(--text-secondary)','stroke-dasharray':'4 4'});
   const a=mk('text',{x:x-6,y:m.t+10,'text-anchor':'end','font-size':11,fill:'var(--text-secondary)'});a.textContent='in-sample';
   const b=mk('text',{x:x+6,y:m.t+10,'font-size':11,fill:'var(--text-secondary)'});b.textContent='out-of-sample';}
 [0,Math.floor((n-1)/2),n-1].forEach(i=>{const t=mk('text',{x:X(i),y:H-8,'text-anchor':i===0?'start':i===n-1?'end':'middle','font-size':11,fill:'var(--text-secondary)'});t.textContent=D.pts[i].d;});
 mk('path',{d:D.pts.map((p,i)=>(i?'L':'M')+X(i).toFixed(1)+','+Y(p.c).toFixed(1)).join(''),fill:'none',stroke:'var(--series-1)','stroke-width':2,'stroke-linejoin':'round'});
 const cross=mk('line',{y1:m.t,y2:H-m.b,stroke:'var(--text-secondary)','stroke-width':1,visibility:'hidden'});
 const dot=mk('circle',{r:4.5,fill:'var(--series-1)',stroke:'var(--surface-1)','stroke-width':2,visibility:'hidden'});
 const hit=mk('rect',{x:m.l,y:m.t,width:iw,height:ih,fill:'transparent'});
 el.appendChild(svg); const tip=document.getElementById('tip');
 hit.addEventListener('mousemove',ev=>{const r=svg.getBoundingClientRect();const i=Math.max(0,Math.min(n-1,Math.round((ev.clientX-r.left-m.l)/iw*(n-1))));
   const p=D.pts[i],x=X(i),y=Y(p.c);cross.setAttribute('x1',x);cross.setAttribute('x2',x);dot.setAttribute('cx',x);dot.setAttribute('cy',y);
   cross.setAttribute('visibility','visible');dot.setAttribute('visibility','visible');
   tip.innerHTML=`<b>${p.d} · ${p.s}</b><br>trade ${p.r>=0?'+':''}${p.r.toFixed(2)}R (${p.x})<br>cumulative ${p.c.toFixed(1)}R`;
   tip.style.display='block';tip.style.left=Math.min(x+12,W-170)+'px';tip.style.top=Math.max(0,y-60)+'px';});
 hit.addEventListener('mouseleave',()=>{tip.style.display='none';cross.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden');});
})();
"""


def write_report(res: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    s, cst, f = res["screen"], res["costs"], res["funnel"]
    best = res["best"]
    esc = html.escape
    parts = [f"<!DOCTYPE html><html><head><meta charset=utf-8><title>Gap + ORB backtest</title><style>{CSS}</style></head>"
             f"<body><div class=viz-root>"]
    parts.append(f"<h1>Gap + opening-range breakout backtest</h1><div class=sub>{res['start']} → {res['end']} · "
                 f"in-sample to {res['is_end']}, out-of-sample after · {f['symbols']} symbols · generated "
                 f"{datetime.now():%Y-%m-%d %H:%M}</div>")

    if best:
        a, b = best["is_"], best["oos"]
        parts.append("<div class=box><b>Chosen on in-sample:</b> " + esc(best["mgmt"].label()) + "<div class=kv style='margin-top:8px'>"
                     + "".join(f"<div><span>{k}</span>{v}</div>" for k, v in [
                         ("In-sample avg / trade", _f(a.get('avg'), 'signed', 'R')),
                         ("Out-of-sample avg / trade", _f(b.get('avg'), 'signed', 'R') if b.get('n') else '–'),
                         ("Out-of-sample trades", b.get('n', 0)),
                         ("Out-of-sample P&L", _f(b.get('pnl'), 'money') if b.get('n') else '–')])
                     + "</div></div>")

    parts.append("<div class=box><b>Read this first.</b> Universe: " + esc(res.get("universe", "today's S&P 500 list")) + ". "
                 "No P/E, PEG or analyst filters: their past values aren't available point-in-time. "
                 "When a 1-minute bar touches both stop and target, the stop is assumed. "
                 "An average near 0R with |t| under 2 means no demonstrated edge; trust out-of-sample, not the best in-sample row.</div>")

    parts.append(f"<h2>Funnel</h2><table><tr><th>Stage</th><th>Symbol-days</th></tr>"
                 f"<tr><td>Daily open gap ≥ 0.4% and beta &lt; {s.max_beta:g} (prefilter)</td><td>{f['prefiltered']:,}</td></tr>"
                 f"<tr><td>With minute data</td><td>{f['with_intraday']:,}</td></tr>"
                 f"<tr><td>Earnings dates unknown (excluded: {s.earnings_unknown == 'exclude'})</td><td>{f['earnings_unknown']:,}</td></tr>"
                 f"<tr><td>Pass full 09:25 screen</td><td>{f['screened']:,} on {f['screened_days']:,} days</td></tr></table>"
                 f"<div class=sub>Screen: gap ≥ {s.min_gap:.1%}, gap − SPY gap ≥ {s.min_rel_gap:.1%}, gap ≤ {s.max_gap_atr:g}× ATR14, "
                 f"pre-market volume ≥ {s.min_pm_vol_adv:.0%} of ADV20, no earnings ±{s.earn_window} business days, "
                 f"watch top {s.watch_n}, max {s.max_trades} trades/day. Costs: ${cst.comm_per_share}/share (min ${cst.comm_min:g}), "
                 f"slippage {cst.slip:.2%}/side, risk {cst.risk_pct:.1%} of ${cst.equity:,.0f} per trade.</div>")

    o = res["original"]
    parts.append("<h2>Baseline: your original plan</h2><div class=sub>Top-2 pre-market gappers ≥ 1%, buy the open, sell at +1% "
                 "or 11:30, no stop; 25% of equity per trade. Avg / drawdown in % per trade.</div>")
    parts.append(f"<table><tr><th>Period</th>{MHEAD}<th>P&amp;L</th></tr>"
                 f"<tr><td>In-sample</td>{_mcells(o['is_'], True)}</tr><tr><td>Out-of-sample</td>{_mcells(o['oos'], True)}</tr></table>")
    if not o["trades"].empty:
        rc = o["trades"]["reason"].value_counts()
        parts.append("<div class=sub>Exits: " + ", ".join(f"{k} {v:,}" for k, v in rc.items()) + "</div>")

    parts.append("<h2>ORB settings grid</h2><div class=sub>Sorted by in-sample average R. Highlighted row = chosen on in-sample "
                 "(≥ 30 trades). Look at whether its out-of-sample columns hold up.</div>")
    parts.append(f"<table><tr><th></th><th class=grp colspan=7>In-sample</th><th class=grp colspan=8>Out-of-sample</th></tr>"
                 f"<tr><th>Settings</th>{MHEAD}{MHEAD}<th>P&amp;L</th></tr>")
    for x in sorted(res["results"], key=lambda x: -(x["is_"].get("avg") if x["is_"].get("n") else -9)):
        cls = " class=best" if best is x else ""
        parts.append(f"<tr{cls}><td>{esc(x['mgmt'].label())}</td>{_mcells(x['is_'])}{_mcells(x['oos'], True)}</tr>")
    parts.append("</table>")

    if best and not best["trades"].empty:
        tr = best["trades"].sort_values(["date", "entry_t"]).reset_index(drop=True)
        tr["cum"] = tr["r"].cumsum()
        pts = [dict(d=str(r.date), s=r.symbol, r=round(r.r, 3), c=round(r.cum, 3), x=r.reason) for r in tr.itertuples()]
        split_i = int((tr["date"] <= res["is_end"]).sum())
        parts.append(f"<h2>Cumulative R, chosen settings</h2><div class=sub>{esc(best['mgmt'].label())} · one point per trade</div>"
                     f"<div id=chart><div id=tip></div></div>"
                     f"<script type=application/json id=cumdata>{json.dumps(dict(pts=pts, split=split_i))}</script>")

        mo = tr.assign(month=pd.to_datetime(tr["date"]).dt.to_period("M").astype(str)).groupby("month").agg(
            n=("r", "size"), win=("pnl", lambda v: (v > 0).mean()), r=("r", "sum"), pnl=("pnl", "sum"))
        parts.append("<h2>By month (chosen settings)</h2><table><tr><th>Month</th><th>Trades</th><th>Win</th><th>Sum R</th><th>P&amp;L</th></tr>")
        for k, r in mo.iterrows():
            parts.append(f"<tr><td>{k}</td><td>{int(r.n)}</td><td>{_f(r.win, 'pct')}</td>"
                         f"<td class='{'pos' if r.r > 0 else 'neg'}'>{r.r:+.2f}</td><td>{_f(r.pnl, 'money')}</td></tr>")
        parts.append("</table>")

        rc = tr["reason"].value_counts()
        why = best["why"]
        parts.append("<h2>Exits and skipped setups (chosen settings)</h2><table><tr><th>Exit</th><th>Trades</th><th>Avg R</th></tr>")
        for k, v in rc.items():
            parts.append(f"<tr><td>{k}</td><td>{v:,}</td><td>{tr.loc[tr['reason'] == k, 'r'].mean():+.2f}</td></tr>")
        parts.append("</table><table style='margin-top:10px'><tr><th>Watched stock outcome</th><th>Count</th></tr>")
        for k, v in why.most_common():
            parts.append(f"<tr><td>{k}</td><td>{v:,}</td></tr>")
        parts.append("</table>")

    for name, rows in res["sens"].items():
        parts.append(f"<h2>Filter sensitivity: {esc(name)}</h2><div class=sub>Chosen settings; only this filter varies.</div>"
                     f"<table><tr><th></th><th class=grp colspan=7>In-sample</th><th class=grp colspan=8>Out-of-sample</th></tr>"
                     f"<tr><th>Min value</th>{MHEAD}{MHEAD}<th>P&amp;L</th></tr>")
        for r in rows:
            parts.append(f"<tr{' class=best' if r['current'] else ''}><td>{r['value']:.1%}</td>{_mcells(r['is_'])}{_mcells(r['oos'], True)}</tr>")
        parts.append("</table>")

    parts.append(f"<script>{CHART_JS}</script></div></body></html>")
    doc = "".join(parts).replace("<table", "<div class=tw><table").replace("</table>", "</table></div>")
    out.write_text(doc, encoding="utf-8")


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    from . import data_orb_gap as data

    p = argparse.ArgumentParser(description="Gap + ORB intraday backtest")
    p.add_argument("--start", default="2024-01-02")
    p.add_argument("--end", default=None, help="default: yesterday")
    p.add_argument("--is-end", default="2025-12-31", help="last in-sample date")
    p.add_argument("--tickers", default=None, help="txt/csv of symbols; default = point-in-time S&P 500 membership")
    p.add_argument("--cache-dir", default="data/orb_gap_cache")
    p.add_argument("--out", default="reports/orb_gap_backtest.html")
    p.add_argument("--equity", type=float, default=Costs.equity)
    p.add_argument("--risk-pct", type=float, default=Costs.risk_pct)
    p.add_argument("--slip", type=float, default=Costs.slip)
    p.add_argument("--min-pm-vol-adv", type=float, default=Screen.min_pm_vol_adv)
    p.add_argument("--min-rel-gap", type=float, default=Screen.min_rel_gap)
    p.add_argument("--earnings-unknown", choices=["exclude", "keep"], default="exclude")
    p.add_argument("--open", action="store_true", help="open the report in the browser")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    start = date.fromisoformat(a.start)
    end = date.fromisoformat(a.end) if a.end else (pd.Timestamp.now(tz=data.NY).normalize() - pd.Timedelta(days=1)).date()
    is_end = date.fromisoformat(a.is_end)
    screen = Screen(min_pm_vol_adv=a.min_pm_vol_adv, min_rel_gap=a.min_rel_gap, earnings_unknown=a.earnings_unknown)
    cst = Costs(equity=a.equity, risk_pct=a.risk_pct, slip=a.slip)
    cache = Path(a.cache_dir)

    client = data.get_client()
    snaps = None
    if a.tickers:
        syms = data.load_tickers(a.tickers)
        universe = f"symbols from {a.tickers}"
    else:
        try:
            snaps = data.load_pit_membership(start, end)
            syms = sorted(set().union(*(s for _, s in snaps)) - {"SPY"})
            universe = "point-in-time S&P 500 membership (no survivorship bias)"
        except Exception as e:
            log.warning("point-in-time membership unavailable (%s); using today's S&P 500", e)
            syms = data.load_tickers(None)
            universe = "today's S&P 500 list (survivorship bias flatters past years)"
    log.info("%d symbols", len(syms))
    daily = data.load_daily(client, syms, start, end, cache)
    pre = prefilter(daily_features(daily), start, end, screen)
    if snaps:
        keep = [r.symbol in data.members_on(snaps, r.date) for r in pre.itertuples()]
        pre = pre[keep]
    log.info("prefiltered symbol-days: %d", len(pre))
    by_date = pre.groupby("date")["symbol"].apply(list).to_dict()
    intraday = data.load_intraday(client, by_date, cache)
    earn = data.load_earnings(sorted(pre["symbol"].unique()), cache)

    res = run_backtest(daily, intraday, earn, start, end, is_end, screen, cst, pre=pre)
    res["universe"] = universe
    out = Path(a.out)
    write_report(res, out)
    if not res["all_trades"].empty:
        res["all_trades"].to_csv(out.with_suffix(".trades.csv"), index=False)
    if not res["original"]["trades"].empty:
        res["original"]["trades"].to_csv(out.with_suffix(".original_trades.csv"), index=False)
    log.info("report: %s", out.resolve())
    if a.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
