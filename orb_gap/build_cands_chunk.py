"""Build candidate symbol-days from the cached data in date chunks (for analysis).
Usage: python -m orb_gap.build_cands_chunk prep | <chunk_index> <n_chunks> | merge
"""
import pickle, sys, glob
from datetime import date
from pathlib import Path
import pandas as pd
from orb_gap import backtest_orb_gap as bt
from orb_gap import data_orb_gap as data

CACHE = Path("data/orb_gap_cache"); OUT = CACHE / "cands"; OUT.mkdir(parents=True, exist_ok=True)
START, END = date(2024, 1, 2), date(2026, 12, 7)

def prep():
    daily = pd.read_pickle(next(CACHE.glob("daily_*.pkl")))
    pre = bt.prefilter(bt.daily_features(daily), START, END, bt.Screen())
    snaps = data.load_pit_membership(START, END)
    pre = pre[[r.symbol in data.members_on(snaps, r.date) for r in pre.itertuples()]]
    e = pd.read_csv(CACHE / "earnings.csv", parse_dates=["date"])
    earn = {s: sorted(d.date() for d in g["date"].dropna()) for s, g in e.groupby("symbol")}
    pickle.dump(dict(pre=pre, earn=earn, n_symbols=int(daily.symbol.nunique()) - 1), open(OUT / "prep.pkl", "wb"))
    print("pre", len(pre))

def chunk(k, n):
    p = pickle.load(open(OUT / "prep.pkl", "rb")); pre = p["pre"]
    dates = sorted(pre["date"].unique()); mine = dates[k::n]
    intr = {d: pd.read_pickle(CACHE / "intraday" / f"{d}.pkl") for d in mine if (CACHE / "intraday" / f"{d}.pkl").exists()}
    c, sess, spy = bt.build_candidates(pre[pre["date"].isin(mine)], intr, p["earn"], bt.Screen())
    keep = c[c["gap"] >= 0.01]
    sess = {k2: v for k2, v in sess.items() if k2 in set(zip(keep["date"], keep["symbol"]))}
    pickle.dump(dict(cands=keep, sessions=sess, spy=spy, n_all=len(c)), open(OUT / f"chunk_{k:02d}.pkl", "wb"))
    print(k, len(c), len(keep))

def merge():
    p = pickle.load(open(OUT / "prep.pkl", "rb"))
    cs, ss, sp, n_all = [], {}, {}, 0
    for f in sorted(OUT.glob("chunk_*.pkl")):
        x = pickle.load(open(f, "rb")); cs.append(x["cands"]); ss.update(x["sessions"]); sp.update(x["spy"]); n_all += x["n_all"]
    c = pd.concat(cs, ignore_index=True)
    pickle.dump(dict(cands=c, sessions=ss, spy=sp, n_pre=len(p["pre"]), n_with_intraday=n_all, n_symbols=p["n_symbols"]),
                open(OUT / "compact.pkl", "wb"))
    print("merged", len(c), n_all)

if __name__ == "__main__":
    a = sys.argv[1:]
    prep() if a[0] == "prep" else merge() if a[0] == "merge" else chunk(int(a[0]), int(a[1]))
