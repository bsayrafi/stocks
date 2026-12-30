#!/usr/bin/env python3
"""
candidate_plans/run_hhhl_daytrade_test.py - HHHL DAY TRADE idea (30 Dec 2026): buy at the open after 2+ days of higher highs and higher
lows, sell the same day at +2%, at -2%, or at the close.
RULES, SAMPLE AND PASS MARK WRITTEN BEFORE THE FIRST RUN.

Signal (evening before): S&P 500 member on that date, price >= $5, 20-day average dollar volume >= $50M, the last 2 days each made a higher
          high AND a higher low, and yesterday closed above its open.
Morning : last pre-market trade between 08:00 and 09:25 New York above yesterday's close (no trade = no buy).
Trade   : buy at the official open; sell at +target (limit), -stop (stop order) or the close. 1-minute SIP bars decide which came first;
          both inside one minute = the stop. A stop fills 0.05% below its level, or at the minute's open if that is lower.
Cost    : 0.10% per round trip.
Sample  : 12 random trading days a year, 2017-2026 (seed 1) = 120 days, all signals of those days. Every other day stays untouched.
Compare : up to 40 random S&P 500 stocks a day WITHOUT the signal, also with a positive pre-market, same exits.
Pass    : +2% / -2% averages above zero after costs AND beats the comparison stocks. The target / stop grid is only a hint.
Usage   : python candidate_plans/run_hhhl_daytrade_test.py fetch | report      (fetch: Alpaca keys from .env; resumes where it stopped)
"""
import os,sys,time,warnings,pickle,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[R,R+"/candidate_plans",R+"/overnight_gap"]
D=R+"/cache/hhhl_daytrade"; NY="America/New_York"
def plan():
    f=D+"/plan.pkl"
    if os.path.exists(f): return pickle.load(open(f,"rb"))
    import run_trend_earnings_gap_test as T
    p=T.build("new"); H,L,C,O=p.H,p.L,p.C,p.O; raw=pd.read_pickle(R+"/cache/overnight_full_test/prices.pkl")["data"]
    up=(H>H.shift(1))&(L>L.shift(1)); ok=p.mem&(p.dv.rolling(20,min_periods=15).mean()>=50e6)&(p.raw>=5)
    sig=(up&up.shift(1,fill_value=False)&(C>O)&ok).values; ok=ok.values; rng=np.random.default_rng(1); out=[]
    er=p.earn.values
    for y in range(2017,2027):
        ix=[i for i in range(1,len(p.idx)) if p.idx[i].year==y]
        for i in sorted(rng.choice(ix,12,replace=False)):
            s=np.nonzero(sig[i-1])[0]; o=np.nonzero(ok[i-1]&~sig[i-1])[0]; o=rng.choice(o,min(40,len(o)),replace=False); rows=[]
            for j in [*s,*o]:
                t=p.tk[j]; a,b=raw[t].loc[p.idx[i-1]] if p.idx[i-1] in raw[t].index else None,raw[t].loc[p.idx[i]] if p.idx[i] in raw[t].index else None
                if a is None or b is None or not b["Open"]>0: continue
                rows.append(dict(t=t,sig=bool(sig[i-1,j]),prev=float(a["Close"]),open=float(b["Open"]),close=float(b["Close"]),high=float(b["High"]),low=float(b["Low"]),
                    earn=bool(er[i-1,j]),atrp=float(p.atrp.values[i-1,j]),dv=float(p.dv.values[i-1,j]),spyup=bool(p.spyup.values[i-1])))
            out.append((p.idx[i],pd.DataFrame(rows)))
    os.makedirs(D,exist_ok=True); pickle.dump(out,open(f,"wb")); return out
def fetch():
    import requests; from dotenv import load_dotenv; load_dotenv(R+"/.env"); from concurrent.futures import ThreadPoolExecutor
    h={"APCA-API-KEY-ID":os.environ["APCA_API_KEY_ID"],"APCA-API-SECRET-KEY":os.environ["APCA_API_SECRET_KEY"]}; t0=time.time(); P=plan()
    def day(x):
        d,df=x; f=f"{D}/{d:%Y%m%d}.pkl"
        if os.path.exists(f) or df.empty or time.time()-t0>140: return
        a=pd.Timestamp(d.date()).tz_localize(NY); q=dict(symbols=",".join(s.replace("-",".") for s in df.t),timeframe="1Min",start=(a+pd.Timedelta(hours=8)).isoformat(),
            end=(a+pd.Timedelta(hours=16)).isoformat(),limit=10000,feed="sip",adjustment="split"); B={}
        while True:
            r=requests.get("https://data.alpaca.markets/v2/stocks/bars",params=q,headers=h,timeout=60)
            if r.status_code==429: time.sleep(5); continue
            r.raise_for_status(); j=r.json()
            for k,v in (j.get("bars") or {}).items(): B.setdefault(k.replace(".","-"),[]).extend((b["t"],b["o"],b["h"],b["l"],b["c"]) for b in v)
            if not j.get("next_page_token"): break
            q["page_token"]=j["next_page_token"]
        out={}
        for k,v in B.items():
            t=pd.to_datetime([x[0] for x in v],utc=True).tz_convert(NY); out[k]=(np.array(t.hour*60+t.minute),np.array([x[1:] for x in v],float))
        pickle.dump(out,open(f+".tmp","wb")); os.replace(f+".tmp",f)
    with ThreadPoolExecutor(4) as ex: list(ex.map(day,P))
    print("days ready:",sum(os.path.exists(f"{D}/{d:%Y%m%d}.pkl") for d,_ in P),"of",len(P),"| %.0f s"%(time.time()-t0))
def load():
    rows=[]; paths=[]; miss=0; odd=0
    for d,df in plan():
        f=f"{D}/{d:%Y%m%d}.pkl"
        if not os.path.exists(f): continue
        B=pickle.load(open(f,"rb")); end=960
        for r in df.to_dict("records"):
            b=B.get(r["t"])
            if b is None: miss+=1; continue
            m,x=b; day=(m>=570)&(m<960); pre=(m>=480)&(m<565)
            if day.sum()<30: miss+=1; continue
            k=x[day][0,0]/r["open"]
            if abs(k-1)>.02:                              # split seen by one source only: put Yahoo's prices on Alpaca's scale
                odd+=1; 
                for c in ("prev","open","close"): r[c]*=k
            r["pre"]=x[pre][-1,3]/r["prev"]-1 if pre.any() else np.nan; r["d"]=d; r["gap"]=r["open"]/r["prev"]-1
            rows.append(r); paths.append(x[day]/r["open"]-1)
    e=np.array([abs((1+q[-1,3])/(a["close"]/a["open"])-1) for a,q in zip(rows,paths)]); print("minute prices vs daily close: typical difference %.2f%%, over 1%%: %d"%(100*np.median(e),(e>.01).sum()))
    print("stock-days %d, without minute prices %d, price scale adjusted %d"%(len(rows),miss,odd)); return pd.DataFrame(rows),paths
def outcome(x,close,tp,sl,slip=.0005):
    a=np.argmax(x[:,1]>=tp) if tp and (x[:,1]>=tp).any() else 10**6; b=np.argmax(x[:,2]<=-sl) if sl and (x[:,2]<=-sl).any() else 10**6
    if a==b==10**6: return close,"close"
    if b<=a: return (min(-sl,x[b,0]) if b>0 else -sl)-slip,"stop"
    return max(tp,x[a,0]) if a>0 else tp,"target"
def stat(v,d):
    g=pd.Series(v).groupby(np.asarray(d)).agg(["sum","count"]); mu=np.mean(v); se=np.sqrt(((g["sum"]-mu*g["count"])**2).sum())/len(v); return 1e4*mu,mu/se
def report(cost=.001):
    r,X=load(); r["ret"]=r.close/r.open-1; pos=(r.pre>0).values; S=r.sig.values
    def run(ix,tp,sl): return zip(*(outcome(X[i],r.ret.values[i],tp,sl) for i in ix))
    print("days",r.d.nunique(),"| signals %d, positive pre-market %d (%.0f a day), no pre-market trade %d"%(S.sum(),(S&pos).sum(),(S&pos).sum()/r.d.nunique(),(S&r.pre.isna().values).sum()))
    print("\n+2%% / -2%%, average per trade after %.2f%% cost, bps (t, days as clusters)"%(100*cost)); print("%-52s %6s %12s %5s | %6s %5s %5s"%("","trades","avg","win","target","stop","close"))
    def line(n,m,tp=.02,sl=.02):
        ix=np.nonzero(m)[0]
        if len(ix)<20: return
        v,w=run(ix,tp,sl); v=np.array(v)-cost; w=np.array(w); a,t=stat(v,r.d.values[ix]); print("%-52s %6d %6.1f (%4.1f) %4.0f%% | %5.0f%% %4.0f%% %4.0f%%"%(n,len(ix),a,t,100*(v>0).mean(),*(100*(w==k).mean() for k in ("target","stop","close"))))
    line("THE RULE: signal, pre-market up",S&pos); line("comparison: no signal, pre-market up",~S&pos); line("signal, pre-market down or flat",S&(r.pre<=0).values); line("all stocks (signal or not)",S|~S)
    line("signal, opened above yesterday's close (all, also without pre-market trades)",S&(r.gap>0).values); line("no signal, opened above yesterday's close",~S&(r.gap>0).values)
    line("THE RULE, no target or stop (open to close)",S&pos,None,None); line("comparison, hold open to close",~S&pos,None,None)
    print("- parts of the rule")
    y=r.d.dt.year.values
    for a,b in ((2017,2019),(2020,2022),(2023,2026)): line("  %d-%d"%(a,b),S&pos&(y>=a)&(y<=b))
    line("  SPY above its 200-day average",S&pos&r.spyup.values); line("  SPY below",S&pos&~r.spyup.values)
    for a,b in ((0,.005),(.005,.01),(.01,.02),(.02,1)): line("  pre-market up %.1f to %.1f%%"%(100*a,100*b),S&(r.pre>a).values&(r.pre<=b).values)
    line("  no earnings report overnight",S&pos&~r.earn.values)
    rk=r.dv.where(S&pos).groupby(r.d).rank(ascending=False).values; line("  5 most traded per day",rk<=5); q=r.atrp.values; line("  calm stocks (normal daily move under 2%)",S&pos&(q<.02)); line("  volatile stocks (3%+)",S&pos&(q>=.03))
    print("\nTarget (down) x stop (across): average after cost, bps - RULE minus nothing | in brackets: comparison stocks"); L=[.01,.015,.02,.03,.04,None]; f=lambda z:"none" if z is None else "%.1f%%"%(100*z)
    A,B=np.nonzero(S&pos)[0],np.nonzero(~S&pos)[0]; print("%8s"%""+"".join("%16s"%f(s) for s in L))
    for tp in L:
        o=[]
        for sl in L:
            a=np.array(list(run(A,tp,sl))[0])-cost; b=np.array(list(run(B,tp,sl))[0])-cost; o.append("%7.1f (%5.1f)"%(1e4*a.mean(),1e4*b.mean()))
        print("%8s"%f(tp)+"".join("%16s"%x for x in o))
    v=np.array(list(run(A,.02,.02))[0]); dd=pd.Series(v-cost).groupby(r.d.values[A]).mean(); print("\nBuying all of them each day, equal money: average day %.2f%%, positive days %.0f%%, worst %.1f%%, best %.1f%% | before costs %.1f bps a trade"%(100*dd.mean(),100*(dd>0).mean(),100*dd.min(),100*dd.max(),1e4*v.mean()))
if __name__=="__main__": {"fetch":fetch,"report":report}[sys.argv[1] if len(sys.argv)>1 else "report"]()
