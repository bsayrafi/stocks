#!/usr/bin/env python3
"""
candidate_plans/run_trend_earnings_gap_test.py - TREND PLAN candidate (30 Dec 2026): ride the drift after a strong earnings gap.
Buy at the next open when a top-100 (20-day dollar volume) S&P 500 stock gapped up 1.5x+ its 20-day ATR on earnings and closed
above its open; sell at the open after the first close below EMA20, or after 20 trading days. 5 slots x 20%, 0.10% round trip.

Usage (repo root):  python candidate_plans/run_trend_earnings_gap_test.py [exits|robust|signals|gap] [new|old]
  exits   exit rules compared, both periods      robust  random control, years, neighbours, split with the overnight plan
  signals first screen of 14 trend signals       gap     event study of the earnings gap
new = Dec 2016 - Dec 2026 (cache/overnight_full_test/prices.pkl), old = Jun 2005 - 2015 (cache/trend_gap/prices_2004_2016.pkl,
Yahoo; only about 270-380 of 500 members have prices). Offline: no downloads.
"""
import sys,os,numpy as np,pandas as pd
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[R,R+"/candidate_plans",R+"/overnight_gap"]
import run_overnight_g2_refill_full_test as F
class P: pass
def build(which="new"):
    if which=="new": data=pd.read_pickle(R+"/cache/overnight_full_test/prices.pkl")["data"]
    else: data=pd.read_pickle(R+"/cache/trend_gap/prices_2004_2016.pkl")
    p=P(); idx=data["SPY"].index; tk=sorted(t for t in data if t!="SPY")
    g=lambda c: pd.DataFrame({t:data[t][c] for t in tk}).reindex(idx).astype(float)
    O,H,L,C,A,V=(g(c) for c in ("Open","High","Low","Close","Adj Close","Volume")); adj=A/C
    p.idx,p.tk=idx,tk; p.C=A; p.O=O*adj; p.H=H*adj; p.L=L*adj; p.raw=C; p.dv=C*V; p.V=V
    s=data["SPY"]; p.spy=s["Adj Close"].astype(float); p.spyO=(s["Open"]*s["Adj Close"]/s["Close"]).astype(float)
    hist=pd.read_csv(F.MEMBERSHIP_CSV,parse_dates=["date"]).sort_values("date"); sn=F.snapshot_sets(hist,idx[0])
    sd=np.array([d for d,_ in sn],dtype="datetime64[ns]"); pos=np.searchsorted(sd,idx.values.astype("datetime64[ns]"),side="right")-1
    col={t:i for i,t in enumerate(tk)}; M=np.zeros((len(idx),len(tk)),bool); nm=np.zeros(len(idx))
    for k in np.unique(pos[pos>=0]):
        cs={next((c for c in F.ALIASES.get(x,[])+[x] if c in col),None) for x in sn[k][1]}-{None}
        rows=np.nonzero(pos==k)[0]; M[np.ix_(rows,[col[c] for c in cs])]=True; nm[rows]=len(sn[k][1])
    p.mem=pd.DataFrame(M,index=idx,columns=tk)&p.C.notna(); p.nm=pd.Series(nm,index=idx)
    ev=pd.read_pickle(R+"/overnight_gap/earnings_cache.pkl")["events"]
    E=np.zeros_like(M)   # E[i]=True : an earnings release happens between close i and open i+1  (AMC on i, or BMO on i+1)
    iv=idx.values.astype("datetime64[ns]")
    for t,ds in ev.items():
        if t not in col: continue
        for d in ds:
            d=pd.Timestamp(d)
            if d.tzinfo is not None: d=d.tz_localize(None)
            day=np.datetime64(d.normalize(),"ns"); i=np.searchsorted(iv,day)
            if d.hour<12: i-=1
            if 0<=i<len(iv): E[i,col[t]]=True
    p.earn=pd.DataFrame(E,index=idx,columns=tk)
    pc=p.C.shift(1); tr=np.maximum(p.H-p.L,np.maximum((p.H-pc).abs(),(p.L-pc).abs()))
    p.atr=tr.rolling(20,min_periods=15).mean(); p.atrp=p.atr/p.C
    p.sma200=p.C.rolling(200).mean(); p.sma50=p.C.rolling(50).mean()
    p.e10=p.C.ewm(span=10,adjust=False,min_periods=10).mean(); p.e20=p.C.ewm(span=20,adjust=False,min_periods=20).mean()
    adv=p.dv.rolling(20,min_periods=15).mean().where(p.mem)
    for a,b in F.SHARE_CLASSES.items():
        if a in adv and b in adv: adv[a]=adv[a].where(adv[b].isna())
    p.rk=adv.rank(axis=1,ascending=False); p.spyup=p.spy>p.spy.rolling(200).mean()
    r=p.C.pct_change(fill_method=None); m=p.spy.pct_change()
    mx,mm=r.rolling(252,min_periods=60).mean(),m.rolling(252,min_periods=60).mean()
    p.beta=(r.mul(m,axis=0).rolling(252,min_periods=60).mean()-mx.mul(mm,axis=0)).div(m.rolling(252,min_periods=60).var(),axis=0)
    p.r=r; return p
def signals(p):
    C,H,L,O=p.C,p.H,p.L,p.O; S={}
    hi20=H.rolling(20).max().shift(1); hi55=H.rolling(55).max().shift(1); hi252=H.rolling(252,min_periods=200).max()
    fresh=lambda x:x&~(x.shift(1).rolling(5,min_periods=1).max().fillna(0)>0)
    b20=C>hi20; S["01 fresh 20d breakout"]=fresh(b20); S["02 fresh 55d breakout"]=fresh(C>hi55)
    S["03 near 52w high (2%)"]=C>=0.98*hi252
    S["04 20d breakout + vol 1.5x"]=fresh(b20)&(p.V>1.5*p.V.rolling(20).mean().shift(1))
    m=p.spy.pct_change(); st=(p.r>0)&(p.r.sub(m,axis=0)>0); S["05 3 up days beating SPY"]=st&st.shift(1,fill_value=False)&st.shift(2,fill_value=False)
    S["06 EMA10 crosses above EMA20"]=(p.e10>p.e20)&(p.e10.shift(1)<=p.e20.shift(1))&(C>p.sma200)
    u=p.rk<=100
    def q(x,uni,f): 
        y=x.where(uni).rank(axis=1,pct=True); return y>1-f
    p.m6=C.shift(5)/C.shift(126)-1; p.m1=C/C.shift(21)-1; p.m12=C.shift(21)/C.shift(252)-1
    def fam(uni):
        d={}; t6=q(p.m6,uni,.2)
        d["07 6-month momentum top 20%"]=t6; d["08 1-month momentum top 20%"]=q(p.m1,uni,.2)
        d["09 6-month mom + 5d dip"]=t6&(C<C.shift(5))&(C>p.sma50); d["10 6-month mom + fresh 20d brk"]=t6&S["01 fresh 20d breakout"]
        d["14 12-1 momentum top 20%"]=q(p.m12,uni,.2); return d
    gap=(O-C.shift(1))/p.atr.shift(1); S["11 earnings gap 1.5 ATR+, green"]=p.earn.shift(1,fill_value=False)&(gap>=1.5)&(C>O)
    S["12 MA stack (20>50>200)"]=(C>p.e20)&(p.e20>p.sma50)&(p.sma50>p.sma200)
    S["13 big up day 1.5 ATR, strong close"]=((C-C.shift(1))>=1.5*p.atr.shift(1))&((C-L)>=.75*(H-L))&~p.earn.shift(1,fill_value=False)
    return S,fam
import warnings; warnings.filterwarnings("ignore")
def prep(w):
    p=build(w); C,O=p.C,p.O; p.gap=(O-C.shift(1))/p.atr.shift(1)
    p.sig=p.earn.shift(1,fill_value=False)&(p.gap>=1.5)&(C>O)&(p.rk<=100)
    p.c,p.o,p.h,p.l,p.a,p.e=C.ffill().values,O.values,p.H.values,p.L.values,p.atr.values,p.e10.values
    p.e2=p.e20.values; p.s=p.sig.values; p.rkv=p.rk.values; p.su=p.spyup.values; p.en=p.earn.values
    p.rng=("2016-12-12","2026-12-10") if w=="new" else ("2005-06-01","2015-12-31"); return p
def sim(p,hold=20,exit=None,stop=None,slots=5,spyf=False,cost=10,sig=None,wt=None,preearn=True,entry="open"):
    i0,i1=np.searchsorted(p.idx,pd.Timestamp(p.rng[0])),np.searchsorted(p.idx,pd.Timestamp(p.rng[1]),side="right")-1
    s=p.s if sig is None else sig; W=wt or 1/slots; eq=1.;cash=1.; pos={}; E=[];T=[];X=[]; pend=[];sell=set()
    hc=cost/2e4
    for i in range(i0,i1+1):
        for j in list(sell):                      # exits decided last night, sold at this open
            q=pos[j]; px=p.o[i,j]
            if not np.isfinite(px): continue
            cash+=q["n"]*px*(1-hc); T.append((j,q["i"],i,px*(1-hc)/(q["px"]*(1+hc))-1)); del pos[j]
        sell={j for j in sell if j in pos}
        for j in pend:
            if len(pos)>=slots or j in pos or not np.isfinite(p.o[i,j]): continue
            amt=min(W*eq,cash); 
            if amt<=1e-6: continue
            n=amt/(p.o[i,j]*(1+hc)); cash-=amt; pos[j]=dict(n=n,px=p.o[i,j],i=i,hi=p.o[i,j],low=p.l[i-1,j],atr=p.a[i-1,j])
        pend=[]
        for j in list(pos):
            q=pos[j]
            if stop and j not in sell and p.l[i,j]<=q["px"]*(1-stop):
                px=min(p.o[i,j],q["px"]*(1-stop)) if i>q["i"] else q["px"]*(1-stop)
                cash+=q["n"]*px*(1-hc); T.append((j,q["i"],i,px*(1-hc)/(q["px"]*(1+hc))-1)); del pos[j]
        val=sum(q["n"]*p.c[i,j] for j,q in pos.items()); eq=cash+val; E.append(eq); X.append(val/eq)
        for j,q in pos.items():
            q["hi"]=max(q["hi"],p.c[i,j]); d=i-q["i"]+1; out=d>=hold
            if exit=="ema10": out|=p.c[i,j]<p.e[i,j]
            if exit=="ema20": out|=p.c[i,j]<p.e2[i,j]
            if exit=="daylow": out|=p.c[i,j]<q["low"]
            if exit=="atr3": out|=p.c[i,j]<q["hi"]-3*q["atr"]
            if exit=="atr2": out|=p.c[i,j]<q["hi"]-2*q["atr"]
            if preearn and p.en[i+1 if i+1<len(p.en) else i,j]: out=True
            if out: sell.add(j)
        if not spyf or p.su[i]:
            c=np.nonzero(s[i])[0]; pend=sorted(c,key=lambda j:p.rkv[i,j])
    e=pd.Series(E,index=p.idx[i0:i1+1]); r=e.pct_change().fillna(e.iloc[0]-1); t=pd.DataFrame(T,columns=["j","i","o","ret"])
    m=p.spy.pct_change()[r.index].fillna(0); b=np.cov(r,m)[0,1]/m.var(); al=(r-b*m)
    return dict(cagr=e.iloc[-1]**(252/len(e))-1,dd=(e/e.cummax().clip(lower=1)-1).min(),sh=r.mean()/r.std()*252**.5,n=len(t),win=(t.ret>0).mean(),avg=t.ret.mean(),
        aw=t.ret[t.ret>0].mean(),lo=t.ret[t.ret<=0].mean(),worst=t.ret.min(),hold=(t.o-t.i).mean(),ex=np.mean(X),beta=b,alpha=al.mean()*252,ta=al.mean()/al.std()*len(al)**.5,r=r,t=t)
def line(nm,x): print("%-34s %5.1f%% %6.1f%% %5.2f | %4d tr win %2.0f%% avg %5.2f%% (W %4.1f L %5.1f, worst %5.1f) hold %4.1fd inv %2.0f%% | beta %.2f alpha %5.1f%% t %.1f"%(nm,100*x["cagr"],100*x["dd"],x["sh"],x["n"],100*x["win"],100*x["avg"],100*x["aw"],100*x["lo"],100*x["worst"],x["hold"],100*x["ex"],x["beta"],100*x["alpha"],x["ta"]))
def run_exits():
    for w in ("new","old"):
        p=prep(w); s=p.spy[p.rng[0]:p.rng[1]]; r=s.pct_change().dropna()
        print("\n#####",p.rng,"SPY CAGR %.1f%% DD %.1f%% Sharpe %.2f"%(100*((s.iloc[-1]/s.iloc[0])**(252/len(s))-1),100*(s/s.cummax()-1).min(),r.mean()/r.std()*252**.5)); print("%-34s  CAGR     DD   Sharpe"%"5 slots x 20%, 0.10% round-trip cost")
        for h in (3,5,10,20,30): line("hold %d days"%h,sim(p,h))
        for x in ("ema10","ema20","daylow","atr2","atr3"): line("exit %s, max 20"%x,sim(p,20,x))
        for x in ("ema20","daylow","atr3"): line("exit %s, max 40"%x,sim(p,40,x))
        line("hold 20 + 8% stop",sim(p,20,stop=.08)); line("hold 20 + 12% stop",sim(p,20,stop=.12)); line("hold 20, SPY>SMA200",sim(p,20,spyf=True))
        line("hold 20, 3 slots x 1/3",sim(p,20,slots=3)); line("hold 20, 10 slots x 10%",sim(p,20,slots=10)); line("hold 20, cost 0.30%",sim(p,20,cost=30))

def run_robust():
    rng=np.random.default_rng(1)
    for w in ("new","old"):
        p=prep(w); print("\n#####",p.rng); B=dict(hold=20,exit="ema20"); x=sim(p,**B); line("CHOSEN",x)
        y=(1+x["r"]).groupby(x["r"].index.year).prod()-1; sy=(1+p.spy.pct_change()[x["r"].index].fillna(0)).groupby(x["r"].index.year).prod()-1
        print("year plan/SPY:",{k:"%.0f/%.0f"%(100*y[k],100*sy[k]) for k in y.index})
        t=x["t"].sort_values("ret"); print("avg trade w/o best 5/10/20: %.2f %.2f %.2f%%"%tuple(100*t.ret[:-k].mean() for k in (5,10,20)),"| best:",[(p.tk[a.j],str(p.idx[a.i].date()),round(100*a.ret)) for a in t.tail(5).itertuples()],"worst:",[(p.tk[a.j],str(p.idx[a.i].date()),round(100*a.ret)) for a in t.head(4).itertuples()])
        e=(1+x["r"]).cumprod(); u=e/e.cummax()<1; print("longest below peak: %d days; negative years %d of %d; months neg %.0f%%"%(max(len(list(g)) for k,g in __import__("itertools").groupby(u) if k),(y<0).sum(),len(y),100*(((1+x["r"]).resample("ME").prod()-1)<0).mean()))
        # random stocks from the top 100, same days, same exits
        sh=[];av=[];cg=[]
        ok=(p.rkv<=100)&np.isfinite(p.c)&(p.c>p.e2)
        for k in range(150):
            s=np.zeros_like(p.s)
            for i in np.nonzero(p.s.any(axis=1))[0]:
                c=np.nonzero(ok[i])[0]; s[i,rng.choice(c,min(p.s[i].sum(),len(c)),replace=False)]=True
            z=sim(p,sig=s,**B); sh.append(z["sh"]);av.append(z["avg"]);cg.append(z["cagr"])
        print("random top-100 stock above its EMA20, same days: CAGR %.1f%% avg trade %.2f%% Sharpe %.2f; share of 150 as good as plan: Sharpe %.1f%%, avg trade %.1f%%"%(100*np.mean(cg),100*np.mean(av),np.mean(sh),100*np.mean(np.array(sh)>=x["sh"]),100*np.mean(np.array(av)>=x["avg"])))
        er=p.earn.shift(1,fill_value=False); gr=p.C>p.O
        for g in (1,1.25,1.75,2,2.5): line("  gap %.2f+"%g,sim(p,sig=(er&(p.gap>=g)&gr&(p.rk<=100)).values,**B))
        for n in (50,75,150): line("  top %d"%n,sim(p,sig=(er&(p.gap>=1.5)&gr&(p.rk<=n)).values,**B))
        line("  no green rule",sim(p,sig=(er&(p.gap>=1.5)&(p.rk<=100)).values,**B)); line("  above SMA200",sim(p,sig=(p.sig&(p.C>p.sma200)).values,**B))
        line("  + 8% stop",sim(p,stop=.08,**B)); line("  + 10% stop",sim(p,stop=.10,**B)); line("  SPY>SMA200",sim(p,spyf=True,**B)); line("  3 slots x 1/3",sim(p,slots=3,**B)); line("  4 slots x 25%",sim(p,slots=4,**B)); line("  cost 0.30%",sim(p,cost=30,**B))
        line("  allowed to hold over next earnings",sim(p,preearn=False,**B))
        if w=="new":
            d=pd.read_csv(R+"/candidate_plans/overnight_tweaks/results/g2_refill_full_test_2026-12-13_trades.csv",parse_dates=["date"]); d=d[d.plan=="G2 0.25% + refill ranks 4-5"]
            n=(d.weight*d.net).groupby(d.date).sum().reindex(p.idx).fillna(0).shift(1).reindex(x["r"].index).fillna(0); a=x["r"]
            f=lambda r:"CAGR %.1f%% DD %.1f%% Sharpe %.2f"%(100*((1+r).prod()**(252/len(r))-1),100*((1+r).cumprod()/(1+r).cumprod().cummax()-1).min(),r.mean()/r.std()*252**.5)
            mo=lambda r:(1+r).resample("ME").prod()-1
            print("overnight plan (0.25%% version)  %s | corr daily %.2f monthly %.2f"%(f(n),n.corr(a),mo(n).corr(mo(a))))
            for k in (.9,.8,.7,.6,.5): print("  split overnight/trend %.0f/%.0f: %s"%(100*k,100-100*k,f(k*n+(1-k)*a)))
            wd=n.nsmallest(20).index; print("trend on the overnight plan's 20 worst nights: %.2f%% vs %.2f%%"%(100*a[wd].mean(),100*n[wd].mean()))
            print("signals per year",p.sig[p.rng[0]:p.rng[1]].sum(axis=1).groupby(lambda q:q.year).sum().to_dict()); 
            q=p.sig["2026-09-15":].stack(); print("recent signals:",[(k[1],str(k[0].date())) for k in q[q].index])

def run_signals(w):
    p=build(w); a,b=("2016-12-12","2026-12-10") if w=="new" else ("2005-06-01","2015-12-31")
    print(len(p.tk),p.idx[0].date(),p.idx[-1].date(),"extreme days >60%:",int(((p.r.abs()>.6)&p.mem).sum().sum()))
    S,fam=signals(p); H=[1,3,5,10,20]; days=(p.idx>=a)&(p.idx<=b)
    fwd={h:p.C.shift(-h)/p.C-1 for h in H}
    def nw(x,l):
        x=x-0; n=len(x); e=x-x.mean(); v=(e*e).sum()
        for k in range(1,l+1): v+=2*(1-k/(l+1))*(e[k:]*e[:-k]).sum()
        return x.mean()/np.sqrt(v)*n if v>0 else np.nan
    mid=p.idx[days][days.sum()//2]
    for nme,uni in (("TOP 100 by dollar volume",p.rk<=100),("RANKS 101-500",p.rk>100)):
        print("\n==",nme,"  excess over the average stock of the group, bps (t)   | halves at 5d | share of days"); 
        base={h:fwd[h].where(uni).mean(axis=1) for h in H}
        print("%-38s %6s "%("average stock, plain return","")+" ".join("%6.0f      "%(1e4*base[h][days].mean()) for h in H))
        SS=dict(S); SS.update(fam(uni))
        for k in sorted(SS):
            s=(SS[k]&uni); s=s[days]; out=[]; 
            for h in H:
                x=fwd[h][days].where(s).sub(base[h][days],axis=0)
                dm=x.mean(axis=1); cnt=x.notna().sum(axis=1); 
                ev=np.nansum(x.values)/max(cnt.sum(),1)      # per event mean
                z=x.sum(axis=1).values; t=nw(z,h) ; out.append("%6.0f (%4.1f)"%(1e4*ev,t))
                if h==5:
                    i=x.index<mid; hv=[1e4*np.nanmean(x[j].values) for j in (i,~i)]
            print("%-38s %6d "%(k,int(s.sum().sum()))+" ".join(out)+"  | %5.0f /%5.0f"%tuple(hv))

def run_gap(w):
    p=build(w); a,b=("2016-12-12","2026-12-10") if w=="new" else ("2005-06-01","2015-12-31")
    C,O,H,L=p.C,p.O,p.H,p.L; days=(p.idx>=a)&(p.idx<=b); D=p.idx[days]; mid=D[len(D)//2]
    gap=(O-C.shift(1))/p.atr.shift(1); er=p.earn.shift(1,fill_value=False); green=C>O
    Hs=[1,3,5,10,20]; fwd={h:C.shift(-h)/C-1 for h in Hs}; fo={h:C.shift(-h)/O.shift(-1)-1 for h in Hs}
    def show(nm,s,uni,f=fwd):
        s=(s&uni)[days]; out=[]; keep=None
        for h in Hs:
            x=f[h][days].where(s).sub(f[h].where(uni).mean(axis=1)[days],axis=0); v=x.stack()
            # cluster by calendar week (earnings seasons overlap)
            g=v.groupby(v.index.get_level_values(0).to_period("W")).agg(["sum","count"]); mu=v.mean(); 
            se=np.sqrt(((g["sum"]-mu*g["count"])**2).sum())/len(v); out.append("%5.0f (%4.1f)"%(1e4*mu,mu/se))
            if h==10: keep=v
        d=keep.index.get_level_values(0); sv=keep.sort_values(); k=min(10,len(sv)//5)
        print("%-40s %5d "%(nm,len(keep))+" ".join(out)+" | 10d: med %4.0f win %2.0f%% halves %4.0f/%4.0f, w/o best 10 %4.0f"%(1e4*keep.median(),100*(keep>0).mean(),1e4*keep[d<mid].mean(),1e4*keep[d>=mid].mean(),1e4*sv[:-k].mean()))
    top=lambda n:p.rk<=n
    print("excess vs group average, bps (t clustered by week) at",Hs)
    B=er&(gap>=1.5)&green
    show("BASE earn gap 1.5+, green, top100",B,top(100)); show("  buy next open instead",B,top(100),fo)
    for g in (0.5,1,2,3): show("  gap %.1f+"%g,er&(gap>=g)&green,top(100))
    show("  gap 1.5+, red candle",er&(gap>=1.5)&~green,top(100)); show("  gap 1.5+, any candle",er&(gap>=1.5),top(100))
    show("  big up day after earnings 1.5 ATR+",er&((C-C.shift(1))>=1.5*p.atr.shift(1)),top(100))
    show("  NOT earnings, gap 1.5+, green",~er&~p.earn&(gap>=1.5)&green,top(100))
    show("  earnings gap DOWN 1.5+, red",er&(gap<=-1.5)&~green,top(100)); show("  earnings gap DOWN 1.5+, any",er&(gap<=-1.5),top(100))
    for n in (30,50,150,200): show("  top %d"%n,B,top(n))
    show("  ranks 101-200",B,(p.rk>100)&(p.rk<=200)); show("  ranks 201-500",B,p.rk>200)
    show("  above SMA200",B&(C>p.sma200),top(100)); show("  below SMA200",B&~(C>p.sma200),top(100))
    su=pd.DataFrame(np.repeat(p.spyup.values[:,None],len(p.tk),1),index=p.idx,columns=p.tk)
    show("  SPY above SMA200",B&su,top(100)); show("  SPY below SMA200",B&~su,top(100))
    s=(B&top(100))[days]; print(s.sum().sort_values(ascending=False).head(12).to_dict()); print(s.sum(axis=1).groupby(s.index.year).sum().to_dict())
    x=fwd[10][days].where(s).stack(); print("plain 10d return by year (bps):",(1e4*x.groupby(x.index.get_level_values(0).year).mean()).round().to_dict())

if __name__=="__main__":
    m=sys.argv[1] if len(sys.argv)>1 else "exits"; w=sys.argv[2] if len(sys.argv)>2 else "new"
    {"exits":run_exits,"robust":run_robust,"signals":lambda:run_signals(w),"gap":lambda:run_gap(w)}[m]()
