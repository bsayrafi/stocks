#!/usr/bin/env python3
"""
candidate_plans/run_group_strength_test.py - GROUP STRENGTH idea (30 Dec 2026): buy a stock when its whole group beats SPY together.
RULES AND PASS MARK WRITTEN BEFORE THE FIRST RUN (nothing tuned afterwards).

Group   = the stock + its 5 closest peers: highest correlation of (daily return - beta*SPY) over the previous 250 days, among S&P 500
          members on that date, refreshed every 21 days. No industry labels (those exist only for today's members).
Signals (after the close; buy at the NEXT OPEN)
  A month   : group's average 21-day return minus SPY is in the top 10% of all groups, 5 of 6 members beat SPY, stock above its EMA20
  B quarter : the same with 63 days
  C burst   : TODAY the group's average move minus SPY is 3+ of its own normal daily moves (std, previous 250 days), 5 of 6 beat SPY
Measure = return from next open to the close 5 / 10 / 20 days later, minus the average S&P 500 stock of the same universe, and minus
          stocks with the same own 21-day (B: 63-day) momentum and volatility ("matched": does the GROUP add anything?).
Pass    = one signal and universe with +, t >= 2 at 10 days, in BOTH 2005-2015 and 2016-2026, and the matched excess + in both.
Usage: python candidate_plans/run_group_strength_test.py   (offline, uses the caches of run_trend_earnings_gap_test.py)
"""
import sys,os,warnings,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import run_trend_earnings_gap_test as T
K=5; HS=(5,10,20)
def nw(x,l):
    x=x[np.isfinite(x)]; n=len(x); e=x-x.mean(); v=(e*e).sum()
    for k in range(1,l+1): v+=2*(1-k/(l+1))*(e[k:]*e[:-k]).sum()
    return x.mean()/np.sqrt(v)*n
def signals(p):
    r=p.r.values; m=p.spy.pct_change().values; mem=p.mem.values; n,N=r.shape; C=p.C
    x21=(C/C.shift(21)-1).sub(p.spy/p.spy.shift(21)-1,axis=0).values; x63=(C/C.shift(63)-1).sub(p.spy/p.spy.shift(63)-1,axis=0).values
    x1=r-m[:,None]; G={k:np.full((n,N),np.nan) for k in "ABC"}; cnt={k:np.zeros((n,N)) for k in "ABC"}; z=np.full((n,N),np.nan); peers={}
    for s in range(252,n,21):
        w=slice(s-250,s); ok=mem[s-1]&(np.isfinite(r[w]).mean(axis=0)>.95); c=np.nonzero(ok)[0]
        y=np.nan_to_num(r[w][:,c]); mm=np.nan_to_num(m[w]); mm=mm-mm.mean(); y=y-y.mean(0); y=y-np.outer(mm,mm@y/(mm@mm))
        cr=np.corrcoef(y.T); np.fill_diagonal(cr,-9)
        for a,b in T.F.SHARE_CLASSES.items():                # two share classes of one company are not peers
            if a in p.tk and b in p.tk:
                i,j=p.tk.index(a),p.tk.index(b)
                if i in c and j in c: ii,jj=np.where(c==i)[0][0],np.where(c==j)[0][0]; cr[ii,jj]=cr[jj,ii]=-9
        top=np.argsort(-cr,axis=1)[:,:K]; g=np.hstack([c[:,None],c[top]]); e=min(s+21,n); peers[s]=(c,g)
        hist=x1[w][:,g].mean(axis=2); sd=np.nanstd(hist,axis=0)
        for k,x in (("A",x21),("B",x63),("C",x1)):
            q=x[s:e][:,g]; G[k][s:e,c]=np.nanmean(q,axis=2); cnt[k][s:e,c]=(q>0).sum(axis=2)
        z[s:e,c]=G["C"][s:e,c]/sd
    S={}; up=(C>p.e20).values&mem
    for k in "AB":
        rk=pd.DataFrame(np.where(mem,G[k],np.nan)).rank(axis=1,pct=True).values; S[k]=(rk>.9)&(cnt[k]>=5)&up
    S["C"]=(z>=3)&(cnt["C"]>=5)&mem
    return S,peers,x21,x63
def run(w):
    p=T.prep(w); S,peers,x21,x63=signals(p); a,b=p.rng; d=np.asarray((p.idx>=a)&(p.idx<=b)); mem=p.mem.values; top=(p.rk<=100).values
    print("\n#####",p.rng); vol=p.atrp.values
    def cells(x,q=5,v=3):
        f=lambda y,n:np.ceil(pd.DataFrame(np.where(mem,y,np.nan)).rank(axis=1,pct=True).values*n)
        return f(x,10)*10+f(vol,v)
    cl={"A":cells(x21),"B":cells(x63),"C":cells(x21)}
    print("%-22s %7s %6s | "%("excess, bps (t)","cases","days")+" | ".join("%2d days: vs avg       matched     win"%h for h in HS))
    res={}
    for un,U in (("all S&P 500",mem),("top 100 traded",top)):
        for k,nm in (("A","A month"),("B","B quarter"),("C","C burst")):
            s=S[k]&U; s[~d]=False; out=[]
            for h in HS:
                f=(p.C.shift(-h)/p.O.shift(-1)-1).values; f=np.where(mem,f,np.nan); base=np.nanmean(np.where(U,f,np.nan),axis=1)
                ex=np.where(s,f-base[:,None],np.nan); M=np.full_like(f,np.nan)
                for i in np.nonzero(s.any(axis=1))[0]:
                    t=pd.Series(np.where(s[i],np.nan,f[i])).groupby(cl[k][i]).mean(); M[i]=f[i]-pd.Series(cl[k][i]).map(t).values
                M=np.where(s,M,np.nan); q=np.nanmean(ex,axis=1); qm=np.nanmean(M,axis=1)
                q0,qm0=np.where(np.isfinite(q),q,np.nan),np.where(np.isfinite(qm),qm,np.nan)
                out.append("%5.0f (%4.1f) %5.0f (%4.1f) %3.0f%%"%(1e4*np.nanmean(q0),nw(q0,h),1e4*np.nanmean(qm0),nw(qm0,h),100*np.nanmean(ex[np.isfinite(ex)]>0)))
            print("%-14s %-9s %6d %5d | "%(un,nm,s.sum(),s.any(axis=1).sum())+" | ".join(out))
    spy=p.spy[a:b]; r=spy.pct_change().dropna(); print("\nAccount: 5 slots x 20%%, most-traded signals first, sell at first close below EMA20 or after 20 days, 0.10%% cost, SPY %.1f%% DD %.1f%% Sharpe %.2f"%(100*((spy.iloc[-1]/spy.iloc[0])**(252/len(spy))-1),100*(spy/spy.cummax()-1).min(),r.mean()/r.std()*252**.5))
    print("%-34s  CAGR     DD   Sharpe"%"")
    for un,U in (("all",mem),("top 100",top)):
        for k in "ABC":
            s=S[k]&U; new=s&~np.vstack([np.zeros((1,s.shape[1]),bool),s[:-1]]); T.line("%s %s"%(k,un),T.sim(p,20,"ema20",sig=new))
    if w=="new":
        print("\nCybersecurity, last 12 months: first day of each signal, and next open -> close 20 days later (or last price)")
        O=p.O.values; C=p.C.values
        for t in ("PANW","FTNT","OKTA","CRWD"):
            if t not in p.tk: print(t,"not in data"); continue
            j=p.tk.index(t); s0=max(peers); c,g=peers[s0]; pr=[p.tk[x] for x in g[np.where(c==j)[0][0]][1:]] if j in c else None; print(t,"member since",str(p.idx[p.mem[t].values.argmax()].date()),"peers:",pr)
            for k in "ABC":
                s=S[k][:,j]; q=[i for i in range(len(s)-250,len(s)-1) if s[i] and not s[max(0,i-10):i].any()]
                print("   ",k,["%s %+.0f%%"%(p.idx[i].date(),100*(C[min(i+20,len(C)-1),j]/O[i+1,j]-1)) for i in q])
if __name__=="__main__":
    for w in ("old","new"): run(w)
