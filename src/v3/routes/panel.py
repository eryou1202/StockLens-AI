"""Calendar-aligned features, executable reference returns and maturity gates."""
import numpy as np
import pandas as pd


def eligible(signal, maturity, boundary):
    # Five full sessions strictly between final settlement and the fit date.
    return (signal < boundary-21) & (maturity+5 < boundary)


def shift(a,k):
    x=np.full_like(a,np.nan)
    x[k:]=a[:-k]
    return x


def rolling(x,n,kind="mean",min_count=None):
    return getattr(pd.DataFrame(x).rolling(n,min_periods=min_count or n),kind)().to_numpy(dtype="f4")


def rank(x,active):
    x=np.where(active,x,np.nan)
    q=pd.DataFrame(x)
    low=q.quantile(.01,axis=1)
    high=q.quantile(.99,axis=1)
    pct=q.clip(low,high,axis=0).rank(axis=1,pct=True).to_numpy(dtype="f4")
    return np.nan_to_num((pct-.5)*3.46)


def bounds(p):
    wide=np.array([s.startswith("68") for s in p.symbols])
    chi=np.array([s.startswith("30") for s in p.symbols])
    date=np.asarray(p.days)[:,None]
    pct=np.where(wide | (chi & (date>="2020-08-24")),20,
                 np.where((p.st==1)&(date<"2026-07-06"),5,10))
    ref=np.rint(p.ref.astype(float)*100)
    def side(sign,actual):
        rule=np.floor((ref*(100+sign*pct)+50)/100)/100
        return np.where(p.unlimited,sign*np.inf,np.where(np.isfinite(actual),actual,rule))
    return side(-1,p.lower),side(1,p.upper)


class Panel:
    def __init__(self,p,strict=False):
        self.p=p
        self.sector_start=(p.sector.first if hasattr(p.sector,"first") else
                           min((t for t,_ in p.sector),default=len(p.days)))
        c=p.close*p.factor
        valid=np.isfinite(c)&~p.halt&(p.amount>0)
        p.adv=rolling(np.where(p.halt,0,p.amount),20)
        self.mask=valid & (p.st!=1) & (p.adv>=5e7) & np.isfinite(shift(c,60))
        if strict:
            self.mask &= p.st==0
        lo,hi=bounds(p)
        opening=(p.op>0)&~p.halt&(p.ref>0)
        self.buy=opening & (p.st!=1) & (p.op<hi-.0001) & (p.op*1.001<=np.minimum(p.ref*1.04,hi))
        if hasattr(p,"exit_only"):
            permitted=(p.st==0)&~p.exit_only
            self.mask &= permitted
            self.buy &= permitted
        self.sell=opening & (p.op>lo+.0001) & (p.op*.999>=lo)
        prev=shift(c,1)
        ret=c/prev-1
        self.ret=ret
        tr=np.maximum(p.high-p.low,np.maximum(abs(p.high-p.ref),abs(p.low-p.ref)))
        self.atr=rolling(tr*p.factor,20,min_count=12)/p.factor
        m=p.index["000300.SH"]
        sm=p.index["000852.SH"]
        r=pd.Series(m).pct_change(fill_method=None)
        vol=rolling(ret,20,"std",14)
        self.vol=vol
        size_proxy=np.log(np.maximum(p.adv,1))
        mom=c/shift(c,20)-1
        factors=[shift(c,5)/shift(c,60)-1,-rolling(np.minimum(ret,0)**2,20,min_count=14),
                 c/rolling(c,60,"max",45)-1,-rolling(p.turn,20,"std",12),
                 -abs(ret)/np.maximum(p.amount,1),-c/shift(c,5)+1,
                 -vol, size_proxy, mom, c/rolling(c,20,min_count=15)-1,
                 rolling(p.amount,5)/np.maximum(p.adv,1),-self.atr/p.close]
        self.x=np.stack([rank(a,self.mask) for a in factors],axis=2)
        self.x[~self.mask]=0
        width=(c>rolling(c,50,min_count=40))&self.mask
        count=np.maximum(self.mask.sum(axis=1),1)
        breadth=width.sum(axis=1)/count
        adv=((c>prev)&self.mask).sum(axis=1)/count
        down=((p.close<=lo+.0001)&self.mask).sum(axis=1)/count
        up=((p.close>=hi-.0001)&self.mask).sum(axis=1)/count
        bench=pd.Series(m)
        vol20=r.rolling(20).std()
        features=pd.DataFrame(dict(trend=bench.pct_change(60)/vol20.clip(lower=.0001),
              width=breadth,vol=vol20,down=down,style=pd.Series(sm).pct_change(20)-bench.pct_change(20)))
        win=features.shift(1).rolling(252,min_periods=20)
        z=((features-win.mean())/win.std().clip(lower=.0001)).clip(-3,3)
        self.query=np.stack([z.trend,z.width,(z.vol+z.down)/2,z["style"]],axis=1)
        ma20=bench.rolling(20).mean()
        ma60=bench.rolling(60).mean()
        widths=pd.Series(adv).rolling(5).mean()
        weak=((bench<ma20)&(bench<ma60)&(ma20.diff(5)<0))|((adv<.3)&(widths<.45)&(down>up))
        panic=(r.rolling(10).std()>=.022)|(bench.rolling(5).apply(
            lambda v:(v/np.maximum.accumulate(v)-1).min(),raw=True)<=-.05)
        strong=(bench>ma20)&(bench>ma60)&(ma20.diff(5)>0)&(ma60.diff(5)>0)
        self.weather=np.where(weak|panic,0,np.where(strong&(adv>=.55)&(widths>=.5)&(up>=down),.6,.3))
        self.labels()

    def labels(self):
        p=self.p
        n,m=p.op.shape
        # Non-reinvested dividends and split-adjusted quantities from entry to exit.
        # A buyer on the ex-date is not entitled to the distribution that morning.
        shares=np.ones((n,m),dtype="f4")
        dividends=np.zeros_like(shares)
        exit_at=np.full((n,m),n,dtype=np.int32)
        terminal=np.zeros((n,m),bool)
        pay=np.arange(n,dtype=np.int32)
        for d,events in p.actions.items():
            for s,e in events.items():
                if e.delist:
                    terminal[d,p.ids[s]]=True
                shares[d,p.ids[s]]=1+e.bonus
                dividends[d,p.ids[s]]=e.dividend
                if e.pay_day:
                    pay[d]=max(pay[d],np.searchsorted(p.days,e.pay_day))
        for i in reversed(range(n)):
            exit_at[i]=np.where(self.sell[i]|terminal[i],i,exit_at[i+1] if i+1<n else n)
        self.mat=np.full(n,n,dtype=int)
        self.y=np.full((n,m,2),np.nan,dtype="f4")
        self.raw=np.full_like(self.y,np.nan)
        self.draw=np.full((n,m),np.nan,dtype="f4")
        self.scale=np.zeros((n,2))
        # Standard notional above the minimum-commission threshold. Cost per leg
        # includes 10 bp slippage, 3 bp commission and the date-specific fees.
        dates=np.array(p.days)
        trans=np.where(dates<"2022-04-29",.00002,.00001)
        stamp=np.where(dates<"2023-08-28",.001,.0005)
        np.cumprod(shares,axis=0,out=shares)
        dividends[1:]*=shares[:-1]
        np.cumsum(dividends,axis=0,out=dividends)
        for i in range(60,n-21):
            j=np.flatnonzero(self.mask[i]&self.buy[i+1])
            if len(j)<3:
                continue
            maturity=i+21
            for k,h in enumerate((10,20)):
                at=exit_at[i+1+h,j]
                last=int(at.max())
                if last>=n:
                    break
                maturity=max(maturity,last,int(pay[i+2:last+1].max()))
                entry=p.op[i+1,j]*1.001*(1+.0003+trans[i+1])
                sale=np.where(terminal[at,j],0,p.op[at,j]*shares[at,j]*.999*(1-.0003-trans[at]-stamp[at]))
                sale=(sale+dividends[at,j]-dividends[i+1,j])/shares[i+1,j]
                net=sale/entry-1
                excess=net-np.median(net)
                scale=max(.005,np.median(np.abs(excess))*1.4826)
                self.raw[i,j,k]=net
                self.scale[i,k]=scale
                self.y[i,j,k]=np.clip(excess/scale,-3,3)
            else:
                self.mat[i]=maturity
                self.draw[i,j]=np.minimum(0,self.raw[i,j,1])**2
        self.valid=np.isfinite(self.y).all(axis=2)

    def matured(self,t):
        return np.flatnonzero(eligible(np.arange(len(self.mat)),self.mat,t))
