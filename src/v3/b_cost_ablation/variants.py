"""Isolated B counterfactuals; no mutations to production modules."""
from types import FunctionType, SimpleNamespace
import numpy as np

from ..routes.models import Robust, signal, optimal
from ..backtest import execution as ex
from ..backtest.ledger import cents
from .snapshot import CACHE, save, read, digest

ARMS=("B_base","B1","B2","B3")


def gross20(a):
    """Use exactly Panel.valid, the same delayed exit and the same distribution rights."""
    p=a.p
    n,m=p.close.shape
    terminal=np.zeros((n,m),bool)
    split=np.ones((n,m),dtype="f4")
    cash=np.zeros_like(split)
    for t,events in p.actions.items():
        for s,e in events.items():
            j=p.ids[s]
            terminal[t,j]=e.delist
            split[t,j]=1+e.bonus
            cash[t,j]=e.dividend
    np.cumprod(split,axis=0,out=split)
    cash[1:]*=split[:-1]
    np.cumsum(cash,axis=0,out=cash)
    exits=np.minimum.accumulate(np.where(a.sell|terminal,np.arange(n,dtype="i4")[:,None],n)[::-1],axis=0)[::-1]
    out=np.full((n,m),np.nan,dtype="f4")
    dates=np.array(p.days)
    transfer=np.where(dates<"2022-04-29",.00002,.00001)
    stamp=np.where(dates<"2023-08-28",.001,.0005)
    for i in np.flatnonzero(a.valid.any(axis=1)):
        j=np.flatnonzero(a.valid[i])
        entry=i+1
        at=exits[entry+20,j]
        if np.any(at>a.mat[i]) or np.any(at>=n):
            raise ValueError("未成熟退出")
        opening=p.op[entry,j]
        proceeds=np.where(terminal[at,j],0,p.op[at,j]*split[at,j])
        distribution=cash[at,j]-cash[entry,j]
        out[i,j]=(proceeds+distribution)/split[entry,j]/opening-1
        # Reproduce the original net labels as an independent alignment check.
        paid=opening*1.001*(1+.0003+transfer[entry])
        sales=proceeds*.999*(1-.0003-transfer[at]-stamp[at])
        net=(sales+cash[at,j]-cash[entry,j])/split[entry,j]/paid-1
        if not np.array_equal(net.astype("f4"),a.raw[i,j,1]):
            raise ArithmeticError("净标签回算不一致 "+p.days[i])
    return out


def train(a,gross=False,record=None):
    model=Robust()
    if gross:
        view=SimpleNamespace(p=a.p,valid=a.valid,x=a.x,raw=np.broadcast_to(gross20(a)[:,:,None],a.raw.shape))
    else:
        view=a
    prev=None
    result={}
    for t,day in enumerate(a.p.days):
        ids=np.flatnonzero(a.mask[t])
        if len(ids)<3:
            continue
        if day[:7]!=prev or model.table is None:
            days=a.matured(t)
            if np.any(days>=t-21) or np.any(a.mat[days]+5>=t):
                raise ArithmeticError("purge/embargo")
            model.fit(view,days)
            prev=day[:7]
        score=model.predict(a.x[t])
        s=signal(a.p,ids,score,None,(1.,0.,0.),trained=model.table is not None)
        s.state="fitted" if s.long else "rule"
        result[t]=s
        if record is not None and s.long:
            record(t,score,s)
    return result


def build_predictions():
    from .snapshot import restore
    a=restore()
    paths=[]
    from scipy.stats import rankdata
    def observe(t,score,sig):
        ids=np.flatnonzero(a.valid[t])
        if len(ids)<3 or a.mat[t]>=len(a.p.days):
            return
        y=a.raw[t,ids,1]
        if np.ptp(y)==0 or np.ptp(score[ids])==0:
            return
        ic=np.corrcoef(rankdata(score[ids]),rankdata(y))[0,1]
        # Select on the full signal-day ranking, never replace an unexecutable name.
        picks=[a.p.ids[s] for s,r in sig.ranks.items() if r<=6 and a.valid[t,a.p.ids[s]]]
        ic_rows.append(dict(signal=a.p.days[t],session=a.p.days[t+1],exit_last=a.p.days[a.mat[t]],
            names=len(ids),ic=float(ic),observable_picks=len(picks),
            top6_net_minus_median=float(a.raw[t,picks,1].mean()-np.median(y)) if picks else None))
    for gross in (False,True):
        ic_rows=[]
        stream=train(a,gross,observe)
        path=CACHE/("gross.json" if gross else "net.json")
        save(path,{k:vars(v) for k,v in stream.items()})
        save(CACHE/(path.stem+"_ic.json"),ic_rows)
        paths.append(path)
        print(path.name,len(stream),a.p.days[min(t for t,s in stream.items() if s.long)],flush=True)
    save(CACHE/"signals.json",{p.name:digest(p) for p in paths})


def forecasts():
    from ..routes.models import Signal
    result={}
    for name,h in read(CACHE/"signals.json").items():
        if digest(CACHE/name)!=h:
            raise ValueError(name)
        result[name]={int(t):Signal(**s) for t,s in read(CACHE/name).items()}
    return {arm:result["gross.json" if arm=="B1" else "net.json"] for arm in ARMS}


def incremental(gross_fen):
    """One-way minimum commission surcharge; amount is in fen."""
    if gross_fen<=0:
        return 0.
    return max(0,500-(gross_fen*300+500000)//1000000)/gross_fen


def bind(fn,**overrides):
    # Private function globals provide injection without altering shared replay or other threads.
    return FunctionType(fn.__code__,{**fn.__globals__,**overrides},fn.__name__,fn.__defaults__,fn.__closure__)


def marginal_targets(panel,t,sig,book,allocation,brake):
    names=[s for s in ex.ranked(sig,"B") if sig.ranks[s]<=6]
    def marginal(mu,cov,old,cap,cost):
        # Cost-free pilot solution estimates trading size at the decision close.
        # A sub-lot change uses the smallest legal reference ticket, never future fills.
        w=optimal(mu,cov,old,cap,cost=0.)
        rates=[]
        for s,delta in zip(names,abs(w-old),strict=True):
            lot=cents(panel.p.close[t,panel.p.ids[s]])*100
            gross=max(2 if s.startswith("68") else 1,int(book.nav*delta)//lot)*lot
            rates.append(incremental(gross) if delta else 0.)
        return optimal(mu,cov,old,cap,cost=np.array(rates))
    return bind(ex.targets,optimal=marginal)(panel,t,sig,book,allocation,brake)


class PositiveEntries(ex.Planner):
    def decide(self,panel,t,sig,*args,**kwargs):
        orders=super().decide(panel,t,sig,*args,**kwargs)
        # E0 and the experiment-3 warm-up otherwise bypass the positive utility guard.
        return [o for o in orders if o.qty<0 or sig.utility.get(o.symbol,0)>0]


def replay(a,stream,rule,capital,lo,hi,*,arm="B_base",**kwargs):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=="B2":
        run=bind(ex.replay,targets=marginal_targets)
    elif arm=="B3":
        run=bind(ex.replay,Planner=PositiveEntries)
        kwargs.update(allocation="fixed",initial=True)
    else:
        run=ex.replay
    return run(a,stream,rule,capital,lo,hi,**kwargs)


if __name__=="__main__":
    build_predictions()
