"""Expanding walk-forward fits. Every calibration uses the same maturity filter."""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor


def covariance(history):
    x=np.nan_to_num(history,nan=0.).astype(float)
    cov=np.atleast_2d(np.cov(x,rowvar=False))
    return .5*cov+.5*np.diag(np.diag(cov))


def optimal(mu,cov,old,cap=.20,lam=3.,cost=.0031):
    """Proximal gradient for the L1 turnover cost with a cash option."""
    w=np.clip(old,0,cap)
    if not len(w):
        return w
    step=min(20.,1/max(1e-8,2*lam*np.linalg.norm(cov,ord=2)))
    for _ in range(100):
        z=w+step*(mu-2*lam*cov@w)
        def prox(level):
            d=z-old-level
            return np.clip(old+np.sign(d)*np.maximum(abs(d)-step*cost,0),0,cap)
        y=prox(0)
        if y.sum()>1:
            lo,hi=0.,max(z)+1
            for _ in range(30):
                mid=(lo+hi)/2
                if prox(mid).sum()>1:
                    lo=mid
                else:
                    hi=mid
            y=prox(hi)
        if np.max(abs(y-w))<1e-7:
            return y
        w=y
    return w


class Robust:
    """Shrink factor quintile payoffs across months using a median and MAD."""
    def __init__(self):
        self.table=None
        self.cache={}

    def fit(self,a,days):
        monthly={}
        for i in days:
            if i not in self.cache:
                j=a.valid[i]
                x=a.x[i,j,:6]
                y=a.raw[i,j,1]
                net=np.clip(y,-.3,.3)
                q=np.clip(((x/3.46+.5)*5).astype(int),0,4)
                self.cache[i]=np.array([np.bincount(v,net,minlength=5)/
                     np.maximum(1,np.bincount(v,minlength=5)) for v in q.T])
            monthly.setdefault(a.p.days[i][:7],[]).append(self.cache[i])
        if len(monthly)<2:
            return
        month=np.stack([np.mean(v,axis=0) for v in monthly.values()])
        med=np.median(month,axis=0)
        err=1.4826*np.median(abs(month-med),axis=0)/np.sqrt(len(month))
        self.table=med*abs(med)/(abs(med)+err+1e-5)

    def predict(self,x):
        if self.table is None:
            return .006+.003*x[:,:6].mean(axis=1)
        q=np.clip(((x[:,:6]/3.46+.5)*5).astype(int),0,4)
        return self.table[np.arange(6),q].mean(axis=1)


def training(a,days):
    r,j=np.nonzero(a.valid[days])
    i=days[r]
    weights=1/np.bincount(r)[r]
    return i,j,weights/weights.mean()


class Long:
    def fit(self,a,days):
        i,j,w=training(a,days[-2016:])
        x=a.x[i,j]
        self.models=[]
        for k in (0,1):
            y=a.y[i,j,k]
            ridge=Ridge(alpha=2500,solver="cholesky").fit(x,y,sample_weight=w)
            tree=LGBMRegressor(objective="huber",alpha=.8,max_depth=3,num_leaves=7,
                   learning_rate=.05,n_estimators=32,min_child_samples=80,colsample_bytree=.75,
                   reg_lambda=40,random_state=17,verbosity=-1,n_jobs=2,deterministic=True,force_col_wise=True)
            tree.fit(x,y,sample_weight=w)
            self.models.append((ridge,tree.booster_))

    def predict(self,x):
        return np.stack([.75*m.predict(x)+.25*b.predict(x,num_threads=1) for m,b in self.models],axis=1)


def correction(a,days,oof):
    recent=np.array([i for i in days if i in oof][-80:],int)
    if len(recent)<40:
        return None
    i,j,w=training(a,recent)
    e=np.concatenate([a.y[t,a.valid[t]]-oof[t][a.valid[t]] for t in recent])
    w*=1+np.searchsorted(recent,i)/(len(recent)-1)
    model=Ridge(alpha=1500,solver="cholesky").fit(a.x[i,j,:6],e,sample_weight=w)
    return model,len(recent)/(len(recent)+40)


def ic(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
        return 0.
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])


class Gate:
    keys=np.array([[1,1,-1,1],[0,0,-.5,-1],[-1,-1,1,0]],float)
    keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    def __init__(self,mode="learn"):
        self.mode=mode
        self.theta=np.ones(8)
        self.weights=np.array([0.,0.,1.])
        self.g=0.
        self.samples=[]

    def train(self):
        if self.mode!="learn" or len(self.samples)<750:
            return
        q,relative,base,move,pay=map(np.asarray,zip(*self.samples))
        def objective(theta):
            g=.35*softmax(np.log([.7,.3])+np.stack([np.zeros(len(q)),
                  (q*relative*theta[:4]).sum(axis=1)/2],axis=1),axis=1)[:,1]
            error=base-g*move
            huber=np.where(abs(error)<=1,.5*error**2,abs(error)-.5).mean()
            w=softmax(np.log([.35,.35,.30])+(q*theta[4:])@self.keys.T/2,axis=1)
            r=(pay*w).sum(axis=1)
            kl=(w*np.log(w/[.35,.35,.30])).sum(axis=1).mean()
            turnover=np.diff(w,axis=0)
            return (huber-r.mean()+2*np.minimum(r,0)@np.minimum(r,0)/len(r)
                    +.005*np.sum((theta-1)**2)+.01*kl+.01*np.mean(turnover**2))
        sol=minimize(objective,np.ones(8),bounds=[(0,2)]*8,method="L-BFGS-B")
        self.theta=sol.x if sol.success and np.isfinite(sol.fun) else np.ones(8)

    def step(self,q,key,short):
        if not np.isfinite(q).all():
            self.g=0.
            return self.g,self.weights.copy()
        if self.mode=="off":
            self.g=0.
            self.weights=np.array([.35,.35,.30])
            return self.g,self.weights.copy()
        prob=softmax(np.log([.7,.3])+[0,(q*self.theta[:4])@key/2])
        self.g=.8*self.g+.2*.35*prob[1] if short else 0.
        target=softmax(np.log([.35,.35,.3])+self.keys@(self.theta[4:]*q)/2)
        w=.8*self.weights+.2*target
        if w[2]<self.weights[2]-.1:
            w[:2]*=(1.1-self.weights[2])/w[:2].sum()
            w[2]=1-w[:2].sum()
        self.weights=w
        return self.g,w.copy()


@dataclass
class Signal:
    ranks: dict
    utility: dict
    buckets: dict
    mix: tuple
    g: float
    long: bool
    short: bool
    route: str = "B"
    state: str = "baseline"
    details: dict = field(default_factory=dict)


def signal(p,ids,score,defense,mix,g=0.,trained=False,short=False):
    # Keep enough reserves for exits and rejected orders, without archiving the entire panel.
    ranks,utility,buckets={},{},{}
    legs=[("B",score)] if defense is None else [("attack",score),("defense",defense)]
    for name,v in legs:
        order=ids[np.argsort(-v[ids],kind="stable")[:64]]
        if name=="defense" and hasattr(p,"cashflow_reject"):
            order=order[np.isfinite(v[order])]
        for rank,j in enumerate(order,1):
            s=p.symbols[j]
            if rank<ranks.get(s,999):
                ranks[s]=rank
                utility[s]=float(v[j])
                buckets[s]=name
    return Signal(ranks,utility,buckets,tuple(map(float,mix)),float(g),trained,short)


def _generate_base(a,pilot=False,mode="learn",sink=None):
    p=a.p
    streams={"A":{},"B":{}}
    b=Robust()
    gate=Gate(mode)
    long=short=None
    seen=set()
    oof,corrections,keys={},{},{}
    stats,trace=[],[]
    rank_ic={"A":{},"B":{}}
    prev_month=quarter=week=year=None
    for t,d in enumerate(p.days):
        ids=np.flatnonzero(a.mask[t])
        if len(ids)<3:
            continue
        dates=a.matured(t)
        mon=d[:7]
        qtr=(d[:4],(int(d[5:7])-1)//3)
        wk=__import__("datetime").date.fromisoformat(d).isocalendar()[:2]
        if mon!=prev_month or b.table is None:
            b.fit(a,dates)
            prev_month=mon
        if len(dates)>=(20 if pilot else 756) and (long is None or quarter!=qtr):
            long=Long()
            long.fit(a,dates)
            quarter=qtr
            trace.append(dict(day=d,train_days=len(dates[-2016:]),max_maturity=int(a.mat[dates].max())))
        if long and week!=wk:
            short=correction(a,dates,oof)
            week=wk
        # Do not consume an OOF outcome until the entire cohort has matured.
        for i in dates:
            if i in seen or i not in oof:
                continue
            seen.add(i)
            valid=a.valid[i]
            y=a.y[i,valid].mean(axis=1)
            l=oof[i][valid].mean(axis=1)
            s=corrections[i][valid].mean(axis=1)
            gain=ic(l+s,y)-ic(l,y)
            q=np.nan_to_num(a.query[i])
            stats.append(q*gain)
            top=np.argsort(-l)[:3]
            low=np.argsort(-(l+a.x[i,valid,1]*.4))[:3]
            pay=a.raw[i,valid]
            gate.samples.append((q,keys[i],float((y-l)[top].mean()),float(s[top].mean()),
                                 [pay[top,0].mean(),pay[low,1].mean(),0.]))
        if year!=d[:4]:
            gate.train()
            year=d[:4]
        key=np.mean(stats[-80:],axis=0)*.5 if stats else np.zeros(4)
        key/=max(1,np.linalg.norm(key))
        x=a.x[t]
        bscore=b.predict(x)
        streams["B"][t]=signal(p,ids,bscore,None,(1.,0.,0.),trained=b.table is not None)
        streams["B"][t].state="fitted" if b.table is not None else "rule"
        if long:
            base=long.predict(x)
            fix=np.zeros_like(base)
            if short:
                limit=.5*base[ids].std(axis=0)
                fix=np.clip(short[0].predict(x[:,:6])*short[1],-limit,limit)
            oof[t],corrections[t],keys[t]=base,fix,key
        else:
            base=np.stack([x[:,8],x[:,0]],axis=1)*.1
            fix=np.zeros_like(base)
        g,mix=gate.step(a.query[t],key,bool(short))
        fused=base+g*fix
        scales=np.median(a.scale[dates[-80:]],axis=0) if len(dates) else np.array([.04,.05])
        attack=fused[:,0]*scales[0]+.004*x[:,8]+.002*x[:,10]
        defense=fused[:,1]*scales[1]+.005*x[:,1]+.004*x[:,6]
        if hasattr(p,"cashflow_reject"):
            defense=np.where(p.cashflow_reject[t],-np.inf,defense)
        if sink is not None:
            sink("A",t,attack,defense)
            sink("B",t,bscore)
        streams["A"][t]=signal(p,ids,attack,defense,mix,g,bool(long),bool(short))
        streams["A"][t].route="A"
        streams["A"][t].state="fitted" if long else "rule"
        # Reporting only. These diagnostics never enter the fit or the gate.
        if a.mat[t]<len(p.days):
            v=a.valid[t]
            rank_ic["B"][d]=ic(bscore[v],a.raw[t,v,1])
            rank_ic["A"][d]=ic(fused[v].mean(axis=1),a.y[t,v].mean(axis=1))
    return streams,dict(fits=trace,theta=gate.theta.tolist(),mode=mode,settled_oof=len(seen),
                        rank_ic=rank_ic,
                        short_days=sum(x.short for x in streams["A"].values()))


def generate(a,pilot=False,mode="learn",routes=("A","B"),sink=None):
    streams,meta={},{}
    if set(routes)&{"A","B"}:
        base,meta=_generate_base(a,pilot,mode,sink)
        streams.update({key:series for key,series in base.items() if key in routes})
    if "C" in routes:
        from .competing import generate_c
        streams["C"],meta["C"]=generate_c(a,sink)
    if "D" in routes:
        from .diffusion import generate_d
        streams["D"],meta["D"]=generate_d(a,sink)
    return streams,meta


def truncation_check(a,streams,pilot,mode,sink=None):
    from .panel import Panel
    rng=np.random.default_rng(513)
    n=len(a.p.days)
    if n<100:
        raise ValueError("insufficient history")
    end=int(rng.integers(max(95,int(n*.78)),n-1))
    smaller=Panel(a.p.truncate(end))
    other,_=generate(smaller,pilot,mode,tuple(streams),sink)
    if sink is not None:
        sink.verify(end)
    for route in streams:
        if {t:x for t,x in streams[route].items() if t<end}!=other[route]:
            raise AssertionError(f"future leakage before {end} in {route}")
    return dict(cut=a.p.days[end-1],signals=len(next(iter(other.values()))),
                by_route={k:len(v) for k,v in other.items()},passed=True)
