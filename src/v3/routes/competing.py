"""C: discrete cause-specific hazards. Only past entries with resolved exits enter fits."""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from .models import signal
from .panel import eligible, rolling

N=20
BANDS=(1,5,10,20)


@dataclass
class Paths:
    cause: np.ndarray       # 0 no barrier, 1 up, 2 down, -1 unobservable
    age: np.ndarray
    exit_day: np.ndarray
    maturity: np.ndarray
    gap: np.ndarray
    locked: np.ndarray


def paths(a,horizon=N):
    """Use the ATR known when deciding, and the next raw open as actual entry.
    T+1 closes can trigger an exit, earliest fill T+2. No high/low path guesses.
    """
    p=a.p
    n,m=p.close.shape
    cause=np.full((n,m),-1,np.int8)
    age=np.zeros((n,m),np.int16)
    exits=np.full((n,m),n,np.int32)
    maturity=np.full(n,n,np.int32)
    gap=np.zeros((n,m),np.float32)
    locked=np.zeros((n,m),np.int16)
    close=p.close*p.factor
    opening=p.op*p.factor
    terminal=np.zeros((n,m),bool)
    for t,events in p.actions.items():
        for s,e in events.items():
            if e.delist:
                terminal[t,p.ids[s]]=True
    first=np.full((n,m),n,np.int32)
    for i in reversed(range(n)):
        first[i]=np.where(a.sell[i]|terminal[i],i,first[i+1] if i+1<n else n)
    for t in range(n-horizon-1):
        use=a.mask[t]&a.buy[t+1]&np.isfinite(a.atr[t])&(a.atr[t]>0)
        ids=np.flatnonzero(use&np.isfinite(opening[t+1]))
        if not len(ids):
            continue
        entry=opening[t+1,ids]
        atr=a.atr[t,ids]*p.factor[t,ids]
        ix=np.arange(t+1,t+horizon+1)[:,None]
        c=close[ix,ids]
        delisted=terminal[ix,ids]
        active=np.isfinite(c)&~p.halt[ix,ids]
        up=active&(c>=entry+3*atr)
        down=(active&(c<=entry-2*atr))|delisted
        hits=up|down
        # Unknown intrapath gaps are not counted as sideways observations.
        last=np.where(hits.any(axis=0),hits.argmax(axis=0),horizon-1)
        observed=np.all(active|delisted|(np.arange(horizon)[:,None]>last),axis=0)
        k=np.flatnonzero(observed)
        if not len(k):
            continue
        j=ids[k]
        reached=t+1+last[k]
        actual=np.where(terminal[reached,j],reached,first[reached+1,j])
        if actual.max()>=n:
            continue
        kind=np.where(down[last[k],k],2,np.where(up[last[k],k],1,0))
        cause[t,j]=np.where(terminal[actual,j],2,kind)
        age[t,j]=last[k]+1
        exits[t,j]=actual
        locked[t,j]=np.maximum(0,actual-reached-1)
        gap[t,j]=np.where(terminal[actual,j],-1,p.op[actual,j]/p.ref[actual,j]-1)
        # Common cohort gate also covers the nominal horizon and payment dates.
        maturity[t]=max(int(a.mat[t]),int(actual.max()))
    return Paths(cause,age,exits,maturity,gap,locked)


def design(a):
    p=a.p
    rv=rolling(a.ret,5,"std",4)/np.maximum(.001,a.vol)
    gap=np.clip((p.op/p.ref-1)*30,-3,3)
    return np.nan_to_num(np.stack([a.x[:,:,0],a.x[:,:,2],a.x[:,:,5],a.x[:,:,6],
                          a.x[:,:,10]-a.x[:,:,8],np.clip(rv-1,-2,2),gap],axis=2),
                          nan=0.,posinf=0.,neginf=0.)


def age_features(x,b):
    return np.column_stack((x,np.full(len(x),float(b>0)),np.full(len(x),float(b>1)),
                            np.full(len(x),float(b>2))))


def cumulative(model,x):
    prob=np.zeros((len(x),3))
    survival=np.ones(len(x))
    first=1
    for b,end in enumerate(BANDS):
        daily=model.predict_proba(age_features(x,b))
        remain=daily[:,0]**(end-first+1)
        scale=survival*(1-remain)/np.maximum(daily[:,1:].sum(axis=1),1e-12)
        prob[:,:2]+=scale[:,None]*daily[:,1:]
        survival*=remain
        first=end+1
    prob[:,2]=survival
    return prob/prob.sum(axis=1,keepdims=True)


def observations(labels,days):
    # Bounded, deterministic cross-sectional sample per date for long runs.
    chunks=[]
    for t in days:
        ids=np.flatnonzero(labels.cause[t]>=0)
        if len(ids):
            ids=ids[np.linspace(0,len(ids)-1,min(len(ids),160),dtype=int)]
            chunks.append(np.column_stack((np.full(len(ids),t),ids)))
    if not chunks:
        return np.array([],int),np.array([],int)
    return np.concatenate(chunks).T


def fit(x,labels,days):
    if len(days)<40:
        return None
    validation=days[-10:]
    train=days[eligible(days,labels.maturity[days],validation[0])][-252:]
    if len(train)<15:
        return None
    t,j=observations(labels,train)
    k,l=observations(labels,validation)
    y=labels.cause[t,j]
    age=labels.age[t,j]
    if not len(k) or len(y)<100 or min(np.bincount(y,minlength=3))<5:
        return None
    # Compress identical person-days within an age band into weighted rows.
    blocks,targets,weights=[],[],[]
    first=1
    daily=1/np.bincount(t)[t]
    for b,end in enumerate(BANDS):
        hit=(age>=first)&(age<=end)&(y!=0)
        idle=np.maximum(0,np.minimum(age,end)-first+1)-hit.astype(int)
        for mask,count,label in ((hit,np.ones(len(t)),y),(idle>0,idle,np.zeros(len(t),int))):
            blocks.append(age_features(x[t[mask],j[mask]],b))
            targets.append(label[mask])
            weights.append(count[mask]*daily[mask])
        first=end+1
    w=np.concatenate(weights)
    model=LogisticRegression(C=.15,max_iter=160,tol=1e-6)
    model.fit(np.vstack(blocks),np.concatenate(targets),sample_weight=w/w.mean())
    prior=(np.bincount(y,minlength=3)[[1,2,0]]+1)/(len(y)+3)
    raw=cumulative(model,x[k,l])
    truth=np.eye(3)[(labels.cause[k,l]-1)%3]
    # Shrink towards the base rate on strictly later, mature calibration dates.
    grid=(.25,.5,.75,1.)
    blend=min(grid,key=lambda z:np.mean((z*raw+(1-z)*prior-truth)**2))
    loss=np.maximum(0,-labels.gap[t,j])
    friction=float(np.mean(.0005*labels.locked[t,j]+np.minimum(loss,.2)*(labels.locked[t,j]>0)))
    return model,prior,blend,friction


def generate_c(a,sink=None):
    p=a.p
    x=design(a)
    labels=paths(a)
    streams={}
    model=month=None
    scores=[]
    trace=[]
    for t,d in enumerate(p.days):
        ids=np.flatnonzero(a.mask[t]&np.isfinite(a.atr[t])&(a.atr[t]>0))
        if not len(ids):
            continue
        if month!=d[:7]:
            month=d[:7]
            days=np.flatnonzero(eligible(np.arange(len(p.days)),labels.maturity,t))
            model=fit(x,labels,days)
            if model:
                trace.append(dict(day=d,maturity=int(labels.maturity[days].max()),blend=model[2]))
        if model is None:
            # Explicit conservative rule prior, never labelled as fitted probabilities.
            tilt=.08*np.tanh(.6*x[t,ids,0]+.4*x[t,ids,3]-.25*x[t,ids,5])
            probs=np.column_stack((.27+tilt,.40-tilt,np.full(len(ids),.33)))
            drag=.001
        else:
            clf,prior,w,drag=model
            probs=w*cumulative(clf,x[t,ids])+(1-w)*prior
        price=p.close[t,ids].astype(float)
        atr=a.atr[t,ids].astype(float)
        expected=(3*probs[:,0]-2*probs[:,1])*atr/price-drag-.00312
        edge=np.full(len(p.symbols),-np.inf)
        edge[ids]=expected
        if sink is not None:
            sink("C",t,edge)
        s=signal(p,ids,edge,None,(.70,0,.30),trained=model is not None)
        s.route="C"
        s.state="fitted" if model else "prior"
        for k,j in enumerate(ids):
            symbol=p.symbols[j]
            if symbol in s.ranks:
                up,down,timeout=probs[k]
                s.details[symbol]=dict(up=float(up),down=float(down),timeout=float(timeout),
                    expected=float(expected[k]),stop=max(.01,round(price[k]-2*atr[k],2)),
                    take=round(price[k]+3*atr[k],2),atr=float(atr[k]),horizon=N,
                    risk=float(2*atr[k]/price[k]),lock_drag=drag)
        streams[t]=s
        # Ex post diagnostics are never fed into scores.
        ok=labels.cause[t,ids]>=0
        if model and ok.any() and labels.maturity[t]<len(p.days):
            truth=np.eye(3)[(labels.cause[t,ids[ok]]-1)%3]
            scores.append(float(((probs[ok]-truth)**2).sum(axis=1).mean()))
    return streams,dict(fits=trace,fitted_days=sum(s.long for s in streams.values()),
        prior_days=sum(not s.long for s in streams.values()),brier=float(np.mean(scores)) if scores else None,
        brier_days=len(scores),horizon=N,barriers_atr=[3,-2])
