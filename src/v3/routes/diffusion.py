"""D: point-in-time industry diffusion with a fail-closed missing-data policy."""
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

from .models import Signal,signal
from .panel import bounds,shift

UNKNOWN={"","unknown","未知","未披露","其他","none","nan","未分类"}


def groups(p,t,ids):
    out=defaultdict(list)
    for j in ids:
        group=p.sector.get((t,p.symbols[j]))
        if group and str(group).strip().lower() not in UNKNOWN:
            out[group].append(j)
    return {g:np.array(js,int) for g,js in out.items()}


def residuals(a):
    # Lagged amount / turnover is a liquidity-based float-size proxy only.
    cap=shift(a.p.amount/np.maximum(a.p.turn,.001),1)
    out=np.full_like(a.ret,np.nan)
    for t,r in enumerate(a.ret):
        ok=np.isfinite(r)&np.isfinite(cap[t])&(cap[t]>0)
        if ok.sum()<5:
            continue
        z=np.log(cap[t,ok]).astype(float)
        z-=z.mean()
        y=r[ok]-r[ok].mean()
        out[t,ok]=y-z*(z@y)/max(z@z,1e-6)
    return out


def neighbors(res,t,ids):
    """Positive correlations only, never include today's return in graph fitting."""
    values=res[t-60:t,ids].astype(float)
    good=np.isfinite(values)
    x=np.nan_to_num(values)
    x-=good*x.sum(axis=0)/np.maximum(1,good.sum(axis=0))
    x/=np.maximum(1e-8,np.linalg.norm(x,axis=0))
    corr=x.T@x
    corr[(good.astype(int).T@good)<40]=0
    np.fill_diagonal(corr,0)
    found={}
    for k,row in enumerate(corr):
        order=np.argsort(-row,kind="stable")[:5]
        top=order[row[order]>0]
        if len(top):
            found[int(ids[k])]=(ids[top],row[top]/row[top].sum())
    return found


def basis(x):
    return np.column_stack([x]+[np.maximum(0,x-k) for k in (.25,.5,.75)])


def fit(history,days):
    x,y=[],[]
    for d in days[-252:]:
        if d in history:
            xx,yy=history[d]
            x.append(xx)
            y.append(yy)
    if len(x)<30:
        return None
    x,y=np.concatenate(x),np.concatenate(y)
    if len(x)<120:
        return None
    z=basis(x)
    offset=z.mean(axis=0)
    slope=nnls(np.vstack((z-offset,3*np.eye(z.shape[1]))),np.r_[y-y.mean(),np.zeros(z.shape[1])])[0]
    return slope,offset,y.mean()


def generate_d(a,sink=None):
    p=a.p
    streams,history={},{}
    res=residuals(a) if p.sector else None
    hi=bounds(p)[1] if p.sector else None
    month=model=None
    prior={}
    graph={}
    coverage=[]
    for t,d in enumerate(p.days):
        ids=np.flatnonzero(a.mask[t])
        if len(ids)<3:
            continue
        sectors=groups(p,t,ids)
        rate=sum(map(len,sectors.values()))/len(ids)
        coverage.append(rate)
        cash=Signal({},{},{},(0.,0.,1.),0.,False,False,route="D",state="missing_industry")
        streams[t]=cash
        if rate<.95:
            prior.clear()
            continue
        if month!=d[:7]:
            graph={g:neighbors(res,t,j) for g,j in sectors.items() if len(j)>=10}
            month=d[:7]
            model=fit(history,a.matured(t))
        cash.state="no_event"
        cash.long=model is not None
        factors={}
        groups_today={}
        for g,js in sectors.items():
            if len(js)<10 or g not in graph:
                continue
            members=set(js)
            r=np.nan_to_num(a.ret[t,js])
            up=(r>0).astype(float)
            sealed=(p.close[t,js]>=hi[t,js]-.0001).astype(float)
            strength=np.nan_to_num(a.x[t,js,8])
            leader=np.nan_to_num(res[t,js])*np.clip(p.amount[t,js]/p.adv[t,js],.25,4)
            for k,j in enumerate(js):
                if j not in graph[g]:
                    continue
                links,w=graph[g][j]
                keep=np.array([i in members for i in links])
                if not keep.any():
                    continue
                links=links[keep]
                w=w[keep]/w[keep].sum()
                shock=float(w@np.nan_to_num(res[t,links]))
                others=js!=j
                breadth=float((up.sum()-up[k])/(len(js)-1))
                crowded=float((sealed.sum()-sealed[k])/(len(js)-1))
                lead=float(np.max(leader[others]))
                peer=float((strength.sum()-strength[k])/(len(js)-1))
                relative=float(strength[k]-peer)
                q=float(np.clip(.30*breadth+.15*(peer+1.73)/3.46+
                         .20*np.clip(shock*30,0,1)+.25*np.clip(lead*10,0,1)+
                         .10*np.clip(-relative,0,1),0,1))
                old,fall=prior.get((g,j),(breadth,0))
                fall=fall+1 if old>breadth else 0
                prior[g,j]=(breadth,fall)
                factors[j]=dict(industry=str(g),breadth=breadth,peer_momentum=peer,
                    leader=lead,neighbor_shock=shock,relative=relative,crowding=crowded,
                    diffusion=q,decay=fall>=2 or shock<0,neighbors=[p.symbols[u] for u in links])
                groups_today[j]=js
        if not factors:
            continue
        keys=list(factors)
        xx=np.array([factors[j]["diffusion"] for j in keys])
        edge=np.full(len(p.symbols),-np.inf)
        if model is None:
            estimate=.045*(xx-.40)
        else:
            slope,offset,intercept=model
            estimate=(basis(xx)-offset)@slope+intercept
        active=[]
        for j,mu in zip(keys,estimate):
            v=factors[j]
            edge[j]=float(mu-.03*v["crowding"]-.00312)
            if (not v["decay"] and v["leader"]>.015 and v["breadth"]>=.45 and
                    v["relative"]<.75 and v["crowding"]<.20 and edge[j]>0):
                active.append(j)
        if sink is not None:
            sink("D",t,edge,selected=active)
        if active:
            sig=signal(p,np.array(active),edge,None,(.7,0,.3),trained=model is not None)
            sig.route="D"
            sig.state="fitted" if model else "rule"
            sig.details={p.symbols[j]:factors[j] for j in active if p.symbols[j] in sig.ranks}
            streams[t]=sig
        # Retain labels separately. Only a.matured() dates can enter the next refit.
        if a.mat[t]<len(p.days):
            data=[]
            for j in keys:
                js=groups_today[j]
                peers=js[(js!=j)&a.valid[t,js]]
                if not a.valid[t,j] or len(peers)<4:
                    continue
                y=a.raw[t,j,0]-np.median(a.raw[t,peers,0])
                closes=p.close[t+1:t+6,j]*p.factor[t+1:t+6,j]
                if not np.isfinite(closes).all():
                    continue
                draw=np.min(closes/np.maximum.accumulate(closes)-1)
                data.append((factors[j]["diffusion"],np.clip(y+.25*draw,-.25,.25)))
            if data:
                history[t]=np.array(data).T
    return streams,dict(coverage=float(np.mean(coverage)) if coverage else 0.,
                        missing_days=sum(v.state=="missing_industry" for v in streams.values()),
                        event_days=sum(bool(v.ranks) for v in streams.values()),
                        fitted_days=sum(v.long for v in streams.values()),industry_neutral=False,
                        size_control="lagged_amount_over_turn_proxy")
