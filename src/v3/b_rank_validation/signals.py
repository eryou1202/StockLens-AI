"""Phase one only. Reconstruct frozen scores and audit cross-sectional outcomes."""
import sys
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import rankdata

from .protocol import CACHE,folder,read,save,digest
from .audit import prefix_replay,previous_controls
from ..b_cost_ablation.snapshot import restore
from ..routes.models import Robust, signal
from ..routes.panel import bounds, rolling
from ..exam.certify import board

H=(5,10,20,40)


def quintile(x):
    return np.argsort(np.argsort(x,kind="stable"),kind="stable")*5//len(x)


def demean(x,g):
    return x-(np.bincount(g,weights=x)/np.maximum(1,np.bincount(g)))[g]


def corr(x,y):
    u=x-x.mean()
    v=y-y.mean()
    scale=np.linalg.norm(u)*np.linalg.norm(v)
    return float(u@v/scale) if scale>0 else None


def ic(x,y):
    u,v=rankdata(x),rankdata(y)
    return float(np.corrcoef(u,v)[0,1]) if np.ptp(u) and np.ptp(v) else None


def residual(x,y,g,vol,price):
    u,v=(demean(rankdata(z),g) for z in (x,y))
    controls=np.stack([demean((q==i).astype(float),g) for q in (vol,price) for i in range(1,5)],axis=1)
    values=np.stack([u,v],axis=1)
    resid=values-controls@np.linalg.lstsq(controls,values,rcond=None)[0]
    return corr(u,v),corr(*resid.T)


def frozen(a):
    archive=read(CACHE/"net.json")
    model=Robust()
    scores=np.full(a.mask.shape,np.nan)
    count=0
    month=None
    for t,d in enumerate(a.p.days):
        ids=np.flatnonzero(a.mask[t])
        if len(ids)<3:
            continue
        if d[:7]!=month or model.table is None:
            dates=a.matured(t)
            if np.any(dates>=t-21) or np.any(a.mat[dates]+5>=t):
                raise ValueError("标签隔离异常")
            model.fit(a,dates)
            month=d[:7]
        z=model.predict(a.x[t])
        saved=archive[str(t)]
        actual=signal(a.p,ids,z,None,(1.,0.,0.))
        if (actual.utility!=saved["utility"] or actual.ranks!=saved["ranks"]
                or (model.table is not None)!=saved["long"]):
            raise ValueError("冻结预测不符 "+d)
        if model.table is not None:
            scores[t,ids]=z[ids]
        count+=1
    if count!=len(archive):
        raise ValueError("冻结预测日缺失")
    return scores,count


def labels(a):
    p=a.p
    n,m=a.mask.shape
    terminal=np.zeros_like(a.mask)
    shares=np.ones((n,m),dtype="f4")
    dividends=np.zeros_like(shares)
    for t,events in p.actions.items():
        for s,e in events.items():
            j=p.ids[s]
            terminal[t,j]=e.delist
            shares[t,j]=1+e.bonus
            dividends[t,j]=e.dividend
    np.cumprod(shares,axis=0,out=shares)
    dividends[1:]*=shares[:-1]
    np.cumsum(dividends,axis=0,out=dividends)
    exits=np.minimum.accumulate(np.where(a.sell|terminal,np.arange(n,dtype="i4")[:,None],n)[::-1],axis=0)[::-1]
    days=np.asarray(p.days)
    transfer=np.where(days<"2022-04-29",.00002,.00001)
    stamp=np.where(days<"2023-08-28",.001,.0005)
    def outcome(t,j,h,end):
        entry=t+1
        if entry+h>end:
            return None
        at=exits[entry+h,j]
        if np.any(at>end):
            return None
        buy=p.op[entry,j]*1.001*(1+.0003+transfer[entry])
        sell=np.where(terminal[at,j],0,p.op[at,j]*shares[at,j]*.999*(1-.0003-transfer[at]-stamp[at]))
        return ((sell+dividends[at,j]-dividends[entry,j])/shares[entry,j]/buy-1).astype("f4")
    return outcome


def top(score,y,k):
    selected=np.argsort(-score,kind="stable")[:k]
    returns=y[selected]
    available=returns[np.isfinite(returns)]
    median=float(np.nanmedian(y))
    return dict(intended=len(returns),observed=len(available),
        spread=float(available.mean())-median if len(available) else None,
        cash_spread=float(np.nan_to_num(returns).mean())-median)


def within(x,y,g):
    order=np.lexsort((-x,g))
    idx=np.r_[0,np.flatnonzero(np.diff(g[order]))+1,len(order)]
    spreads=[]
    for k in np.flatnonzero(np.diff(idx)>=10):
        z=y[order[idx[k]:idx[k+1]]]
        spreads.append(float(z[:len(z)//10].mean()-np.median(z)))
    return float(np.mean(spreads)) if spreads else None


def summarize(rows):
    def stats(vals):
        vals=[x for x in vals if x is not None]
        if not vals:
            return None
        return dict(mean=float(np.mean(vals)),positive=float(np.mean(np.array(vals)>0)),days=len(vals))
    def picks(subset):
        return dict(attempts=sum(x["intended"] for x in subset),observed=sum(x["observed"] for x in subset),
                    spread=stats(x["spread"] for x in subset),cash_spread=stats(x["cash_spread"] for x in subset))
    result={k:stats(r[k] for r in rows) for k in ("raw","neutral","extended","within10","non_q1","same_known","cash_ic")}
    result.update(top6=picks([r["top6"] for r in rows]),top10=picks([r["top10"] for r in rows]),
        q1_slots=sum(r["q1_slots"] for r in rows),entry_disagreement=sum(r["entry_disagreement"] for r in rows),
        avg_names=float(np.mean([r["n"] for r in rows])),known_fraction=sum(r["known"] for r in rows)/sum(r["n"] for r in rows))
    result["liquidity"]={q:dict(ic=stats(r[q]["ic"] for r in rows),top6=picks([r[q]["top6"] for r in rows]))
                         for q in ["Q1","Q2","Q3","Q4","Q5"]}
    result["decay"]={str(h):dict(ic=stats(r["decay"][h][0] for r in rows if r["decay"]),
        spread=stats(r["decay"][h][1] for r in rows if r["decay"])) for h in H}
    return result


def analyze(path):
    a=restore()
    p=a.p
    if not (path/"prefix.json").exists():
        save(path/"prefix.json",prefix_replay(a))
    if not (path/"previous_controls.json").exists():
        save(path/"previous_controls.json",previous_controls(a))
    scores,count=frozen(a)
    print("冻结分数一致",count,flush=True)
    outcome=labels(a)
    vol=rolling(a.ret,20,"std",14)
    upper=bounds(p)[1]
    prior={r["signal"]:r for r in read(CACHE/"net_ic.json")}
    segments=read(path/"registration.json")["common"]
    common={t:p.days.index(hi) for lo,hi in segments for t in range(p.days.index(lo),p.days.index(hi)+1)}
    board_ids=np.array([{"SH_main":0,"SZ_main":1,"STAR":2,"ChiNext":3}[board(s)] for s in p.symbols])
    rows=[]
    for t,d in enumerate(p.days):
        if d not in prior:
            continue
        ids=np.flatnonzero(a.mask[t])
        z=scores[t,ids]
        q=quintile(p.adv[t,ids])
        ok=a.valid[t,ids]
        j=ids[ok]
        y=a.raw[t,j,1]
        net=outcome(t,j,20,len(p.days)-1)
        if not np.array_equal(net,y):
            raise ValueError("20日标签不符 "+d)
        u=t+1
        buy=((p.op[u,ids]>0)&~p.halt[u,ids]&(p.ref[u,ids]>0)&(p.st[u,ids]==0)&~p.exit_only[u,ids]
             &(p.op[u,ids]<upper[u,ids]-.0001)&(p.op[u,ids]*1.001<=np.minimum(p.ref[u,ids]*1.04,upper[u,ids])))
        if not np.array_equal(buy,ok):
            raise ValueError("可买口径不符 "+d)
        yall=np.full(len(ids),np.nan)
        yall[ok]=y
        sector=np.array([p.sector.get((t,p.symbols[k])) or "" for k in j])
        known=sector!=""
        x=z[ok]
        _,code=np.unique(sector[known],return_inverse=True)
        groups=(code*4+board_ids[j][known])*5+q[ok][known]
        locked=top(z,yall,6)
        score_ic=ic(x,y)
        if abs(score_ic-prior[d]["ic"])>1e-10 or locked["observed"]!=prior[d]["observable_picks"]:
            raise ValueError("旧IC偏离 "+d)
        neutral,extended=residual(x[known],y[known],groups,
            quintile(np.nan_to_num(vol[t,j][known])),quintile(p.close[t,j][known]))
        end=common.get(u)
        in_common=end is not None and a.mat[t]<=end
        pick=np.argsort(-z,kind="stable")[:6]
        # Independently compare the original float-price target mask with the cent-based ledger checks.
        from ..backtest.ledger import cents
        mismatch=0
        for k in pick:
            s=p.symbols[ids[k]]
            quote=p.quote(u,s)
            executable=False
            if quote and not quote.halted and not quote.exit_only and not quote.st:
                limit=quote.bounds(s,p.days[u])[1]
                px=(quote.op*10010+5000)//10000
                executable=bool((not limit or (quote.op<limit and px<=limit)) and px<=round(quote.ref*1.04))
            mismatch+=int(executable!=ok[k])
        row=dict(day=d,common=in_common,raw=score_ic,n=len(j),known=int(known.sum()),
                 top6=locked,top10=top(z,yall,10),neutral=neutral,extended=extended,
                 same_known=ic(x[known],y[known]),cash_ic=ic(z,np.nan_to_num(yall)),
                 non_q1=ic(x[q[ok]>0],y[q[ok]>0]),entry_disagreement=mismatch,
                 q1_slots=int((q[pick]==0).sum()),within10=within(x[known],y[known],groups))
        for i in range(5):
            subset=q==i
            row["Q"+str(i+1)]=dict(ic=ic(x[q[ok]==i],y[q[ok]==i]),top6=top(z[subset],yall[subset],6))
        decay={}
        for h in reversed(H):
            z_h=outcome(t,j,h,len(p.days)-1)
            if z_h is None:
                decay={}
                break
            values=np.full(len(ids),np.nan)
            values[ok]=z_h
            decay[h]=(ic(x,z_h),top(z,values,6)["spread"])
        row["decay"]=decay
        row["common_decay"]=bool(in_common and decay and outcome(t,j,40,end) is not None)
        rows.append(row)
        if len(rows)%400==0:
            print("排雷",len(rows),flush=True)
    if len(rows)!=len(prior):
        raise ValueError("日期缺少")
    sub=[dict(r,decay=r["decay"] if r["common_decay"] else {}) for r in rows if r["common"]]
    np.save(path/"scores.npy",scores)
    save(path/"ic_days.json",rows)
    prefix=read(path/"prefix.json")
    save(path/"signal_attribution.json",dict(fitted=summarize(rows),common=summarize(sub),
         score_days=count,original_ic_days=len(rows),score_hash=digest(path/"scores.npy"),
         verdict="冻结上游因子存在分片前视，结果限诊断" if prefix["changed_rows"] else "未检出分片前视",
         prefix={k:v for k,v in prefix.items() if k!="shards"},
         registration=digest(path/"registration.json"),previous=read(path/"previous_controls.json")))
    print("信号审计完成",flush=True)


if __name__=="__main__":
    analyze(folder(sys.argv[1]))
