"""Pre-specified comparisons, every arm × rule × capital in one history Holm family."""
from collections import Counter
import numpy as np
from ..exam import grading as grade, tournament as tour, certify
from .snapshot import ARCHIVE, read
from .variants import replay


def windows(a,stream):
    days=a.p.days
    _,periods=grade.maturity_windows({"B":stream},len(days))
    common=read(ARCHIVE/"tournament.json")["research"]["segments"]
    segments=[(days.index(s["start"]),days.index(s["end"])) for s in common]
    if not all(stream[t-1].long for lo,hi in segments for t in range(lo,hi+1)):
        raise ValueError("成熟区间包含未拟合日")
    return dict(history=[(0,len(days)-1)],fitted=periods,common=segments)


def verify(p,book):
    n=tour.reconcile(book)
    details=set()
    errors=certify.holding_errors(p,book,details)
    if errors or any(x["delta"] for x in book.daily):
        raise ArithmeticError((errors,sorted(details)[:10]))
    return n


def measure(book):
    m=grade.summarize(book)
    m.update(grade.diagnostics(book))
    count=Counter(o["day"][:4] for o in book.trades if o["status"]=="filled")
    m["annual_fills"]={k:count[k] for k in m["annual_returns"]}
    m["holding_errors"]={}
    m["active"]=m["idle_mean"]["active"]
    return m


def changes(book):
    rows=book.daily
    nav=np.array([rows[0]["start_cash"]]+[r["nav"] for r in rows],float)
    nav[-1]-=rows[-1]["reserve"]
    def diff(v):
        return v[1:]/v[:-1]-1
    return (diff(nav),*(diff(np.array([1.]+[r[k] for r in rows])) for k in ("matched","actual_matched")))


def compound(books):
    """Only link normalized returns. Each segment starts from fresh cash and pays its reserve."""
    if len(books)==1:
        return measure(books[0])
    series=np.hstack([np.array(changes(b)) for b in books])
    paths=np.cumprod(1+series,axis=1)
    net,target,actual=paths[:,-1]-1
    nav=np.r_[1.,paths[0]]
    rows=[r for b in books for r in b.daily]
    return dict(net=net,excess=net-target,actual_excess=net-actual,matched=target,actual_matched=actual,
                drawdown=np.max(1-nav/np.maximum.accumulate(nav)),sessions=len(rows),
                turnover=np.mean([r["turnover"] for r in rows]),open_exposure=np.mean([r["open_exposure"] for r in rows]),
                cash=np.mean([r["market"]==0 for r in rows]),active=np.mean([r["idle_fen"]["active"]/r["open_nav"] for r in rows]),
                fills=sum(o["status"]=="filled" for b in books for o in b.trades),
                ledger_error_fen=max(abs(r["delta"]) for r in rows),holding_errors={})


def block_test(series,block):
    # Circular bootstrap, stratified by contiguous segment, no sampling across gaps.
    rng=np.random.default_rng(2026+block)
    totals=np.zeros(2000)
    for delta in series:
        n=len(delta)
        length=min(n,block)
        starts=rng.integers(0,n,(2000,(n+length-1)//length))
        idx=(starts[:,:,None]+np.arange(length)).reshape(2000,-1)[:,:n]%n
        totals+=delta[idx].sum(axis=1)
    means=totals/sum(map(len,series))
    mean=np.concatenate(series).mean()
    return dict(interval=np.quantile(means,[.025,.975]).tolist(),mean=mean,
                p=(1+np.sum(means-mean>=mean))/2001)


def holm(table):
    adj=0.
    result={}
    for i,k in enumerate(sorted(table,key=table.get)):
        adj=max(adj,min(1.,(len(table)-i)*table[k]))
        result[k]=adj
    return result


def examine(a,stream,arm,rule,capital):
    p=a.p
    checks=Counter()
    def run(lo,hi,**opts):
        b=replay(a,stream,rule,capital,lo,hi,arm=arm,**opts)
        checks["sessions"]+=verify(p,b)
        checks["books"]+=1
        return b
    out={}
    relative={}
    for scope,periods in windows(a,stream).items():
        books=[run(lo,hi) for lo,hi in periods]
        m=compound(books)
        if scope=="history":
            history=books[0]
            m["segments"]=[]
        else:
            m["segments"]=[dict(start=b.daily[0]["date"],end=b.daily[-1]["date"],metrics=measure(b)) for b in books]
        m["stress"]=compound([run(lo,hi,slip=20) for lo,hi in periods])
        deltas=[]
        for b in books:
            net,matched,actual=changes(b)
            deltas.append(net-matched)
        for length in (20,60):
            m["bootstrap"+str(length)]=grade.paired_test(books[0],length) if len(books)==1 else block_test(deltas,length)
        out[scope]=m
        relative[scope]=[changes(b)[0] for b in books]
    for paper,(lo,hi) in tour.windows(p).items():
        if paper=="history":
            m=out[paper]
        else:
            b=run(lo,hi)
            m=out[paper]=grade.summarize(b,paper)
            m.update(grade.diagnostics(b))
            m["stress"]=grade.summarize(run(lo,hi,slip=20),paper)
        m["failures"]=grade.reasons(m,paper,m["stress"])
        m["trained_days"]=sum(s.long for t,s in stream.items() if lo<=t+1<=hi)
        if paper in grade.PAPERS and m["trained_days"]<m["sessions"]:
            m["failures"].append("短历史规则压力或冷启动")
    if capital==200000:
        out["sensitivity"]={k:measure(run(0,len(p.days)-1,**{k:True})) for k in ("strict","zero")}
    out["checks"]=dict(**checks,holding_errors={},ledger_error_fen=0)
    return out,relative


def finalize(results):
    # Keep grade.assess's original E0 comparison, paper gates, block checks and Holm procedure.
    names={k:"5_"+k.replace("B_base","BASE") for k in results}
    tables={names[k]:v for k,v in results.items()}
    grades={k:grade.aggregate(v) for k,v in tables.items()}
    grade.assess(tables,grades)
    for k,v in results.items():
        v["grade"]=grades[names[k]]
        v["history"]["holm_p"]=v["grade"]["holm_p"]
    for s in ("fitted","common"):
        probs=holm({k:v[s]["bootstrap20"]["p"] for k,v in results.items()})
        for k,v in results.items():
            v[s]["holm_p"]=probs[k]


def contrasts(returns):
    # B2 minus B3 isolates native sizing on identical net forecasts. No selection by outcomes.
    table={}
    for rule in tour.POLICIES:
        for cap in tour.CAPITALS:
            for x,y in (("B1","B_base"),("B2","B_base"),("B2","B3")):
                suffix=f"_{rule}_{cap}"
                for scope in ("common","fitted","history"):
                    left,right=(returns[r+suffix][scope] for r in (x,y))
                    delta=[u-v for u,v in zip(left,right,strict=True)]
                    key=f"{scope}_{x}-{y}"+suffix
                    table[key]={str(n):block_test(delta,n) for n in (20,60)}
    for k,v in holm({k:r["20"]["p"] for k,r in table.items()}).items():
        table[k]["holm_p"]=v
    return table
