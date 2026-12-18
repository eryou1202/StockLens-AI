"""Conditional stock substitution. Fix the real close-time intentions, not future fills."""
from collections import defaultdict
import hashlib
import random

import numpy as np

from ..backtest.ledger import Ledger,Order,cents
from .certify import board,holding_errors

SEEDS=tuple(range(310000,310200))


def strata(a,t):
    p=a.p
    ids=np.flatnonzero(a.mask[t])
    # Cross-section at t only. ADV is liquidity, never reported as market cap.
    ordered=ids[np.argsort(p.adv[t,ids],kind="stable")]
    groups=defaultdict(list)
    keys={}
    for rank,j in enumerate(ordered):
        s=p.symbols[j]
        industry=p.sector.get((t,s))
        if not industry or str(industry).strip().lower() in {"unknown","nan","none","未分类"}:
            industry=None
        key=board(s),min(4,rank*5//len(ids)),industry
        keys[s]=key
        groups[key].append(s)
    return keys,groups


def simulate(a,tape,capital,cap,seed,pools,quotes):
    p=a.p
    rng=random.Random(seed)
    book=Ledger(capital,cap=cap)
    slots={}
    assigned=planned=exact=industry=0
    layers=defaultdict(lambda:[0,0,0])
    trace=hashlib.sha256()
    for t,base,weight,intents,held in tape:
        # Release only when both sides have exited. No sell proceeds are anticipated.
        slots={s:r for s,r in slots.items() if s in held or r in book.positions}
        reserved=set(slots.values())|set(held)|{o.symbol for o in intents}
        requested={o.symbol for o in intents}
        # Real buy rejected while substitute filled, or partial exit left a tail.
        # Only undo a now-orphaned lot on the next open after this became known.
        orders=[Order(r,-book.positions[r].shares,"slot_closed",bucket=book.positions[r].bucket)
                for s,r in slots.items() if s not in held and s not in requested
                and r in book.positions and r not in book.pending]
        for o in intents:
            s=o.symbol
            if o.qty<0:
                r=slots.get(s)
                if r in book.positions and s in held:
                    q=book.positions[r].shares
                    qty=q if -o.qty>=held[s] else int(q*(-o.qty)/held[s])//100*100
                    if qty:
                        orders.append(Order(r,-qty,o.reason,bucket=o.bucket))
                continue
            if t<1:
                raise ValueError("no prior close")
            if t not in pools:
                pools[t]=strata(a,t-1)
            keys,groups=pools[t]
            planned+=o.budget
            if s not in keys:
                continue
            b,q,g=keys[s]
            layer=layers[f"{b}/Q{q+1}/{g or 'unknown'}"]
            layer[0]+=o.budget
            if s not in slots:
                for band in (q,q-1,q+1):
                    pool=[x for x in groups.get((b,band,g),()) if x not in reserved]
                    if pool:
                        slots[s]=rng.choice(pool)
                        reserved.add(slots[s])
                        break
            r=slots.get(s)
            if r not in keys or r in held or r in requested or r in book.pending:
                continue
            # Never rotate a held substitute just because its stratum drifted.
            if keys[r][0]!=b or keys[r][2]!=g or abs(keys[r][1]-q)>1:
                continue
            layer[1]+=o.budget
            layer[2]+=o.budget*(keys[r]==keys[s])
            assigned+=o.budget
            exact+=o.budget*(keys[r]==keys[s])
            industry+=o.budget*(g is not None)
            price=cents(p.close[t-1,p.ids[r]])
            budget=o.budget*book.nav//base
            orders.append(Order(r,budget//price//100*100,o.reason,budget,o.bucket,
                                ceiling=round(price*1.04),route=o.route))
            trace.update(f"{t}:{s}:{r}:{budget}\n".encode())
        names=set(book.positions)|{o.symbol for o in orders}
        day={}
        for s in names:
            if (t,s) not in quotes:
                quotes[t,s]=p.quote(t,s)
            day[s]=quotes[t,s]
        book.step(t,p.days[t],day,orders,p.actions.get(t))
    return book,dict(seed=seed,planned_fen=planned,matched_fen=assigned,exact_fen=exact,
                     industry_fen=industry,layers=dict(layers),mapping_sha256=trace.hexdigest())


def net(book):
    last=book.daily[-1]
    return (last["nav"]-last["reserve"])/book.daily[0]["start_cash"]-1


def diagnose(a,tape,real,capital,cap,reconcile):
    if not any(o.qty>=0 for _,_,_,orders,_ in tape for o in orders):
        return dict(status="无买入意图，未参评",paths=[])
    pools,quotes,paths={},{},[]
    actual=net(real)
    for seed in SEEDS:
        b,m=simulate(a,tape,capital,cap,seed,pools,quotes)
        days=reconcile(b)
        gap=sum(abs(x["open_exposure"]-y["open_exposure"])
                for x,y in zip(b.daily,real.daily,strict=True))/days
        m.update(net=net(b),open_exposure_mae=gap,sessions=days,buys=b.bought,
                 holding_errors=dict(holding_errors(a.p,b)))
        paths.append(m)
    dist=np.array([m["net"] for m in paths])
    def total(key):
        return sum(m[key] for m in paths)
    matched=total("matched_fen")/max(1,total("planned_fen"))
    exact=total("exact_fen")/max(1,total("planned_fen"))
    sector=total("industry_fen")/max(1,total("matched_fen"))
    deviation=total("open_exposure_mae")/len(paths)
    valid=(matched>=.95 and deviation<=.05 and not any(m["holding_errors"] for m in paths)
           and not holding_errors(a.p,real))
    strata_totals=defaultdict(lambda:np.zeros(3,dtype=np.int64))
    for row in paths:
        for key,values in row.pop("layers").items():
            strata_totals[key]+=values
    summary={key:dict(planned_fen=int(n),rate=m/n,exact=x/n)
             for key,(n,m,x) in strata_totals.items() if n>0}
    return dict(strata=summary,status="设计诊断" if valid else "匹配、暴露或核价未过，仅作诊断",
                method="板块 × 成交额五分位 × 行业" if sector==1 else "缺行业降级负对照，成交额分层不等于市值",
                match_rate=matched,exact_rate=exact,industry_fraction=sector,open_exposure_mae=deviation,
                observed=actual,net_difference=actual-dist.mean(),percentile=float(np.mean(dist<actual)),
                quantiles=dict(zip(("p05","p50","p95"),np.quantile(dist,[.05,.5,.95]).tolist())),
                p=(1+int(np.sum(dist>=actual)))/(len(paths)+1),ledger_error_fen=0,paths=paths)
