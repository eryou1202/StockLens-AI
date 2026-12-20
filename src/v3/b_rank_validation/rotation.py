"""Fixed 20-session horizons. The only differences are the four registered treatments."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import random
import numpy as np

from ..backtest.ledger import Ledger,Order,cents
from ..exam.certify import board,holding_errors
from ..exam.tournament import reconcile
from .signals import quintile


@dataclass
class CrossSection:
    t:int
    picks:list
    layer:dict
    pools:dict


def select(a,scores,t,arm):
    """T close only, including the denominator for liquidity quintiles."""
    p=a.p
    ids=np.flatnonzero(a.mask[t])
    q=quintile(p.adv[t,ids])
    z=scores[t,ids]
    if not np.isfinite(z).all():
        raise ValueError(p.days[t])
    keep=(z>0 if arm=="R3" else q>0 if arm=="R4" else np.ones(len(ids),bool))
    order=np.argsort(-z,kind="stable")
    targets=order[keep[order]][:6]
    picks=[p.symbols[ids[k]] for k in targets]
    def layer(s,k):
        return board(s),int(q[k]),p.sector.get((t,s)) or None
    layers={s:layer(s,k) for k,s in zip(targets,picks,strict=True)}
    pools={g:[] for g in layers.values()}
    for k in np.flatnonzero(keep):
        s=p.symbols[ids[k]]
        group=layer(s,k)
        if group in pools and s not in layers:
            pools[group].append(s)
    return CrossSection(t,picks,layers,pools)


def replace_names(plan,prior,rng):
    # Allocate retained names first. Never inspect tomorrow's opening quotes.
    result={}
    for s in plan.picks:
        group=plan.layer[s]
        if s in prior and prior[s] in plan.pools[group]:
            result[s]=prior[s]
    used=set(result.values())
    for s in plan.picks:
        if s not in result:
            pool=[v for v in plan.pools[plan.layer[s]] if v not in used]
            if pool:
                result[s]=rng.choice(pool)
                used.add(result[s])
    return result


def rebalance(p,t,book,names):
    """Fixed slots with no redistribution. Net overlaps and keep any pending sale."""
    budget=round(book.nav*.85/6)
    orders=[]
    for s,pos in book.positions.items():
        if s not in names and not pos.frozen and s not in book.pending:
            orders.append(Order(s,-pos.shares,"expiry"))
    for s in names:
        if s in book.pending:
            continue
        pos=book.positions.get(s)
        if pos and pos.frozen:
            continue
        price=cents(p.close[t,p.ids[s]])
        held=pos.shares if pos else 0
        target=budget//price//100*100
        if held>target:
            qty=held if not target else (held-target)//100*100
            if qty:
                orders.append(Order(s,-qty,"resize"))
        elif target>held or not held:
            orders.append(Order(s,target-held,"rotate",budget-held*price,ceiling=round(price*1.04)))
    return orders


def schedule(a,scores,periods,arm):
    sleeves=4 if arm=="R2" else 1
    return [(lo,hi,[{t:select(a,scores,t-1,arm) for t in range(lo+5*k,hi+1,20)}
                   for k in range(sleeves)]) for lo,hi in periods]


def run_path(p,plans,seed=None,quotes=None,real_nav=None):
    rng=random.Random(seed)
    controls=seed is not None
    paths=[]
    exposures=[]
    checks=Counter()
    issues=Counter()
    detail=set()
    orders=Counter()
    fills=Counter()
    planned=exact=0
    annual=[]
    slips=0
    for lo,hi,schedules in plans:
        books=[Ledger(200000//len(schedules),strict=True) for _ in schedules]
        slots=[{} for _ in books]
        points=[]
        for t in range(lo,hi+1):
            opening=opened=0
            for k,b in enumerate(books):
                plan=schedules[k].get(t)
                requests=[]
                if plan:
                    names=plan.picks
                    if controls:
                        slots[k]=replace_names(plan,slots[k],rng)
                        unit=real_nav[t,k]
                        planned+=unit*len(names)
                        exact+=unit*sum(plan.layer[s][2] is not None for s in slots[k])
                        names=[slots[k][s] for s in plan.picks if s in slots[k]]
                    else:
                        real_nav[t,k]=round(b.nav*.85/6)
                    requests=rebalance(p,t-1,b,names)
                    checks["slots"]+=len(plan.picks)
                    checks["assigned"]+=len(names)
                symbols=set(b.positions)|set(b.pending)|{o.symbol for o in requests}
                batch={}
                for s in symbols:
                    if (t,s) not in quotes:
                        quotes[t,s]=p.quote(t,s)
                    batch[s]=quotes[t,s]
                b.step(t,p.days[t],batch,requests,p.actions.get(t))
                row=b.daily[-1]
                if row["delta"]:
                    raise ArithmeticError("资金不平")
                opened+=row["open_market"]
                opening+=row["open_nav"]
            exposures.append(opened/opening)
            total=sum(b.nav for b in books)
            if t==hi:
                total-=sum(b.daily[-1]["reserve"] for b in books)
            points.append(total/20000000)
            annual.append(p.days[t][:4])
        paths.extend((np.asarray(points)*(paths[-1] if paths else 1.)).tolist())
        for book in books:
            checks["book_days"]+=reconcile(book)
            issues.update(holding_errors(p,book,detail))
            for tr in book.trades:
                orders[tr["side"]+"_"+tr["status"]]+=1
                if tr["status"]=="filled":
                    checks["fills"]+=1
                    checks["floor"]+=int(tr["commission"]==500)
                    checks["commission_fen"]+=tr["commission"]
                    checks["gross_fen"]+=tr["gross"]
                    fills[tr["day"][:4]]+=1
            checks["commission_minimum"]+=book.minimum
    if checks["floor"]!=checks["commission_minimum"]:
        raise ArithmeticError("最低佣金统计不符")
    nav=np.r_[1.,paths]
    daily=nav[1:]/nav[:-1]
    years={y:dict(net=np.prod(daily[np.array(annual)==y])-1,fills=fills[y]) for y in sorted(set(annual))}
    result=dict(seed=seed,net=nav[-1]-1,drawdown=float(np.max(1-nav/np.maximum.accumulate(nav))),
                annual=years,fills=checks["fills"],floor_rate=checks["floor"]/checks["fills"] if checks["fills"] else None,
                ledger_error_fen=0,holding_errors=dict(issues),holding_details=sorted(detail),orders=orders,
                checks=checks,open_exposure=np.mean(exposures),sessions=len(paths),planned=planned,exact=exact)
    return result,np.asarray(exposures)
