"""Close-time intentions and next-open fills only. No forecasts of the next quote."""
from math import sqrt
from statistics import mean,pstdev
import random

from .ledger import FundBook,charges,gross,mills,up
from .sources import BUCKETS,SYMBOLS

LINES=("B0_CASH_BOND","B1_ALL_WEATHER","B2_MOM_VOL_ROTATION")
CAPITALS=(15000,50000,200000)
SAFE=BUCKETS["bond_cash"]


def distribute(target,names,weight,bars):
    valid=[s for s in names if s in bars and bars[s]["tradable"]]
    if valid:
        for s in valid:
            target[s]=target.get(s,0)+weight/len(valid)


def bond(target,weight,bars,book):
    if weight<=0:
        return
    # When equal portions cannot buy one lot each, prefer money, then short bonds.
    options=[s for s in ("511880.SH","511010.SH","511260.SH") if s in bars and bars[s]["tradable"]]
    for n in range(len(options),0,-1):
        cost=max(gross(mills(bars[s]["close"]),100) for s in options[:n])
        if cost+charges(cost,book.ppm,book.minimum)["commission"]<=book.nav*weight/n:
            distribute(target,options[:n],weight,bars)
            return


def weights(line,bars,series,book):
    target={}
    if line==LINES[0]:
        bond(target,1.,bars,book)
        return target,{}
    if line==LINES[1]:
        distribute(target,BUCKETS["broad"]+BUCKETS["dividend"],.25,bars)
        distribute(target,BUCKETS["gold"],.25,bars)
        distribute(target,BUCKETS["overseas"],.25,bars)
        bond(target,.25,bars,book)
        return target,{}
    if line!=LINES[2]:
        raise ValueError(line)
    momentum={}
    inv={}
    for s,x in series.items():
        if s in SAFE or len(x)<127 or not bars.get(s,{}).get("tradable"):
            continue
        if not x[-127] or any(not v for v in x[-21:]):
            continue
        momentum[s]=x[-1]/x[-127]-1
        vol=pstdev(v/u-1 for u,v in zip(x[-21:-1],x[-20:]))
        if vol>0 and momentum[s]>0:
            inv[s]=1/vol
    top=sorted(inv,key=lambda s:(-momentum[s],s))[:3]
    risk=len(top)/3
    for s in top:
        target[s]=risk*inv[s]/sum(inv[u] for u in top)
    bond(target,1-risk,bars,book)
    return target,momentum


def intents(book,bars,target):
    changes={}
    for s in sorted(set(target)|set(book.units)):
        b=bars.get(s)
        if not b or not b["tradable"]:
            continue
        w=target.get(s,0)
        existing=book.units.get(s,0)
        lots=int(w*book.nav)//gross(mills(b["close"]),100)
        desired=100*lots
        if desired==0 and w>0:
            book.blocked["sub_lot_target"]+=1
        delta=desired-existing
        if delta and desired and existing:
            delta=(1 if delta>0 else -1)*(abs(delta)//100*100)
        if delta:
            changes[s]=delta
    return changes


def friction_gate(book,orders,bars,mom):
    # Optional relative-momentum switches only. Never veto an absolute-risk exit.
    sells=[s for s,q in orders.items() if q<0 and mom.get(s,0)>0]
    buys=[s for s,q in orders.items() if q>0 and mom.get(s,0)>0]
    if not sells or not buys:
        return orders
    def side(names):
        amount=value=cost=0
        for s in names:
            nominal=gross(mills(bars[s]["close"]),abs(orders[s]))
            amount+=nominal
            value+=nominal*mom[s]
            cost+=charges(nominal,book.ppm,book.minimum)["commission"]+nominal*book.slip/10000
        return amount,value/amount,cost
    x,old,left=side(sells)
    y,new,right=side(buys)
    if (new-old)*min(x,y)<=2*(left+right):
        book.blocked["cost_gate"]+=1
        return {s:q for s,q in orders.items() if s not in sells+buys}
    return orders


def simulate(market,meta,line,capital,gate=False,**cost):
    book=FundBook(capital,meta,**cost)
    series={s:[] for s in SYMBOLS}
    last=None
    planned={}
    follow=None
    book.signals=[]
    for day,bars in market.items():
        book.begin(day,bars)
        for s,q in sorted(planned.items(),key=lambda pair:(pair[1]>0,pair[0])):
            event=meta[s]["events"].get(day,{})
            if event.get("type")=="split":
                q=up(abs(q),event["ratio"])*(1 if q>0 else -1)
            book.trade(s,q,bars.get(s))
        book.close(bars)
        for s,x in series.items():
            x.append(bars.get(s,{}).get("total_return_index"))
        # First observed close of the period. No lookahead to the next session.
        stamp=day[:7] if line==LINES[2] else (day[:4],(int(day[5:7])-1)//3)
        planned={}
        if stamp!=last:
            target,mom=weights(line,bars,series,book)
            last=stamp
            planned=intents(book,bars,target)
            if gate and line==LINES[2]:
                planned=friction_gate(book,planned,bars,mom)
            # One following close may reconsider previously approved buys with settled cash.
            follow={s:target[s] for s,q in planned.items() if q>0} if any(q<0 for q in planned.values()) else None
        elif follow:
            planned={s:q for s,q in intents(book,bars,follow).items() if q>0 and s in follow}
            follow=None
        if planned:
            book.signals.append(dict(date=day,orders=planned))
    return book


def summary(book,capital):
    start=last=peak=capital*100
    returns=[]
    annual={}
    mdd=0.
    for row in book.history:
        nav=row["nav"]
        year=row["date"][:4]
        if year not in annual:
            annual[year]={"start":last}
        annual[year]["end"]=nav
        peak=max(peak,nav)
        mdd=max(mdd,1-nav/peak)
        returns.append(nav/last-1)
        last=nav
    cagr=(last/start)**(252/len(returns))-1
    vol=pstdev(returns)
    return dict(initial_yuan=capital,end_nav_yuan=last/100,total_return=last/start-1,cagr=cagr,
        years={k:v["end"]/v["start"]-1 for k,v in annual.items()},max_drawdown=mdd,
        sharpe=mean(returns)*sqrt(252)/vol if vol else None,calmar=cagr/mdd if mdd else None,
        commission_yuan=sum(v["commission"] for v in book.trades)/100,
        slippage_yuan=sum(v["slippage"] for v in book.trades)/100,stamp_yuan=0,transfer_yuan=0,
        utilization=mean(v["market"]/v["nav"] for v in book.history),
        distributions_yuan=sum(v["paid"] for v in book.history)/100,
        splits=sum(v["type"]=="split" for v in book.actions),
        fills=len(book.trades),blocked=dict(book.blocked),sessions=len(returns),
        ledger_error_fen=max(r["ledger_error_fen"] for r in book.history))


def verify_prefix(market,meta,line,capital,book,**options):
    cuts=sorted(random.Random(20261217).sample(range(2,len(market)),3))
    days=list(market)
    for n in cuts:
        prefix={d:market[d] for d in days[:n]}
        clipped={s:dict(m,events={d:e for d,e in m["events"].items() if d<=days[n-1]})
                 for s,m in meta.items() if m["list_date"]<=days[n-1]}
        replay=simulate(prefix,clipped,line,capital,**options)
        if (replay.history!=book.history[:n] or
                replay.trades!=[v for v in book.trades if v["day"]<=days[n-1]] or
                replay.signals!=[v for v in book.signals if v["date"]<=days[n-1]]):
            raise AssertionError("未来截断不一致 "+days[n-1])
    return [days[n-1] for n in cuts]
