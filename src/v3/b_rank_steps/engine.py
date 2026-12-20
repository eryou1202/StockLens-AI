"""One ledger per segment. Queues span separate auctions, never a synthetic loan."""
from collections import Counter
import random
import numpy as np
from ..backtest.ledger import cents,Ledger,Order
from ..exam.tournament import reconcile
from ..exam.certify import holding_errors
from ..b_rank_clean.experiment import sizing
from .schedule import assignments

KEYS=["unmatched","lot_target","blocked","cash","lot_open","carry_and_marks","drift"]


def intent(p,b,t,names,old,slots):
    # No quote later than the signal close is accessed here.
    unit=round(b.nav*.85/slots)
    buys=[]
    sells=[]
    lot=small=0
    for s in old:
        # When this sleeve expires its old partial reduction no longer defines
        # the target. A still-blocked full liquidation is never cancelled.
        if s in b.pending and b.pending[s].reason=="resize":
            del b.pending[s]
        pos=b.positions.get(s)
        if s not in names and pos and not pos.frozen and s not in b.pending:
            sells.append(Order(s,-pos.shares,"expired"))
    for s in names:
        px=cents(p.close[t,p.ids[s]])
        qty=unit//px//100*100
        if qty<(200 if s.startswith("68") else 100):
            small+=1
            qty=0
        lot+=unit-px*qty
        pos=b.positions.get(s)
        if s in b.pending or pos and pos.frozen:
            continue
        held=pos.shares if pos else 0
        if held>qty:
            down=held if not qty else (held-qty)//100*100
            if down and not (s.startswith("68") and down<200 and down<held):
                sells.append(Order(s,-down,"resize"))
        elif qty>held or not held:
            buys.append(Order(s,qty-held,"entry",unit-held*px,ceiling=round(px*1.04)))
    return unit,sells,buys,lot,small


def adjust(buys,events):
    # Only known after day one. T+2 actions are applied once by the ledger.
    for o in buys:
        if o.symbol in events:
            act=events[o.symbol]
            o.qty=int(o.qty*(1+act.bonus)+1e-6)
            o.ceiling=round((o.ceiling-act.dividend*104)/(1+act.bonus))
    return buys


def losses(book,t,quotes,actions,orders,before,trade_start,nav,counters):
    cash=block=rounding=0
    requests={v.symbol:v for v in orders}
    for row in book.trades[trade_start:]:
        if row["side"]!="buy":continue
        s=row["symbol"]
        o=requests[s]
        if row["status"] not in ("filled","cash_lot_or_capacity"):
            block+=o.budget
            continue
        q=quotes[s]
        ratio=1+getattr(actions.get(s),"bonus",0)
        free,lots=sizing(book.daily[-1]["date"],s,q,o,int(before.get(s,0)*ratio+1e-6),ratio,int(book.cap*nav))
        actual=row.get("qty",0)
        if lots<actual:raise ArithmeticError((s,t,"现金上界"))
        cash+=(lots-actual)*q.op
        counters["cash_limited"]+=int(lots>actual)
        rounding+=(free-lots)*q.op
    return block,cash,rounding


def run(p,scripts,single,seed,cache,weights,trace=False):
    rng=None if seed is None else random.Random(seed)
    nav=[]
    openings=[]
    decomposition=[]
    annual=[]
    orders=Counter()
    counters=Counter()
    issues=Counter()
    detail=set()
    trades=[]
    daily=[]
    exact=planned=0
    sale_exp=[]
    buy_exp=[]
    slots=6 if single else 8
    for lo,hi,plans in scripts:
        b=Ledger(200000,strict=True)
        stream={t:(k,ns,old,n) for t,k,ns,old,n in assignments(plans,rng)}
        active=np.zeros((1 if single else 4,5))
        split=np.zeros((hi-lo+1,7))
        scale=nav[-1] if nav else 1.
        queue=None
        for t in range(lo,hi+1):
            events=p.actions.get(t,{})
            day=p.days[t]
            buy=queue is not None
            sale=t in stream
            oldnav=b.nav
            start=len(b.trades)
            requests=[]
            if sale:
                if buy:raise ArithmeticError("重叠换仓")
                k,names,old,n=stream[t]
                unit,requests,entries,lot,small=intent(p,b,t-1,names,old,slots)
                wanted=len(plans[t][1].picks)
                if seed is None: weights[t]=unit
                exact+=weights[t]*n
                planned+=weights[t]*wanted
                counters.update(slots=wanted,assigned=len(names),under_minimum=small,sale_sessions=1)
                active[k]=0
                queue=(t,k,entries,(wanted-len(names))*unit,lot,b.nav)
            elif buy:
                source,k,requests,missing,lot,budget=queue
                if t!=source+1:raise ArithmeticError("买入时点")
                queue=None
                before={s:pos.shares for s,pos in b.positions.items()}
                counters["buy_sessions"]+=1
            if any((o.qty<0 and not sale) or (o.qty>=0 and not buy) for o in requests):
                raise ArithmeticError(day)
            batch={}
            for s in set(b.positions)|set(b.pending)|{o.symbol for o in requests}:
                if (t,s) not in cache:cache[t,s]=p.quote(t,s)
                batch[s]=cache[t,s]
            b.step(t,day,batch,requests,events)
            row=b.daily[-1]
            if row["delta"]:raise ArithmeticError("账本差额")
            opened=row["open_exposure"]
            if sale:
                adjust(queue[2],events)
                sale_exp.append(opened)
            if buy:
                paid=sum(r["gross"]+r["commission"]+r["transfer"] for r in b.trades[start:]
                         if r["status"]=="filled" and r["side"]=="buy")
                if paid>row["start_cash"]+row["income"]:raise ArithmeticError("使用未结卖款")
                block,cash,rounding=losses(b,t,batch,events,requests,before,start,oldnav,counters)
                active[k]=np.array([missing,lot,block,cash,rounding])/budget
                buy_exp.append(opened)
            if sale or buy:
                split[t-lo,:5]=active.sum(axis=0)
                split[t-lo,5]=.85-opened-split[t-lo,:5].sum()
            elif t>lo:
                split[t-lo,:6]=split[t-lo-1,:6]
            else:
                split[t-lo,5]=.85
            split[t-lo,6]=.85-opened-split[t-lo,:6].sum()
            openings.append(opened)
            nav.append(scale*(b.nav-(row["reserve"] if t==hi else 0))/20_000_000)
            annual.append(day[:4])
            if trace:
                daily.append(dict(date=day,auction="sell" if sale else "buy" if buy else "hold",
                    start_cash=row["start_cash"],sales=row["sales"],purchases=row["purchases"],
                    income=row["income"],cash=b.cash,delta=row["delta"],exposure=opened,nav=nav[-1],
                    signal=p.days[t-1] if sale else None,targets=stream[t][1] if sale else None))
        decomposition.append(split)
        counters["book_days"]+=reconcile(b)
        issues.update(holding_errors(p,b,detail))
        if trace:trades.extend(b.trades)
        for tr in b.trades:
            orders[tr["side"]+"_"+tr["status"]]+=1
            if tr["status"]=="filled":
                counters["fills"]+=1
                counters["floor"]+=int(tr["commission"]==500)
                counters["commission_fen"]+=tr["commission"]
                counters["gross_fen"]+=tr["gross"]
                counters["buy_fills"]+=int(tr["side"]=="buy")
                counters["buy_floor"]+=int(tr["side"]=="buy" and tr["commission"]==500)
    wealth=np.r_[1.,nav]
    x=np.asarray(openings)
    result=dict(seed=seed,net=wealth[-1]-1,drawdown=float(np.max(1-wealth/np.maximum.accumulate(wealth))),
        sessions=len(x),open_exposure=x.mean(),sale_exposure=np.mean(sale_exp),buy_exposure=np.mean(buy_exp),
        exposure_sd=x.std(),low_fraction=np.mean(x<.5),ledger_error_fen=0,holding_errors=dict(issues),
        holding_details=sorted(detail),checks=counters,orders=orders,planned=planned,exact=exact,
        floor_rate=counters["floor"]/max(1,counters["fills"]),
        buy_floor_rate=counters["buy_floor"]/max(1,counters["buy_fills"]))
    if trace:result.update(daily=daily,trades=trades)
    return result,x,np.vstack(decomposition)
