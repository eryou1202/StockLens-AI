"""End-of-day planning and open-only execution. No broker or live data."""
from datetime import date
import numpy as np

from .ledger import Ledger, Order, cents
from ..routes.models import covariance, optimal


def week_end(days,t):
    def week(d):
        return date.fromisoformat(d).isocalendar()[:2]
    return t+1<len(days) and week(days[t])!=week(days[t+1])


def ranked(sig,bucket):
    return sorted((s for s in sig.ranks if sig.buckets[s]==bucket),key=sig.ranks.get)


def risk_exit(p,atr):
    if p.peak-p.basis>=p.risk and atr>0:
        p.stop=max(p.stop,p.peak-round(atr*(2 if p.bucket=="defense" else 3)))
    return p.mark<=p.stop


def targets(panel,t,sig,book,allocation="native",brake=False):
    p=panel.p
    a="B" not in sig.buckets.values()
    names=[]
    for bucket in (("attack","defense") if a else ("B",)):
        names.extend(s for s in ranked(sig,bucket) if sig.ranks[s]<=(3 if a else 6))
    book.planned_exposure=0.
    if not names:
        return {},0.
    ids=[p.ids[s] for s in names]
    hist=panel.ret[t-59:t+1,ids]
    cov=covariance(hist)
    old=np.array([(book.positions[s].shares*book.positions[s].mark/book.nav)
                  if s in book.positions else 0 for s in names])
    if allocation!="native":
        exposure={"fixed":.70,"weather":panel.weather[t],
                  "brake":0. if brake else panel.weather[t]}[allocation]
        book.planned_exposure=exposure
        w=np.full(len(names),exposure/len(names))
    elif sig.route in ("C","D"):
        utility=np.array([max(0,sig.utility[s]) for s in names])
        if sig.route=="C":
            strength=utility/np.array([max(.005,sig.details[s]["risk"]) for s in names])
        else:
            adv=np.maximum(p.adv[t,ids],1)
            strength=utility*np.array([sig.details[s]["breadth"] for s in names])*np.sqrt(adv/adv.max())
        book.planned_exposure=.70
        w=strength*.70/max(1e-12,strength.sum())
    elif not a:
        mu=np.array([sig.utility[s] for s in names])
        w=optimal(mu,cov*20,old,book.cap,cost=.0031)
        book.planned_exposure=float(w.sum())
        book.touches["single_cap"]+=int(np.sum(w>=book.cap-1e-10))
    else:
        w=np.zeros(len(ids))
        for ix,b in enumerate(("attack","defense")):
            loc=np.array([sig.buckets[s]==b for s in names])
            positive=np.maximum(0.,[sig.utility[s] for s in names])
            v=np.where(loc,positive/np.maximum(np.sqrt(np.diag(cov)),.006),0.)
            if v.sum():
                w+=sig.mix[ix]*v/v.sum()
        book.touches["single_cap"]+=int(np.sum(w>book.cap))
        w=np.minimum(w,book.cap)
        w[np.isfinite(hist).sum(axis=0)<40]=0
        annual=np.sqrt(max(0.,252*w@cov@w))
        book.touches["volatility"]+=int(annual>.12)
        scale=min(1.,.12/annual) if annual else 0.
        book.planned_exposure=sum(sig.mix[:2])*scale
        w*=scale
    out={}
    sector={}
    for s,weight in zip(names,w):
        group=p.sector.get((t,s))
        if t>=panel.sector_start and not group:
            group="Unknown"
        if group:
            pre=weight
            weight=min(weight,max(0.,(.05 if group=="Unknown" else .2)-sector.get(group,0.)))
            book.touches["industry"]+=int(weight<pre)
            sector[group]=sector.get(group,0.)+weight
        book.touches["single_cap"]+=int(weight>book.cap)
        out[s]=min(book.cap,float(weight))
    return out,sum(out.values())


class Planner:
    def __init__(self,policy,swap_gate=None):
        self.swap_gate=swap_gate
        self.policy=policy
        self.weak={}
        self.deferred={}
        self.reserve=[]
        self.started=False
        self.initial=None
        self.first=None

    def decide(self,panel,t,sig,book,weights,limit,failed=(),initial=False,exits_only=False):
        p=panel.p
        weekly=self.policy=="E2"
        mechanical=self.policy=="E0"
        review=not weekly or week_end(p.days,t)
        if initial and self.first is None and review:
            self.initial=weights.copy()
            self.first=t
        warm=initial and self.first is not None and t-self.first<5
        if warm:
            weights={s:w*(t-self.first+1)/5 for s,w in self.initial.items()}
        book.wait_demand=0
        liquid=book.cash
        normal=int(book.nav*(.16 if weekly else .10))
        if not self.started or warm or mechanical:
            normal=book.nav
        orders=[]
        values={s:pos.mark*pos.shares for s,pos in book.positions.items()}
        sold=set()
        considered=set()
        swap_candidates={}
        slots=2 if weekly and not warm else 6
        need=max(0,sum(values.values())-round(limit*book.nav)) if not exits_only else 0
        for s in sorted(values,key=lambda x:sig.utility.get(x,-1)):
            pos=book.positions[s]
            if s in book.pending or pos.frozen:
                continue
            j=p.ids[s]
            atr=panel.atr[t,j]
            atr=cents(atr) if np.isfinite(atr) else 0
            why=""
            qty=pos.shares
            if mechanical:
                qty=pos.available(t+1,5)
                if qty:
                    why="expiry"
            elif risk_exit(pos,atr):
                why="stop"
            elif sig.route=="C" and pos.take and pos.mark>=pos.take:
                why="take"
            elif sig.route=="C" and sig.utility.get(s,0)<0 and review:
                why="expectancy"
            elif sig.route=="D" and s not in sig.ranks and review:
                why="diffusion_exit"
                if sig.state!="missing_industry" and qty>=400:
                    qty=qty//200*100
            elif review and not warm:
                k=6 if pos.bucket=="B" else 3
                rank=sig.ranks.get(s,999) if sig.buckets.get(s)==pos.bucket else 999
                weak=sig.utility.get(s,-1)<=0
                outside=rank>1.5*k
                self.weak[s]=self.weak.get(s,0)+1 if (weak or weekly and outside) else 0
                challenger=max((sig.utility[x] for x in weights if x not in values
                                and sig.buckets[x]==pos.bucket),default=-1)
                diff=challenger-sig.utility.get(s,-1)
                if self.weak[s]>=2 or (not weekly and outside and diff>1.5*.0031):
                    if slots or exits_only:
                        why="weak" if weak else "buffer"
                        slots-=1
            if not why and need>book.nav*.01 and not mechanical:
                why="risk"
                qty=min(pos.shares,int(np.ceil(need/pos.mark/100))*100)
                if s.startswith("68") and qty<200:
                    qty=min(200,pos.shares)
            if why:
                if why in ("weak","buffer") and not exits_only:
                    qty=min(qty,normal//pos.mark//100*100)
                    if qty and self.swap_gate is not None and weekly and need<=book.nav*.01:
                        allowed=swap_candidates.setdefault(pos.bucket,set())
                        if not self.swap_gate.consider(panel,t,sig,book,s,qty,weights,considered):
                            continue
                        allowed.add(self.swap_gate.log[-1]["candidate"])
                    normal-=qty*pos.mark
                if qty:
                    orders.append(Order(s,-qty,why,bucket=pos.bucket))
                    need=max(0,need-qty*pos.mark)
                    sold.add(s)
        if exits_only:
            return orders
        # A rejected main receives one recomputed, one-session-later substitute.
        candidates=[]
        for o in failed:
            r=o.reserve
            if r and r in sig.ranks and r not in values and sig.utility[r]>0:
                candidates.append((r,o.budget,True,o.born))
        if review or warm:
            added=0
            for s,w in weights.items():
                if s in sold or w<=0 or s in book.pending:
                    continue
                if weekly and not warm and s not in values and added>=2:
                    continue
                amount=int(book.nav*w)
                if mechanical and not warm:
                    amount=min(amount,round(book.nav*limit/5/max(1,len(weights))))
                elif weekly and not warm:
                    if s not in values:
                        added+=1
                        if s not in self.deferred:
                            amount//=2
                    elif t-book.positions[s].start<3:
                        continue
                    else:
                        amount-=values[s]
                else:
                    amount-=values.get(s,0)
                if amount>=book.nav*.01:
                    candidates.append((s,amount,False,-1))
        # Do not assume unexecuted exits free a position or money.
        room=max(0,round(limit*book.nav)-sum(values.values()))
        names=set(values)
        reserved=set()
        for s,amount,backup,born in candidates:
            if swap_candidates and s not in values:
                matches=swap_candidates.get(sig.buckets.get(s))
                if matches is not None and s not in matches:
                    continue
            if s in sold or s in reserved or book.cool.get(s,-1)>=t+1:
                continue
            if s not in names and len(names)>=6:
                continue
            j=p.ids[s]
            if not panel.mask[t,j]:
                continue
            if not (warm or mechanical or backup) and sig.utility[s]<=0:
                continue
            price=cents(p.close[t,j])
            group=p.sector.get((t,s),"Unknown") if t>=getattr(panel,"sector_start",len(p.days)) else None
            capacity=book.nav
            if group:
                occupied=sum(v for u,v in values.items() if p.sector.get((t,u),"Unknown")==group)
                occupied+=sum(o.budget for o in orders if o.qty>=0 and
                              p.sector.get((t,o.symbol),"Unknown")==group)
                capacity=int(book.nav*(.05 if group=="Unknown" else .2))-occupied
            top=min(amount,liquid,normal,room,int(book.nav*book.cap)-values.get(s,0),
                    int(p.adv[t,j]*.5),capacity)
            stock_room=int(book.nav*book.cap)-values.get(s,0)
            book.touches["cash"]+=int(top==liquid and top<amount)
            book.touches["industry"]+=int(top==capacity and top<amount)
            book.touches["single_cap"]+=int(top==stock_room and top<amount)
            if sold or book.pending:
                book.wait_demand+=max(0,min(amount,normal,stock_room,int(p.adv[t,j]*.5),capacity)-top)
            if top<book.nav*.01:
                continue
            qty=top//price//100*100
            bucket=sig.buckets.get(s,"B")
            if weekly and not backup and not warm and (top<500000 or qty<(200 if s.startswith("68") else 100)):
                if s not in self.deferred:
                    self.deferred[s]=t
                    continue
            self.deferred.pop(s,None)
            reserve=""
            if weekly and not backup and bucket not in swap_candidates:
                reserve=next((x for x in ranked(sig,bucket) if x not in weights and x not in names
                              and x not in reserved and sig.utility[x]>0),"")
            atr=panel.atr[t,j]
            orders.append(Order(s,qty,"backup" if backup else "enter",top,bucket,reserve,
                                born,round(price*1.04),backup,cents(atr) if np.isfinite(atr) else 0,
                                route=sig.route))
            if reserve:
                reserved.add(reserve)
            reserved.add(s)
            names.add(s)
            room-=top
            normal-=top
            liquid-=top
        self.started |= bool(orders)
        return orders


def attribute(row,target,wait_demand,has_signal,planned=None):
    """Non-overlapping opening cash waterfall in fen. Overweight is a separate signed bridge."""
    nav=row["open_nav"]
    cash=nav-row["open_market"]
    target_cash=max(0,nav-round(nav*target))
    intended=target if planned is None else max(target,planned)
    active=min(cash,max(0,nav-round(nav*intended))) if has_signal else 0
    row["planned_exposure"]=intended if has_signal else None
    rest=cash-active
    blocked=min(rest,row["blocked"])
    rest-=blocked
    wait=min(rest,row["sales"],max(0,wait_demand+row["wait_demand"]))
    rest-=wait
    lots=min(rest,row["lot_fen"])
    row["idle_fen"]=dict(active=active,lots=lots,blocked=blocked,waiting=wait,other=rest-lots)
    row["target_gap_fen"]=cash-target_cash
    row["over_target_fen"]=max(0,target_cash-cash)
    if sum(row["idle_fen"].values())+row["open_market"]!=nav:
        raise ArithmeticError("unbalanced cash bridge")


def replay(a,stream,policy,capital,start,end,slip=10,allocation="native",cap=.20,
           zero=False,strict=False,initial=False,brakes=None,tape=None,swap_gate=None):
    p=a.p
    book=Ledger(capital,slip,cap,zero,strict)
    engine=Planner(policy,swap_gate)
    failed=[]
    bench=p.index["000300.SH"]
    matched=realized=1.
    prior_close=0.
    previous=0.
    for t in range(start,end+1):
        sig=stream.get(t-1)
        orders=[]
        weight=previous
        if sig:
            targets_,weight=targets(a,t-1,sig,book,allocation,brakes and t-1 in brakes)
            orders=engine.decide(a,t-1,sig,book,targets_,weight,failed,initial)
        if tape is not None:
            tape.append((t,book.nav,weight,orders,{s:v.shares for s,v in book.positions.items()}))
        names=set(book.positions)|{o.symbol for o in orders}
        quotes={s:p.quote(t,s) for s in names}
        failed=book.step(t,p.days[t],quotes,orders,p.actions.get(t))
        row=book.daily[-1]
        b=bench[t]/bench[t-1]-1 if t else 0.
        opening=p.index_open.get("000300.SH",bench)[t]
        overnight=(opening/bench[t-1]-1) if t else 0.
        intraday=bench[t]/opening-1
        cost=slip/10000+.0003+(.00001 if p.days[t]>="2022-04-29" else .00002)
        if weight<previous:
            cost+=.0005 if p.days[t]>="2023-08-28" else .001
        matched*=(1+previous*overnight)*(1+weight*intraday-abs(weight-previous)*cost)
        row.update(benchmark=float(b),target=weight,matched=float(matched))
        # Actual overnight notional comes from yesterday, never today's closing NAV.
        if "000300.SH" in p.index_open:
            opened=row["open_exposure"]
            carried=prior_close*(1+overnight)/(1+prior_close*overnight)
            friction=slip/10000+.0003+(.00001 if p.days[t]>="2022-04-29" else .00002)
            if opened<carried:
                friction+=.0005 if p.days[t]>="2023-08-28" else .001
            realized*=(1+prior_close*overnight)*(1+opened*intraday-abs(opened-carried)*friction)
            row["actual_matched"]=float(realized)
        else:
            row["actual_matched"]=None
        attribute(row,weight,getattr(book,"wait_demand",0) if sig else 0,
                  bool(sig and sig.ranks),getattr(book,"planned_exposure",None))
        prior_close=row["exposure"]
        previous=weight
    return book


def exit_pairs(a,stream,start,end,capital,check=None):
    """Independent once-per-week cohorts. Each policy gets identical successful entries."""
    p=a.p
    records=[]
    for t in range(max(start,1),end+1,5):
        sig=stream.get(t-1)
        if not sig or not sig.utility:
            continue
        s=max(sig.utility,key=sig.utility.get)
        budget=cents(capital*.15)
        price=cents(p.close[t-1,p.ids[s]])
        o=Order(s,budget//price//100*100,"pair",budget,sig.buckets[s],
                atr=cents(a.atr[t-1,p.ids[s]]) if np.isfinite(a.atr[t-1,p.ids[s]]) else 0,
                route=sig.route)
        for e in ("E0","E1","E2"):
            b=Ledger(capital)
            pl=Planner(e)
            for d in range(t,end+1):
                prior=stream.get(d-1)
                orders=[o] if d==t else pl.decide(a,d-1,prior,b,{},1,exits_only=True) if prior else []
                b.step(d,p.days[d],{s:p.quote(d,s)},orders,p.actions.get(d))
                if not b.positions:
                    break
            if check:
                check(b)
            records.append(dict(policy=e,date=p.days[t],symbol=s,entry_qty=b.trades[0].get("qty",0),
                                cycle=b.cycles[0] if b.cycles else None,open=bool(b.positions)))
    return records
