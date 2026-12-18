"""Exchange-session ledger. No external connections. Money is in fen."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_HALF_UP


def cents(price):
    return int((Decimal(str(round(float(price), 6)))*100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def fees(day, gross, sell):
    """Round each fee independently. gross is in fen."""
    def fee(ppm):
        return (gross*ppm+500000)//1000000
    return (max(500,fee(300)), fee(500 if day >= "2023-08-28" else 1000) if sell else 0,
            fee(10 if day >= "2022-04-29" else 20))


def band(symbol, day, st=False):
    if symbol.startswith("68") or (symbol.startswith("30") and day >= "2020-08-24"):
        return 20
    return 5 if st and day < "2026-07-06" else 10


def limits(symbol, day, reference, st=False, ipo_session=None):
    modern = (symbol.startswith("68") or
              symbol.startswith("30") and day >= "2020-08-24" or day >= "2023-04-10")
    if ipo_session and ipo_session <= 5 and modern:
        return None,None
    if ipo_session == 1:
        # Pre-registration IPO first day, reference is the issue price.
        return (reference*64+50)//100,(reference*144+50)//100
    delta = band(symbol,day,st)
    return (reference*(100-delta)+50)//100,(reference*(100+delta)+50)//100


@dataclass
class Quote:
    op: int
    close: int
    ref: int
    st: bool | None = False
    halted: bool = False
    lower: int | None = None
    upper: int | None = None
    unlimited: bool = False
    capacity: int = 10**15
    atr: int = 0
    exit_only: bool = False
    def bounds(self,s,day):
        if self.unlimited:
            return None,None
        if self.lower is not None and self.upper is not None:
            return self.lower,self.upper
        return limits(s,day,self.ref,self.st)


@dataclass
class Action:
    dividend: float = 0.0  # yuan/share
    bonus: float = 0.0
    delist: bool = False
    recovery: float | None = None
    pay_day: str = ""


@dataclass
class Lot:
    session: int
    shares: int
    cost: int


@dataclass
class Position:
    lots: list = field(default_factory=list)
    mark: int = 0
    paid: int = 0
    returned: int = 0
    bucket: str = "B"
    stop: int = 0
    peak: int = 0
    risk: int = 0
    basis: int = 0
    take: int = 0
    start: int = 0
    frozen: bool = False

    @property
    def shares(self):
        return sum(x.shares for x in self.lots)

    def available(self,t,age=1):
        return sum(x.shares for x in self.lots if t-x.session>=age)


@dataclass
class Order:
    symbol: str
    qty: int                 # signed. A zero-lot intention still counts.
    reason: str
    budget: int = 0
    bucket: str = "B"
    reserve: str = ""
    born: int = -1
    ceiling: int = 0
    retry: bool = False
    atr: int = 0
    route: str = "B"


def consolidate(orders):
    book = {}
    for o in orders:
        if o.symbol not in book:
            book[o.symbol]=replace(o)
            continue
        a=book[o.symbol]
        if a.qty*o.qty<0:
            if a.reason in ("stop","risk","pending") and a.qty<0:
                continue
            if o.reason in ("stop","risk","pending") and o.qty<0:
                book[o.symbol]=replace(o)
                continue
        a.qty+=o.qty
        a.budget+=o.budget
    return [o for o in book.values() if o.qty or o.budget]


class Ledger:
    def __init__(self, capital=200000, slip=10, cap=.20, zero=False, strict=False):
        self.cash=self.nav=cents(capital)
        self.slip,self.cap,self.zero,self.strict=slip,cap,zero,strict
        self.touches=Counter(dict(industry=0,volatility=0,cash=0,lot=0,single_cap=0))
        self.positions={}
        self.pending={}
        self.receivables=defaultdict(int)
        self.daily,self.trades,self.cycles,self.batch=[],[],[],[]
        self.cool={}
        self.intent=self.filled=self.exit_value=self.late=0
        self.buy_count=self.bought=self.round_loss=self.orders_count=0
        self.minimum=self.commissions=self.shares_cost=0

    def finish(self,s,p,t,reason):
        self.cycles.append(dict(symbol=s,entry=p.start,exit=t,days=t-p.start,
                                pnl=p.returned-p.paid,ret=p.returned/p.paid-1,reason=reason))
        del self.positions[s]
        self.pending.pop(s,None)

    def step(self,t,day,quotes,orders,actions=None):
        self.last=t
        blocked=rounding=waiting=0
        start=self.cash
        old=self.nav
        actions=actions or {}
        income=self.receivables.pop(day,0)
        self.cash+=income
        adjustments=[]
        for s,event in actions.items():
            p=self.positions.get(s)
            if not p:
                continue
            dividend=cents(p.shares*event.dividend)
            if event.pay_day>day:
                self.receivables[event.pay_day]+=dividend
            else:
                income+=dividend
                self.cash+=dividend
            p.returned+=dividend
            original=p.shares
            if event.bonus or dividend:
                # Allocate fractional shares at account level, preserving FIFO.
                mult=1+event.bonus
                n=last=0
                for lot in p.lots:
                    n+=lot.shares
                    target=int(n*mult+1e-6)
                    lot.shares=target-last
                    last=target
                for k in ("stop","peak","basis","mark","take"):
                    value=getattr(p,k)
                    setattr(p,k,max(0,round((value-event.dividend*100)/mult)))
                p.risk=round(p.risk/mult)
            adjustments.append(dict(symbol=s,dividend=dividend,bonus=p.shares-original,delist=event.delist))
            if event.delist:
                if event.recovery is None and not self.zero:
                    p.frozen=True
                    continue
                value=0 if self.zero else cents(p.shares*event.recovery)
                adjustments[-1]["liquidated"]=True
                adjustments[-1]["recovery"]=value
                self.cash+=value
                income+=value
                p.returned+=value
                self.finish(s,p,t,"delist")
        # Opening purchases cannot draw on proceeds of any sale in this auction.
        available=self.cash
        flow=costs=buys=sells=0
        failed=[]
        pending=self.pending
        self.pending={}
        queue=list(pending.values())+[o for o in orders if o.symbol not in pending]
        for o in sorted(consolidate(queue),key=lambda x:x.qty>=0):
            s=o.symbol
            p=self.positions.get(s)
            q=quotes.get(s)
            sell=o.qty<0
            ratio=1+actions[s].bonus if s in actions else 1.
            qty=int(abs(o.qty)*ratio+1e-6)
            want=o.budget or qty*(p.mark if p else (q.ref if q else 0))
            if o.born<0:
                o.born=t
            if not o.retry:
                self.intent+=want
                if sell:
                    self.exit_value+=want
            self.orders_count+=1
            reason=""
            if not sell:
                self.buy_count+=1
            if s in actions and actions[s].delist or p and p.frozen:
                reason="delisted"
            elif not q or q.halted or min(q.op,q.ref)<=0:
                reason="halt_or_missing"
            else:
                lo,hi=q.bounds(s,day)
                px=(q.op*(10000+(-self.slip if sell else self.slip))+5000)//10000
                if sell:
                    if not p or not p.available(t):
                        reason="T+1"
                    elif lo and (q.op<=lo or px<lo):
                        reason="limit_down"
                    else:
                        qty=min(qty,p.available(t))
                        if qty<p.shares:
                            qty=qty//100*100
                        if s.startswith("68") and qty<200 and qty!=p.shares:
                            qty=0
                else:
                    if q.exit_only or q.st or self.strict and q.st is None:
                        reason="st_or_unknown"
                    elif hi and (q.op>=hi or px>hi):
                        reason="limit_up"
                    elif px>round(q.ref*1.04) or o.ceiling and px>o.ceiling and s not in actions:
                        reason="gap"
                    elif not p and (len(self.positions)>=8 or o.bucket in ("attack","defense")
                                    and sum(x.bucket==o.bucket for x in self.positions.values())>=3):
                        reason="slots"
                    else:
                        room=int(self.cap*old)-(p.shares*q.op if p else 0)
                        budget=min(available,want,room,q.capacity)
                        self.touches["single_cap"]+=int(room<want and room==budget)
                        self.touches["cash"]+=int(available<want and available==budget)
                        waiting+=max(0,min(want,room,q.capacity)-available)
                        qty=min(qty,budget//px)//100*100
                        while qty>0 and px*qty+sum(fees(day,px*qty,False))>budget:
                            qty-=100
                        if qty < (200 if s.startswith("68") else 100):
                            qty=0
                        # Residual attainable shares lost to lots, not fees or execution caps.
                        room_fen=max(0,budget)
                        affordable=room_fen//px
                        while affordable and affordable*px+sum(fees(day,affordable*px,False))>room_fen:
                            affordable-=1
                        residual=max(0,min(affordable,int(want/max(1,q.ref)*ratio))-qty)
                        rounding+=residual*px
                        self.touches["lot"]+=int(residual>0)
                        before_round=max(0,min(budget//px,int(want/max(1,q.ref)*ratio)))
                        self.round_loss+=max(0,before_round-qty)*px
                if not reason and qty*px>q.capacity:
                    qty=q.capacity//px//100*100
                    if s.startswith("68") and qty<200 and (not p or qty!=p.shares):
                        qty=0
                if not reason and qty<=0:
                    reason="cash_lot_or_capacity"
            log=dict(day=day,symbol=s,requested=o.qty,reason=o.reason,born=o.born,planned=want,
                     side="sell" if sell else "buy",status=reason or "filled")
            if reason:
                if not sell and reason in ("limit_up","halt_or_missing"):
                    blocked+=want
                if sell and p and not p.frozen:
                    self.pending[s]=replace(o,qty=-min(p.shares,int(abs(o.qty)*ratio+1e-6)),
                                            retry=True,budget=want)
                if not sell and o.reserve:
                    failed.append(o)
                self.trades.append(log)
                continue
            gross=px*qty
            comm,stamp,transfer=fees(day,gross,sell)
            total=comm+stamp+transfer
            flow+=gross
            costs+=total
            self.commissions+=comm
            self.minimum+=int(comm==500)
            self.filled+=min(want,gross)
            if sell:
                sells+=gross
                self.cash+=gross-total
                p.returned+=gross-total
                if t-o.born>2:
                    self.late+=min(want,gross)
                n=qty
                for lot in p.lots:
                    take=min(n,lot.shares)
                    if not take:
                        break
                    basis=round(lot.cost*take/lot.shares)
                    self.batch.append((gross-total)*take/qty/max(1,basis)-1)
                    lot.cost-=basis
                    lot.shares-=take
                    n-=take
                p.lots=[a for a in p.lots if a.shares]
                if not p.lots:
                    self.finish(s,p,t,o.reason)
                elif qty<int(abs(o.qty)*ratio):
                    self.pending[s]=replace(o,qty=-min(p.shares,int(abs(o.qty)*ratio)-qty),
                                            budget=max(0,want-gross),retry=True)
                if o.reason=="stop":
                    self.cool[s]=t+3
            else:
                self.bought+=1
                buys+=gross
                self.cash-=gross+total
                available-=gross+total
                if not p:
                    risk=max(1,round((o.atr or px*.025)*(2 if o.bucket=="defense" or o.route=="C" else 2.5)))
                    p=self.positions[s]=Position(bucket=o.bucket,mark=px,basis=px,stop=px-risk,
                                                  risk=risk,peak=px,start=t,
                                                  take=px+3*o.atr if o.route=="C" and o.atr else 0)
                p.paid+=gross+total
                p.lots.append(Lot(t,qty,gross+total))
            log.update(qty=qty,price=px,gross=gross,commission=comm,stamp=stamp,transfer=transfer)
            self.trades.append(log)
        # Capture before any closing mark is read. Halted shares keep their adjusted prior mark.
        open_market=0
        for s,pos in self.positions.items():
            quote=quotes.get(s)
            price=(quote.op if quote and quote.op>0 and not quote.halted and not pos.frozen else pos.mark)
            open_market+=price*pos.shares
        open_nav=self.cash+sum(self.receivables.values())+open_market
        market=frozen=reserve=0
        holdings={}
        for s,p in self.positions.items():
            q=quotes.get(s)
            if not p.frozen and q and q.close>0 and not q.halted:
                p.mark=q.close
                p.peak=max(p.peak,p.mark)
            else:
                frozen+=p.mark*p.shares
            value=p.mark*p.shares
            holdings[s]=[p.shares,p.mark]
            market+=value
            reserve+=sum(fees(day,value,True))+round(value*self.slip/10000)
        due=sum(self.receivables.values())
        self.nav=self.cash+market+due
        diff=self.cash-(start+income+sells-buys-costs)
        if diff or available<0 or self.cash<0 or len(holdings)>8:
            raise ArithmeticError("ledger reconciliation failed")
        self.daily.append(dict(date=day,open_market=open_market,open_nav=open_nav,
                               open_exposure=open_market/max(1,open_nav),blocked=blocked,
                               lot_fen=rounding,wait_demand=waiting,start_cash=start,income=income,sales=sells,purchases=buys,
                               costs=costs,cash=self.cash,market=market,receivable=due,nav=self.nav,
                               reserve=reserve,holdings=holdings,actions=adjustments,frozen=frozen,
                               stops={s:x.stop for s,x in self.positions.items()},
                               turnover=flow/2/max(old,1),exposure=market/max(1,self.nav),delta=diff))
        return failed
