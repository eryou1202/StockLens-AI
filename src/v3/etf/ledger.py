"""Simulated fund ledger. Quotes in mills, all account amounts in integer fen."""
from collections import Counter,defaultdict
from decimal import Decimal,ROUND_CEILING,ROUND_HALF_UP


def mills(x):
    return int((Decimal(str(x))*1000).quantize(1,ROUND_HALF_UP))


def gross(price,units):
    return (price*units+5)//10


def charges(amount,ppm=300,minimum=500):
    if min(amount,ppm,minimum)<0:
        raise ValueError("negative fee input")
    commission=max(minimum,(amount*ppm+500000)//1000000) if amount else 0
    return dict(commission=commission,stamp=0,transfer=0)


def afford(price,cash,ppm=300,minimum=500):
    if price<=0:
        return 0
    qty=max(0,cash)//gross(price,100)*100
    while qty and gross(price,qty)+charges(gross(price,qty),ppm,minimum)["commission"]>cash:
        qty-=100
    return qty


def up(units,ratio):
    return int((Decimal(units)*Decimal(str(ratio))).to_integral_value(rounding=ROUND_CEILING))


class FundBook:
    def __init__(self,capital,meta,ppm=300,minimum=500,slip=10,strict=True):
        if capital<=0 or min(ppm,minimum,slip)<0 or slip>=10000:
            raise ValueError("无效资金或成本")
        self.meta=meta
        self.ppm,self.minimum,self.slip,self.strict=ppm,minimum,slip,strict
        self.cash=self.nav=capital*100
        self.units={}
        self.locked=Counter()
        self.marks={}
        self.due=defaultdict(int)
        self.history=[]
        self.trades=[]
        self.actions=[]
        self.blocked=Counter()
        self.day=""

    def begin(self,day,bars):
        if day<=self.day:
            raise ValueError("重复或逆序交易日")
        self.day=day
        self.start=(self.cash,self.units.copy(),sum(self.due.values()),len(self.trades),len(self.actions))
        self.locked.clear()
        for s,q in list(self.units.items()):
            event=self.meta[s]["events"].get(day)
            if not event:
                continue
            if event["type"]=="split":
                self.units[s]=up(q,event["ratio"])
                self.actions.append(dict(day=day,symbol=s,type="split",before=q,
                                         after=self.units[s],ratio=event["ratio"]))
            else:
                amount=int((Decimal(event["cash_per_unit"])*q*100).quantize(1,ROUND_HALF_UP))
                self.due[event["pay"]]+=amount
                self.actions.append(dict(day=day,symbol=s,type="dividend",units=q,
                                    amount=amount,pay=event["pay"],rate=event["cash_per_unit"]))
        self.paid=sum(self.due.pop(d) for d in list(self.due) if d<=day)
        self.cash+=self.paid
        # Sale proceeds become buying power only after this opening auction.
        self.power=self.cash

    def trade(self,s,delta,bar):
        if not delta:
            return 0
        def reject(why):
            self.blocked[why]+=1
            return 0
        if self.day<self.meta[s]["list_date"]:
            return reject("before_listing")
        if not bar or not bar["tradable"] or not bar["open"]:
            return reject("halt_or_missing")
        if not bar["reference"]:
            return reject("no_reference")
        buy=delta>0
        opening=mills(bar["open"])
        ref=Decimal(str(bar["reference"]))
        band=Decimal(str(bar["limit_pct"]))
        upper,lower=mills(ref*(1+band)),mills(ref*(1-band))
        px=(opening*(10000+(self.slip if buy else -self.slip))+5000)//10000
        if buy and (opening>=upper or px>upper):
            return reject("limit_up")
        if not buy and (opening<=lower or px<lower):
            return reject("limit_down")
        old=self.units.get(s,0)
        if buy:
            qty=min(delta//100*100,afford(px,self.power,self.ppm,self.minimum))
            if not qty:
                return reject("cash_or_lot")
        else:
            if old<=self.locked[s]:
                return reject("settlement")
            qty=min(-delta,old-self.locked[s])
            # Only a complete liquidation may include a split-generated residual.
            if qty<old:
                qty=qty//100*100
            if not qty:
                return reject("odd_lot")
        amount=gross(px,qty)
        fee=charges(amount,self.ppm,self.minimum)
        flow=(-amount if buy else amount)-fee["commission"]
        if self.cash+flow<0:
            return reject("cash")
        signed=qty if buy else -qty
        self.units[s]=old+signed
        if not self.units[s]:
            del self.units[s]
        self.cash+=flow
        if buy:
            self.power+=flow
            if self.strict or self.meta[s]["settlement_rule"]=="T+1":
                self.locked[s]+=qty
        self.trades.append(dict(day=self.day,symbol=s,units=signed,price_mills=px,
            open_mills=opening,gross=amount,slippage=abs(amount-gross(opening,qty)),**fee))
        return signed

    def close(self,bars):
        for s in self.units:
            b=bars.get(s)
            if b and b["close"]:
                self.marks[s]=mills(b["close"])
        market=sum(gross(self.marks[s],q) for s,q in self.units.items())
        receivable=sum(self.due.values())
        self.nav=self.cash+market+receivable
        # Replay the day independently using Decimal, starting from prior balances.
        cash,positions,outstanding,first,action=self.start
        for row in self.actions[action:]:
            s=row["symbol"]
            if row["type"]=="split":
                positions[s]=up(positions[s],row["ratio"])
            else:
                outstanding+=int((Decimal(row["rate"])*positions[s]*100).quantize(1,ROUND_HALF_UP))
        cash+=self.paid
        outstanding-=self.paid
        flow=0
        for r in self.trades[first:]:
            qty=r["units"]
            amount=int((Decimal(r["price_mills"])*abs(qty)/10).quantize(1,ROUND_HALF_UP))
            commission=max(self.minimum,int((Decimal(amount)*self.ppm/1000000).quantize(1,ROUND_HALF_UP)))
            if (amount,commission,0,0)!=(r["gross"],r["commission"],r["stamp"],r["transfer"]):
                raise ArithmeticError("成交金额或费用不符")
            cash+=(amount if qty<0 else -amount)-commission
            flow+=amount
            s=r["symbol"]
            positions[s]=positions.get(s,0)+qty
            if positions[s]==0:
                del positions[s]
        value=sum(int((Decimal(self.marks[s])*q/10).quantize(1,ROUND_HALF_UP)) for s,q in positions.items())
        if (cash<0 or cash!=self.cash or positions!=self.units or outstanding!=receivable
                or cash+outstanding+value!=self.nav):
            raise ArithmeticError("ETF 日账不平 "+self.day)
        self.history.append(dict(date=self.day,nav=self.nav,cash=cash,market=value,
            receivable=receivable,paid=self.paid,holdings=positions,gross_turnover=flow,
            ledger_error_fen=0))
