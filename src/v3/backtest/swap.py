"""Isolated small-capital E2 diagnostic. All estimates are formed at the prior close."""
from math import isfinite
from statistics import median

from .ledger import cents,fees


def estimate(day,old_price,sell_qty,new_price,budget,star=False,slip=10):
    """Both auction-side frictions in fen. Return no size if a compliant lot cannot fit."""
    sale=(old_price*(10000-slip)+5000)//10000
    buy=(new_price*(10000+slip)+5000)//10000
    qty=budget//buy//100*100
    while qty and qty*buy+sum(fees(day,qty*buy,False))>budget:
        qty-=100
    if qty<(200 if star else 100):
        return None
    left=sale*sell_qty
    right=buy*qty
    sell_cost=sum(fees(day,left,True))
    buy_cost=sum(fees(day,right,False))
    slippage=(old_price-sale)*sell_qty+(buy-new_price)*qty
    return dict(sell_fees=sell_cost,buy_fees=buy_cost,slippage=slippage,buy_qty=qty,
                comparable=min(old_price*sell_qty,new_price*qty),
                cost=sell_cost+buy_cost+slippage)


def band(sig,s,bucket):
    rank=sig.ranks.get(s) if sig.buckets.get(s)==bucket else None
    if rank is None:
        return 3
    return 0 if rank<=3 else 1 if rank<=9 else 2


class SwapGate:
    def __init__(self,stream,multiple=2.):
        if not isfinite(multiple) or multiple<=0:
            raise ValueError("安全倍数必须为正")
        self.stream=stream
        self.multiple=multiple
        self.history={}
        self.log=[]

    def advantage(self,a,t,sig,s,r,bucket):
        # Estimate the matched-horizon return spread from *past*, already purged
        # out-of-sample rank cohorts. Do not subtract dimensionless scores from costs.
        before,after=band(sig,s,bucket),band(sig,r,bucket)
        if before==after:
            return 0.
        estimates=[]
        for i in a.matured(t)[-80:]:
            signal=self.stream.get(i)
            if not signal or signal.state!=sig.state:
                continue
            if (i,bucket) not in self.history:
                groups=[[] for _ in range(4)]
                for j in a.valid[i].nonzero()[0]:
                    groups[band(signal,a.p.symbols[j],bucket)].append(float(a.raw[i,j,1]))
                self.history[i,bucket]=[median(g) if g else None for g in groups]
            values=self.history[i,bucket]
            if values[before] is not None and values[after] is not None:
                estimates.append(values[after]-values[before])
        if len(estimates)<10:
            return None
        return median(estimates)*len(estimates)/(len(estimates)+20)


    def consider(self,a,t,sig,book,s,qty,weights,used):
        bucket=book.positions[s].bucket
        options=[r for r,w in weights.items() if w>0 and r not in book.positions
                 and r not in used and sig.buckets.get(r)==bucket and sig.utility[r]>0
                 and a.mask[t,a.p.ids[r]] and book.cool.get(r,-1)<t+1]
        item=dict(date=a.p.days[t],old=s,allowed=False)
        self.log.append(item)
        if not options:
            item["reason"]="no_candidate"
            return False
        r=min(options,key=sig.ranks.get)
        used.add(r)
        item.update(candidate=r,sell_qty=qty)
        price=book.positions[s].mark
        j=a.p.ids[r]
        # Compare only the common notional. A released budget is not available
        # in the same auction. The normal E2 planner keeps its own cash ceiling.
        budget=min(int(book.nav*min(book.cap,weights[r])),price*qty,int(a.p.adv[t,j]*.5))
        plan=estimate(a.p.days[t+1],price,qty,cents(a.p.close[t,j]),budget,r.startswith("68"),book.slip)
        if plan is None:
            item["reason"]="lot"
            return False
        edge=self.advantage(a,t,sig,s,r,bucket)
        item.update(plan,edge=edge)
        if edge is None or not isfinite(edge):
            item.update(reason="unseasoned",edge=None)
            return False
        gain=round(edge*plan["comparable"])
        allowed=gain>plan["cost"]*self.multiple
        item.update(expected_fen=gain,threshold_fen=plan["cost"]*self.multiple,
                    allowed=allowed,reason="passed" if allowed else "cost")
        return allowed
