"""Estimates in integer fen, with no assumption that tomorrow's auction will fill."""
from bisect import bisect_left
from collections import defaultdict
from math import isfinite

import numpy as np

from ..backtest.ledger import Position,Lot,Ledger,cents,fees,limits


def sellable(shares,bought,session,symbol):
    if bought>=session:
        return 0,"T1"
    qty=shares//100*100
    if symbol.startswith("68") and qty<200 and qty!=shares:
        return 0,"lot"
    return (qty,None) if qty else (0,"lot")


def buy_size(symbol,price,budget,day):
    qty=budget//price//100*100
    while qty and price*qty+sum(fees(day,price*qty,False))>budget:
        qty-=100
    return 0 if symbol.startswith("68") and qty<200 else qty


def price_band(symbol,close,day,st,side):
    # Conservative regular-session band only. Never use tomorrow's ex-reference.
    low,high=limits(symbol,day,close,st!=0)
    if side=="BUY":
        return max(low+1,(close*98+99)//100),min(high-1,close*104//100)
    return low+1,high-1


def charges(day,close,qty,side):
    if not qty:
        return None,0,dict.fromkeys(("commission","stamp_tax","transfer","slippage",
                                     "total_friction","round_trip_friction"),0.)
    def leg(sell):
        px=(close*(9990 if sell else 10010)+5000)//10000
        gross=px*qty
        c,stamp,transfer=fees(day,gross,sell)
        slip=abs(px-close)*qty
        flow=gross-sum((c,stamp,transfer)) if sell else -(gross+c+stamp+transfer)
        return px,flow,dict(commission=c,stamp_tax=stamp,transfer=transfer,
                            slippage=slip,total_friction=c+stamp+transfer+slip)
    px,flow,items=leg(side=="SELL")
    items["round_trip_friction"]=items["total_friction"]+leg(side!="SELL")[2]["total_friction"]
    return px/100,flow/100,{k:v/100 for k,v in items.items()}


def barriers(p,t,j):
    s=p.symbols[j]
    c=p.close[t,j]
    reasons=[]
    if p.st[t,j]<0:
        reasons.append("unknown")
    elif p.st[t,j]:
        reasons.append("ST")
    if p.exit_only[t,j]:
        reasons.append("delisting")
    if p.halt[t,j] or not p.amount[t,j]>0:
        reasons.append("halt")
    if not isfinite(c) or c<=0 or not isfinite(p.ref[t,j]) or p.ref[t,j]<=0:
        return reasons+["no_price"]
    if p.unlimited[t,j]:
        return reasons+["unlimited"]
    low,high=limits(s,p.days[t],cents(p.ref[t,j]),p.st[t,j]==1)
    if np.isfinite(p.lower[t,j]):
        low=cents(p.lower[t,j])
    if np.isfinite(p.upper[t,j]):
        high=cents(p.upper[t,j])
    if cents(c)>=high:
        reasons.append("limit_up")
    if cents(c)<=low:
        reasons.append("limit_down")
    return reasons


def account(a,t,state,sig,calendar):
    p=a.p
    prefs=state["risk_preferences"]
    book=Ledger(state["capital_tier"],cap=prefs["max_position"],strict=True)
    book.cash=cents(state["cash"])
    book.nav=book.cash
    grouped=defaultdict(int)
    stale=[]
    for row in state["holdings"]:
        s=row["symbol"]
        j=p.ids[s]
        qty=row["shares"]
        basis=cents(row["avg_cost"])
        start=bisect_left(calendar,row["buy_date"])-bisect_left(calendar,p.days[0])
        closes=p.close[:t+1,j]
        good=np.flatnonzero(np.isfinite(closes)&(closes>0))
        if not len(good) or good[-1]!=t:
            stale.append(s)
        mark=cents(closes[good[-1]]) if len(good) else basis
        bucket=row.get("bucket",sig.buckets.get(s,"attack")) if sig.route=="A" else "B"
        stop=cents(row.get("stop_price",row["avg_cost"]*(1-prefs["stop_loss"])))
        take=cents(row.get("take_price",row["avg_cost"]*(1+prefs["take_profit"])))
        peak=max(mark,basis,cents(row.get("peak_price",0)))
        pos=Position(lots=[Lot(start,qty,basis*qty)],mark=mark,bucket=bucket,
                     basis=basis,stop=max(1,stop),take=take,peak=peak,
                     risk=max(1,basis-stop),start=start,frozen=s in stale)
        book.positions[s]=pos
        book.nav+=qty*mark
        grouped[p.sector.get((t,s),"未知")]+=qty*mark
    return book,{s:v/book.nav for s,v in grouped.items()},stale
