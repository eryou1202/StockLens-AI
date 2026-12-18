"""T close decision, next open execution. The cash policy sees only prior closes."""
from math import isfinite
from statistics import mean, stdev
import numpy as np
import pandas as pd
from ..backtest import cashflow, executable, Rules, summarize
from ...market_weather.weather import evaluate

RULES = Rules()
POLICY = {
    "GREEN": dict(cap=.60,hold=5,stop=.07,trail=.06,take=.15),
    "YELLOW": dict(cap=.30,hold=3,stop=.045,trail=.035,take=.09),
    "RED": dict(cap=0.,hold=3,stop=.04,trail=.03,take=.07),
    "selection": dict(cap=1.,hold=5,stop=None,trail=None,take=None)
}


def lights(p, start):
    from types import SimpleNamespace
    result = {}
    for i in range(start,len(p.days)):
        view = SimpleNamespace(bench=p.bench.iloc[:i+1],cols=p.cols,
            **{key:getattr(p,key).iloc[i-4:i+1] for key in ("close","pre_close","active")})
        result[p.days[i]]=evaluate(view,{})["signal"]
    return result


def baskets(scores, x):
    z = scores.groupby(level=0).rank(pct=True)
    green = .7*z + .3*(x.ex20+x.money+x.flow-x.r5*.5).groupby(level=0).rank(pct=True)
    low = (-x.down-x.amp10-x.pb-x.money*.5+x.reversal).groupby(level=0).rank(pct=True)
    yellow = .65*z + .35*low
    pool = {}
    for label,vals in [("GREEN",green),("YELLOW",yellow),("reserve",yellow.where(low>=.85))]:
        pool[label] = ranks(vals.dropna(),8)
    return pool


def ranks(s,k=10):
    return {d:list(g.nlargest(k).index.get_level_values("symbol")) for d,g in s.groupby(level=0)}


def metrics(values, trades=None, turnover=None, cash=None):
    a = np.array(values,dtype=float)
    returns = a[1:]/a[:-1]-1
    dd = float((a/np.maximum.accumulate(a)-1).min())
    net = float(a[-1]/a[0]-1)
    pos = [v for v in (trades or []) if v>0]
    neg = [v for v in (trades or []) if v<0]
    return dict(net=net,max_drawdown=dd,win_rate=len(pos)/len(trades) if trades else None,
                cash_ratio=mean(cash) if cash else None,
                profit_loss_ratio=mean(pos)/-mean(neg) if pos and neg else None,
                daily_turnover=mean(turnover) if turnover else None,
                sharpe=(mean(returns)/stdev(returns)*252**.5) if len(returns)>1 and stdev(returns) else None,
                calmar=((1+net)**(252/len(returns))-1)/abs(dd) if dd else None)


def simulate(p, begin, signals, regimes=None, warning=None):
    active = regimes is not None
    cols = {s:i for i,s in enumerate(p.cols)}
    op,cl,pre,halt,st = [getattr(p,k).to_numpy() for k in ("open","close","pre_close","suspended","st")]
    nav = cash = RULES.capital
    lots, daily, trades = [], [], []
    start = dict(nav=nav,bench=float(p.bench.iloc[begin-1]))
    for t in range(begin,len(p.days)):
        d, prior = p.days[t], p.days[t-1]
        mode = ("RED" if prior in warning else regimes[prior]) if active else "selection"
        policy = POLICY[mode]
        flow = 0.
        def price(lot):
            v = op[t,lot["j"]]
            return v if isfinite(v) and v>0 and not halt[t,lot["j"]] else lot["mark"]
        exposure = sum(price(l)*l["qty"] for l in lots)
        limit = (cash+exposure)*policy["cap"]
        def exit_lot(lot, px, why):
            nonlocal cash,flow
            j = lot["j"]
            if not executable(lot["symbol"],px,pre[t,j],halt[t,j],st[t,j],False,t-lot["t"]):
                lot["pending"] = why
                return False
            value = cashflow(px,lot["qty"],False,RULES)
            cash += value
            flow += px*lot["qty"]
            trades.append(dict(symbol=lot["symbol"],entry=p.days[lot["t"]],exit=d,reason=why,
                               net=float(value/lot["cost"]-1),strategy=lot["mode"]))
            return True
        remaining = []
        for lot in sorted(lots,key=lambda a:not a["pending"]):
            why = lot["pending"] or ("risk_cap" if active and exposure>limit else "")
            if why and exit_lot(lot,op[t,lot["j"]],why):
                exposure -= price(lot)*lot["qty"]
            else:
                remaining.append(lot)
        lots = remaining
        if mode != "RED":
            picks = signals[mode].get(prior,[])[:3] if active else signals.get(prior,[])[:10]
            reserve = ([s for s in signals["reserve"].get(prior,[]) if s not in picks][:2]
                       if active else [])
            budget = limit/policy["hold"]/(3 if active else 10)
            filled = 0
            for symbol in picks+reserve:
                if filled>=len(picks):break
                j=cols[symbol]
                px=op[t,j]
                if not executable(symbol,px,pre[t,j],halt[t,j],st[t,j],True):continue
                gap=px/pre[t,j]-1
                if active and not (-.02-1e-9<=gap<=.035+1e-9):continue
                room=min(cash,budget,limit-exposure)
                qty=int(max(0,room)/px//100)*100
                while qty and -cashflow(px,qty,True,RULES)>room: qty-=100
                if qty < (200 if symbol.startswith("68") else 100):continue
                cost=-cashflow(px,qty,True,RULES)
                lots.append(dict(j=j,symbol=symbol,qty=qty,cost=cost,t=t,mode=mode,
                                 fill=px*(1+RULES.slip),high=px,mark=px,pending=""))
                filled+=1
                cash-=cost
                flow+=px*qty
                exposure+=px*qty
        remaining=[]
        for lot in lots:
            j=lot["j"]
            rule=POLICY[lot["mode"]]
            close=cl[t,j]
            if (not lot["pending"] and t-lot["t"]+1>=rule["hold"]
                    and exit_lot(lot,close,"expiry")):
                continue
            if isfinite(close) and close>0 and not halt[t,j]:
                lot["mark"]=close
                lot["high"]=max(close,lot["high"])
                if active and not lot["pending"]:
                    if close<=lot["fill"]*(1-rule["stop"]):lot["pending"]="stop"
                    elif close<=lot["high"]*(1-rule["trail"]):lot["pending"]="trail"
                    elif close>=lot["fill"]*(1+rule["take"]):lot["pending"]="take"
            remaining.append(lot)
        lots=remaining
        old=nav
        nav=cash+sum(l["qty"]*l["mark"] for l in lots)
        daily.append(dict(date=d,nav=float(nav),bench=float(p.bench.iloc[t]),mode=mode,
                          empty=int(not lots),turnover=float(flow/old/2),ret=float(nav/old-1)))
    def kpi(rows,closed):
        return metrics([1.,*np.cumprod([1+r["ret"] for r in rows])],[r["net"] for r in closed],
                       [r["turnover"] for r in rows],[r["empty"] for r in rows])
    return dict(kpi=kpi(daily,trades),daily=daily,trades=trades,
                novice={str(n):summarize(daily,trades,start,n) for n in (20,60)},
                states={m:kpi([r for r in daily if r["mode"]==m],[t for t in trades if t["strategy"]==m])
                        for m in ("GREEN","YELLOW","RED") if any(r["mode"]==m for r in daily)})


def brakes(selection):
    d=selection["daily"]
    return {r["date"] for i,r in enumerate(d) if i>=19 and
            r["nav"]/(d[i-20]["nav"] if i>=20 else RULES.capital)
            <=r["bench"]/(d[i-20]["bench"] if i>=20 else selection["initial_bench"])}

