"""Original job, with passive accounting of exposure gaps. No counterfactual orders."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from ..b_rank_validation import run,rotation,protocol
from ..backtest.ledger import Ledger,cents,fees
from ..b_cost_ablation.variants import bind
from .certify import restore
from .build import OUTPUT,REG,guard,save,read,digest

KEYS=("unmatched","lot_target","blocked","cash","lot_open","carry_and_marks","drift")


def rebalance(p,t,book,names):
    book.names=names
    book.prev={s:cents(p.close[t,p.ids[s]]) for s in names}
    return rotation.rebalance(p,t,book,names)


def sizing(day,s,q,order,held,ratio,cap):
    px=(q.op*10010+5000)//10000
    budget=max(0,min(order.budget,cap-held*q.op,q.capacity))
    target=int(order.qty*ratio+1e-6)
    affordable=min(target,budget//px)
    while affordable and affordable*px+sum(fees(day,affordable*px,False))>budget:
        affordable-=1
    lots=affordable//100*100
    if s.startswith("68") and lots<200:
        lots=0
    return affordable,lots


def decomposition(p,plans,original,reference):
    # A local class per path. Metric contributions are accumulated only AFTER step.
    components=[]
    trades=Counter()
    class Observer(Ledger):
        names=None
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.trace=[]
            components.append(self.trace)

        def step(self,t,day,quotes,orders,actions=None):
            if self.names is None:
                return super().step(t,day,quotes,orders,actions)
            old=self.nav
            start=len(self.trades)
            before={s:v.shares for s,v in self.positions.items()}
            result=super().step(t,day,quotes,orders,actions)
            assigned=len(self.names)
            unit=round(old*.85/6)
            lot=0
            for s,px in self.prev.items():
                minimum=200 if s.startswith("68") else 100
                qty=unit//px//100*100
                if qty<minimum:
                    trades["under_minimum"]+=1
                lot+=unit-(qty*px if qty>=minimum else 0)
            trades["assigned"]+=assigned
            blocked=cash=rounding=0
            buys={o.symbol:o for o in orders if o.qty>=0}
            for tr in self.trades[start:]:
                if tr["side"]!="buy":
                    continue
                s=tr["symbol"]
                order=buys[s]
                if tr["status"] not in ("filled","cash_lot_or_capacity"):
                    blocked+=order.budget
                    trades["blocked_"+tr["status"]]+=1
                    continue
                q=quotes[s]
                ratio=1+getattr((actions or {}).get(s),"bonus",0)
                held=int(before.get(s,0)*ratio+1e-6)
                affordable,lots=sizing(day,s,q,order,held,ratio,int(old*self.cap))
                actual=tr.get("qty",0)
                if actual>lots:
                    raise ArithmeticError("无现金约束上界不符 "+s+day)
                cash+=(lots-actual)*q.op
                if lots>actual:
                    trades["cash_limited"]+=1
                if order.qty>0:
                    rounding+=(affordable-lots)*q.op
            self.trace.append((t,assigned,lot/old,blocked/old,cash/old,rounding/old,
                               self.daily[-1]["open_exposure"]))
            self.names=None
            return result

    traced=bind(original,Ledger=Observer,rebalance=rebalance)
    def run_path(p,plans,seed=None,quotes=None,real_nav=None):
        main,x=traced(p,plans,seed,quotes,real_nav)
        details=np.zeros((len(x),len(KEYS)))
        offset=0
        b=0
        for lo,hi,schedules in plans:
            for schedule in schedules:
                trace=components[b]
                b+=1
                if [r[0] for r in trace]!=list(schedule):
                    raise ArithmeticError("调仓日错位")
                for t,n,lot,blocked,cash,rounding,w in trace:
                    count=len(schedule[t].picks)
                    unmatched=(count-n)*.85/6
                    # Missing planned slots for R3 are identical in the two paths.
                    # Express all components as shortfalls from the signal budget.
                    rest=count*.85/6-unmatched-lot-blocked-cash-rounding-w
                    details[offset+t-lo:offset+min(hi+1,t+20)-lo,:6]+=np.array(
                        [unmatched,lot,blocked,cash,rounding,rest])/len(schedules)
            offset+=hi-lo+1
        main["trace"]=dict(trades=trades,rebalance_sessions=sum(len(r) for r in components))
        if seed is None:
            reference.extend((x,details))
        else:
            y,base=reference
            gap=y-x
            diff=details-base
            diff[:,-1]=gap-diff[:,:-1].sum(axis=1)
            signed=np.mean(diff*np.sign(gap)[:,None],axis=0)
            if abs(sum(signed)-np.mean(abs(gap)))>1e-10:
                raise ArithmeticError("偏差拆解不平")
            main["trace"]["mae_contributions"]=dict(zip(KEYS,signed))
        return main,x
    return run_path


def setup(folder):
    global a,scores,path
    path=folder
    a=restore(path)
    scores=np.load(path/"scores.npy",mmap_mode="r")


def cell(key):
    ref=[]
    def trace(p,plans,*args,**kwargs):
        return decomposition(p,plans,rotation.run_path,ref)(p,plans,*args,**kwargs)
    return bind(run.job,path=path,a=a,scores=scores,run_path=trace)(key)


def execute(dest):
    guard()
    summary=read(dest/"signal_attribution.json")
    if not (digest(dest/"registration.json")==REG==summary["registration"] and
            read(dest/"registration.json")["rules"]==protocol.RULES and
            digest(dest/"scores.npy")==summary["score_hash"] and not summary["prefix"]["changed_rows"]):
        raise ValueError("预注册或归因不一致")
    keys=[r+"_"+s for r in ("R2","R1","R4","R3") for s in ("fitted","common")]
    todo=[k for k in keys if not (dest/(k+".json")).exists()]
    if todo:
        with ProcessPoolExecutor(4,initializer=setup,initargs=(dest,)) as pool:
            list(pool.map(cell,todo))
    cells={}
    for key in keys:
        record=read(dest/(key+".json"))
        trials=record["paths"]
        if [r["seed"] for r in trials]!=list(range(310000,310200)):
            raise ValueError("种子缺失")
        control=record["control"]
        contributions={k:np.mean([v["trace"]["mae_contributions"][k] for v in trials]) for k in KEYS}
        trades=sum((Counter(t["trace"]["trades"]) for t in trials),Counter())
        control.update(mae_contributions=contributions,trace_totals=trades,
                       exposure=np.mean([v["open_exposure"] for v in trials]),
                       unmatched=sum(t["checks"]["slots"]-t["checks"]["assigned"] for t in trials))
        cells[key]=dict(main=record["main"],control=control)
    for scope in ("fitted","common"):
        family={k:v["control"]["p"] for k,v in cells.items() if k.endswith(scope)}
        for k,v in run.holm(family).items():
            cells[k]["control"]["holm_p"]=v
    save(dest/"placebo_audit.json",dict(previous=read(dest/"previous_controls.json"),
        cells={k:r["control"] for k,r in cells.items()}))
    save(dest/"summary.json",dict(registration=REG,protocol=read(dest/"registration.json"),
        snapshot=read(dest/"qualification/full.json")["snapshot_sha256"],signal=digest(dest/"signal_attribution.json"),
        fitted_scores=digest(dest/"scores.npy"),panel=digest(dest/"panel/manifest.json"),
        cells=cells,code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")}))


if __name__=="__main__":
    execute(OUTPUT/sys.argv[1])
